"""Phase 2 pilot evaluation on val.h5: gates G2.1 (loss selection), G2.2 (sampling gain),
G2.3 (early B1 beat). Writes per-run metrics, a JSON gate report and a markdown memo.

    python -m src.evaluation.eval_pilot --runs outputs/pilot_l1_vs_l2 --b1 outputs/b1_val/b1_val_sweep.npz

Prediction modes per run (EMA weights of the final 15k-step checkpoint):
  one_step   : x0 = f_theta(T_t, t)
  iter_det   : S = 40 reverse sampler with gamma_rev = 0 (cold-diffusion residual correction)
  iter_stoch : S = 40 Variant B reverse sampler, gamma_rev = 1, K members -> sample 0 and mean
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.evaluation.metrics import energy_drift, radial_psd, reconstruction_metrics
from src.models.sampler import predict_x0, reverse_sample
from src.physics.fast_rollout import fvm_forward_per_sample
from src.training.trainer import TrainConfig, build_model, load_h5_to_device

METRICS = ("rmse", "psnr", "ssim", "hf_lsd", "e_pde", "energy_drift")


def load_ema(run_dir: Path, device, ckpt: str = "latest.pt"):
    sd = torch.load(run_dir / ckpt, map_location=device, weights_only=False)
    cfg = TrainConfig(**{k: (tuple(v) if k in ("channel_mults", "attention_resolutions") else v)
                         for k, v in sd["config"].items()})
    model = build_model(cfg).to(device)
    model.load_state_dict(sd["ema"])
    return model.eval(), cfg, int(sd["step"])


@torch.no_grad()
def _metrics(pred, v, sl) -> dict[str, np.ndarray]:
    m = reconstruction_metrics(pred, v["T0"][sl], v["mask"][sl])
    Ft = fvm_forward_per_sample(pred, v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl], v["mask"][sl],
                                v["t"][sl], tag="eval")
    n_m = v["mask"][sl].sum((1, 2, 3)).clamp(min=1)
    m["e_pde"] = ((Ft - v["T_t"][sl]) * v["mask"][sl]).pow(2).sum((1, 2, 3)) / n_m
    m["energy_drift"] = energy_drift(pred, v["T_t"][sl], v["mask"][sl])
    return {k: t.float().cpu().numpy() for k, t in m.items()}


@torch.no_grad()
def evaluate_run(run_dir: Path, v: dict, device, chunk: int, K: int, gamma: float) -> dict:
    model, cfg, step = load_ema(run_dir, device)
    n = v["T0"].shape[0]
    modes = ("one_step", "iter_det", "iter_stoch_s0", "iter_stoch_mean")
    out = {m: {k: [] for k in METRICS} for m in modes}
    psd = {m: [] for m in modes + ("target",)}
    n_nonfinite = 0
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        args = (v["T_t"][sl], v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl], v["mask"][sl])
        preds = {
            "one_step": predict_x0(model, *args, v["t"][sl]),
            "iter_det": reverse_sample(model, *args, v["t"][sl], t_max=cfg.t_max,
                                       macro_steps=cfg.macro_steps, sigma=cfg.sigma,
                                       gamma_rev=0.0, num_samples=1)[0],
        }
        st = reverse_sample(model, *args, v["t"][sl], t_max=cfg.t_max, macro_steps=cfg.macro_steps,
                            sigma=cfg.sigma, gamma_rev=gamma, num_samples=K)
        preds["iter_stoch_s0"] = st[0]
        preds["iter_stoch_mean"] = st.mean(0)
        for mode, p in preds.items():
            n_nonfinite += int((~torch.isfinite(p)).sum())
            for k, val in _metrics(p, v, sl).items():
                out[mode][k].append(val)
            psd[mode].append(radial_psd(p, v["mask"][sl]).cpu().numpy())
        psd["target"].append(radial_psd(v["T0"][sl], v["mask"][sl]).cpu().numpy())
        print(f"  {run_dir.name}: {sl.stop}/{n}", flush=True)
    res = {m: {k: np.concatenate(vs) for k, vs in d.items()} for m, d in out.items()}
    res["psd"] = {m: np.concatenate(vs) for m, vs in psd.items()}
    res["n_nonfinite"] = n_nonfinite
    res["step"] = step
    return res


# ---------------------------------------------------------------------------------------
def b1_selected(b1: dict, t_idx_buckets) -> dict[str, dict[str, np.ndarray]]:
    """Per-sample B1 metrics under three alpha-selection protocols, best regularizer/projection
    chosen by mean val RMSE (in B1's favour)."""
    regs = [str(r) for r in b1["regs"]]
    n = len(b1["indices"])
    out = {}
    # L-curve (per sample, per reg); projection p in {0 raw, 1 clipped}
    best = None
    for reg in regs:
        for p in (0, 1):
            li = b1[f"{reg}/lcurve_idx"]
            sel = {k: b1[f"{reg}/{k}"][np.arange(n), li, p] for k in ("rmse", "ssim", "hf_lsd", "psnr")}
            if best is None or sel["rmse"].mean() < best[0]:
                best = (sel["rmse"].mean(), sel, f"{reg}/{'clip' if p else 'raw'}")
    out["lcurve"] = {**best[1], "choice": best[2]}
    # Val oracle alpha*(t) per horizon bucket
    best = None
    for reg in regs:
        for p in (0, 1):
            R = b1[f"{reg}/rmse"][:, :, p]
            a_sel = np.zeros(n, dtype=int)
            for b in np.unique(t_idx_buckets):
                rows = t_idx_buckets == b
                a_sel[rows] = int(np.argmin(R[rows].mean(0)))
            sel = {k: b1[f"{reg}/{k}"][np.arange(n), a_sel, p] for k in ("rmse", "ssim", "hf_lsd", "psnr")}
            if best is None or sel["rmse"].mean() < best[0]:
                best = (sel["rmse"].mean(), sel, f"{reg}/{'clip' if p else 'raw'}")
    out["oracle_t"] = {**best[1], "choice": best[2]}
    # Per-sample oracle (upper bound)
    best = None
    for reg in regs:
        for p in (0, 1):
            R = b1[f"{reg}/rmse"][:, :, p]
            a_sel = np.argmin(R, axis=1)
            sel = {k: b1[f"{reg}/{k}"][np.arange(n), a_sel, p] for k in ("rmse", "ssim", "hf_lsd", "psnr")}
            if best is None or sel["rmse"].mean() < best[0]:
                best = (sel["rmse"].mean(), sel, f"{reg}/{'clip' if p else 'raw'}")
    out["oracle_sample"] = {**best[1], "choice": best[2]}
    return out


def horizon_bucket(t: np.ndarray) -> np.ndarray:
    return np.digitize(t, [0.004, 0.008])


def ms(x) -> str:
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.4f} ± {x.std(ddof=1) if len(x) > 1 else 0.0:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/pilot_l1_vs_l2")
    ap.add_argument("--val", default="data/val.h5")
    ap.add_argument("--b1", default="outputs/b1_val/b1_val_sweep.npz")
    ap.add_argument("--n-val", type=int, default=0, help="0 = full val.h5")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--primary-mode", default="iter_det")
    ap.add_argument("--out", default="outputs/pilot_l1_vs_l2/pilot_eval.json")
    ap.add_argument("--memo", default="paper/notes/pilot_l1_l2_summary.md")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    v = load_h5_to_device(args.val, device, n=args.n_val or None, with_obs=True)
    is_sharp = v["is_sharp"].cpu().numpy()
    t_np = v["t"].cpu().numpy()
    runs_root = Path(args.runs)
    run_dirs = sorted(p.parent for p in runs_root.glob("*/seed*/latest.pt"))
    cache_dir = runs_root / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    per_run: dict[str, dict] = {}
    for rd in run_dirs:
        rec, seed = rd.parent.name, rd.name
        cache = cache_dir / f"{rec}_{seed}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            res = z["res"].item()
        else:
            print(f"[eval] {rec}/{seed}", flush=True)
            res = evaluate_run(rd, v, device, args.chunk, args.K, args.gamma)
            np.savez(cache, res=np.array(res, dtype=object))
        per_run[f"{rec}/{seed}"] = res

    recs = sorted({k.split("/")[0] for k in per_run})
    modes = ("one_step", "iter_det", "iter_stoch_s0", "iter_stoch_mean")

    def agg(rec, mode, metric, subset=None):
        vals = []
        for k, r in per_run.items():
            if k.split("/")[0] != rec:
                continue
            x = r[mode][metric]
            vals.append(float(x[subset].mean() if subset is not None else x.mean()))
        return np.array(vals)

    summary = {}
    for rec in recs:
        summary[rec] = {}
        for mode in modes:
            summary[rec][mode] = {
                "rmse": agg(rec, mode, "rmse").tolist(),
                "rmse_smooth": agg(rec, mode, "rmse", ~is_sharp).tolist(),
                "rmse_sharp": agg(rec, mode, "rmse", is_sharp).tolist(),
                "ssim": agg(rec, mode, "ssim").tolist(),
                "ssim_sharp": agg(rec, mode, "ssim", is_sharp).tolist(),
                "hf_lsd": agg(rec, mode, "hf_lsd").tolist(),
                "hf_lsd_sharp": agg(rec, mode, "hf_lsd", is_sharp).tolist(),
                "psnr": agg(rec, mode, "psnr").tolist(),
                "e_pde": agg(rec, mode, "e_pde").tolist(),
                "energy_drift": agg(rec, mode, "energy_drift").tolist(),
            }

    # ---------------- G2.1 loss selection -----------------------------------------------
    pm = args.primary_mode
    mean = lambda rec, key: float(np.mean(summary[rec][pm][key]))  # noqa: E731
    g21 = {"primary_mode": pm}
    if len(recs) == 2:
        a, b = recs
        ssim_w = a if mean(a, "ssim_sharp") > mean(b, "ssim_sharp") else b
        lsd_w = a if mean(a, "hf_lsd") < mean(b, "hf_lsd") else b
        other = lambda r: b if r == a else a  # noqa: E731
        if ssim_w == lsd_w:
            win = ssim_w
            smooth_loss = mean(win, "rmse_smooth") / mean(other(win), "rmse_smooth") - 1.0
            g21.update(winner=win, sharp_ssim_and_lsd_agree=True,
                       smooth_rmse_penalty=smooth_loss,
                       tie_breaker_needed=bool(smooth_loss > 0.05))
        else:
            # Split decision: rank by sharp SSIM (primary criterion), report the conflict.
            win = ssim_w
            smooth_loss = mean(win, "rmse_smooth") / mean(other(win), "rmse_smooth") - 1.0
            g21.update(winner=win, sharp_ssim_and_lsd_agree=False,
                       smooth_rmse_penalty=smooth_loss,
                       tie_breaker_needed=bool(smooth_loss > 0.05))
        g21["passed"] = not g21["tie_breaker_needed"]
        winner = g21["winner"]
    else:
        winner = recs[0]
        g21.update(winner=winner, passed=False, note="need exactly two candidates")

    # ---------------- G2.2 sampling gain ------------------------------------------------
    g22 = {}
    for rec in recs:
        one = summary[rec]["one_step"]
        it = summary[rec][pm]
        g22[rec] = {
            "ssim_sharp_one_step": float(np.mean(one["ssim_sharp"])),
            "ssim_sharp_iter": float(np.mean(it["ssim_sharp"])),
            "hf_lsd_one_step": float(np.mean(one["hf_lsd"])),
            "hf_lsd_iter": float(np.mean(it["hf_lsd"])),
            "rmse_one_step": float(np.mean(one["rmse"])),
            "rmse_iter": float(np.mean(it["rmse"])),
            "n_nonfinite": int(sum(r["n_nonfinite"] for k, r in per_run.items() if k.startswith(rec))),
        }
        d = g22[rec]
        d["passed"] = (d["ssim_sharp_iter"] > d["ssim_sharp_one_step"]
                       and d["hf_lsd_iter"] < d["hf_lsd_one_step"] and d["n_nonfinite"] == 0)
    g22["passed"] = g22[winner]["passed"]

    # ---------------- G2.3 early B1 beat ------------------------------------------------
    g23 = {"available": False}
    if Path(args.b1).exists():
        b1 = dict(np.load(args.b1, allow_pickle=True))
        idx = b1["indices"]
        if idx.max() < len(t_np):
            sel = b1_selected(b1, horizon_bucket(b1["t"]))
            sharp_sub = b1["is_sharp"].astype(bool)
            model_rmse = np.array([r[pm]["rmse"][idx].mean() for k, r in per_run.items() if k.startswith(winner)])
            model_ssim_sharp = np.array([r[pm]["ssim"][idx][sharp_sub].mean()
                                         for k, r in per_run.items() if k.startswith(winner)])
            raw = None
            g23 = {"available": True, "n_samples": int(len(idx)),
                   "model": {"rmse": model_rmse.tolist(), "ssim_sharp": model_ssim_sharp.tolist()},
                   "b1": {}}
            for proto, s in sel.items():
                g23["b1"][proto] = {"choice": s["choice"], "rmse": float(s["rmse"].mean()),
                                    "ssim_sharp": float(s["ssim"][sharp_sub].mean()),
                                    "hf_lsd": float(s["hf_lsd"].mean())}
            ref = g23["b1"]["oracle_t"]
            g23["passed"] = bool(model_rmse.max() < ref["rmse"] and model_ssim_sharp.min() > ref["ssim_sharp"])
            g23["passed_vs_per_sample_oracle"] = bool(
                model_rmse.max() < g23["b1"]["oracle_sample"]["rmse"]
                and model_ssim_sharp.min() > g23["b1"]["oracle_sample"]["ssim_sharp"])
            # Strict: beat the best B1 protocol on each metric separately (every seed).
            best_rmse = min(p["rmse"] for p in g23["b1"].values())
            best_ssim = max(p["ssim_sharp"] for p in g23["b1"].values())
            g23["passed_strict_best_protocol_per_metric"] = bool(
                model_rmse.max() < best_rmse and model_ssim_sharp.min() > best_ssim)
            g23["b1_cg_converged_frac"] = {str(r): float(b1[f"{r}/converged"].mean()) for r in b1["regs"]}
            del raw

    report = {"G2.1": g21, "G2.2": g22, "G2.3": g23, "summary": summary,
              "runs": {k: {"step": r["step"]} for k, r in per_run.items()}}
    Path(args.out).write_text(json.dumps(report, indent=2))
    # Radial PSD curves for later figures
    np.savez(Path(args.out).with_suffix(".psd.npz"),
             **{f"{k}/{m}": r["psd"][m].mean(0) for k, r in per_run.items() for m in r["psd"]})
    print(json.dumps({k: report[k] for k in ("G2.1", "G2.2", "G2.3")}, indent=2))
    write_memo(Path(args.memo), report, recs, modes)


def write_memo(path: Path, rep: dict, recs, modes) -> None:
    S = rep["summary"]
    L = ["# Phase 2 Pilot — Masked L1 vs. L2 (auto-generated tables)", "",
         "3 seeds (101, 202, 303) × 15k steps, λ_pde = 0, EMA weights, full `val.h5` (1000 samples).",
         "Mean ± std across seeds of per-seed means.", ""]
    for mode in modes:
        L += [f"### Mode `{mode}`", "",
              "| Loss | RMSE | RMSE smooth | RMSE sharp | SSIM | SSIM sharp | HF-LSD (dB) | E_pde | ΔE_rel |",
              "|---|---|---|---|---|---|---|---|---|"]
        for rec in recs:
            d = S[rec][mode]
            L.append(f"| `{rec}` | {ms(d['rmse'])} | {ms(d['rmse_smooth'])} | {ms(d['rmse_sharp'])} | "
                     f"{ms(d['ssim'])} | {ms(d['ssim_sharp'])} | {ms(d['hf_lsd'])} | "
                     f"{ms(d['e_pde'])} | {ms(d['energy_drift'])} |")
        L.append("")
    L += ["## Gates", "", "```json",
          json.dumps({k: rep[k] for k in ("G2.1", "G2.2", "G2.3")}, indent=2), "```", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"memo -> {path}")


if __name__ == "__main__":
    main()
