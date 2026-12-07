"""Unified final test evaluation on test_id.h5 (1000) & test_ood.h5 (800) for B0, D0, D1, D2.

Model nomenclature:
  B0 : Tikhonov Deterministico (h1_gradient/clip with val-calibrated oracle alpha*(t))
  D0 : Isotropic Diffusion (5 seeds x 100k, B2, 27,020,481 params)
  D1 : Anisotropic Diffusion (5 seeds x 100k, A1, lambda_pde=0, 27,020,481 params)
  D2 : Physics-Informed Anisotropic Diffusion (5 seeds x 100k, OURS, lambda_pde=2.0, 27,020,481 params)

Outputs per model into ``--out-dir`` (default ``outputs/final_eval``):
  - ``results_<MODEL>.json`` : per-seed & aggregate metrics (global, smooth, sharp, per-geometry,
    bi-material pocket, UQ K=32 calibration + reliability curve)
  - ``psd_<MODEL>.npz``      : mean radial Fourier PSD on test_id and test_ood
  - ``qual_<MODEL>.npz``     : showcase fields (seed 101) for paper figures (NACA, Gear, Flange, Rotor)

Usage:
    python -m src.evaluation.eval_final_test --model B0 --workers 16
    python -m src.evaluation.eval_final_test --model D0
    python -m src.evaluation.eval_final_test --model D1
    python -m src.evaluation.eval_final_test --model D2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import torch

from src.baselines.isotropic_ddpm import B2Config, CosineDDPMSchedule, build_b2_model, sample_b2
from src.evaluation.eval_pilot import load_ema
from src.evaluation.metrics import energy_drift, radial_psd, reconstruction_metrics, uq_metrics
from src.models.sampler import reverse_sample
from src.physics.fast_rollout import fvm_forward_per_sample

SEEDS = (101, 202, 303, 404, 505)
ECE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# --------------------------------------------------------------------------------------
# Helpers for loading test splits + metadata
# --------------------------------------------------------------------------------------
def load_split(path: str | Path, device: torch.device | None = None) -> dict:
    with h5py.File(path, "r") as f:
        out = {
            k: np.asarray(f[k][:], dtype=np.float32)
            for k in ("T0", "T_t", "k_xx", "k_xy", "k_yy", "mask", "pocket_mask")
        }
        out["t"] = np.asarray(f["t"][:], dtype=np.float32)
        out["geometry"] = np.array([x.decode() for x in f["geometry"][:]])
        out["topology"] = np.array([x.decode() for x in f["topology"][:]])
        out["material"] = np.array([x.decode() for x in f["material"][:]])
        out["source_category"] = np.array([x.decode() for x in f["source_category"][:]])
        out["is_sharp"] = out["source_category"] == "sharp_defect"
        out["has_pocket"] = out["pocket_mask"].sum(axis=(1, 2)) > 0.5
    if device is not None:
        for k in ("T0", "T_t", "k_xx", "k_xy", "k_yy", "mask"):
            out[k + "_t"] = torch.from_numpy(out[k]).unsqueeze(1).to(device)
        out["t_t"] = torch.from_numpy(out["t"]).to(device)
    return out


def stratified_indices(split: dict, n: int = 200) -> np.ndarray:
    """Deterministic stratified subset (balanced across geometries and sharp/smooth)."""
    total = len(split["t"])
    if n >= total:
        return np.arange(total)
    geoms = sorted(np.unique(split["geometry"]).tolist())
    per_g = n // len(geoms)
    idxs = []
    for g in geoms:
        gm = split["geometry"] == g
        sh = np.where(gm & split["is_sharp"])[0]
        sm = np.where(gm & (~split["is_sharp"]))[0]
        k_sh = min(len(sh), per_g // 2)
        k_sm = min(len(sm), per_g - k_sh)
        idxs.append(sh[:k_sh])
        idxs.append(sm[:k_sm])
    return np.sort(np.concatenate(idxs))


def pick_showcase_indices(ood_split: dict) -> dict[str, int]:
    """Select 1 representative high-anisotropy sample per OOD geometry (preferring sharp/pocket)."""
    chosen = {}
    for g in ("naca_4digit_airfoil", "involute_spur_gear", "multi_bolt_flange", "slotted_brake_rotor"):
        gm = ood_split["geometry"] == g
        if g == "slotted_brake_rotor":
            cand = np.where(gm & ood_split["has_pocket"])[0]
            if len(cand) == 0:
                cand = np.where(gm)[0]
        else:
            cand = np.where(gm & ood_split["is_sharp"] & (ood_split["t"] >= 0.005))[0]
            if len(cand) == 0:
                cand = np.where(gm)[0]
        chosen[g] = int(cand[0])
    return chosen


def summarize_per_sample(arr: dict[str, np.ndarray], split: dict) -> dict:
    """Aggregate per-sample metrics globally, by smooth/sharp, per-geometry, and bi-material pocket."""
    def _agg(m_idx: np.ndarray) -> dict[str, float]:
        if not np.any(m_idx):
            return {}
        return {k: float(v[m_idx].mean()) for k, v in arr.items()}

    all_m = np.ones(len(split["t"]), dtype=bool)
    out = {
        "all": _agg(all_m),
        "smooth": _agg(~split["is_sharp"]),
        "sharp": _agg(split["is_sharp"]),
        "by_geometry": {},
    }
    for g in sorted(np.unique(split["geometry"]).tolist()):
        out["by_geometry"][g] = _agg(split["geometry"] == g)
        out["by_geometry"][g + "_sharp"] = _agg((split["geometry"] == g) & split["is_sharp"])
    if np.any(split["has_pocket"]):
        out["bimaterial_pocket"] = _agg(split["has_pocket"])
    return out


# --------------------------------------------------------------------------------------
# B0 (Tikhonov Deterministico) — val-calibrated oracle alpha*(t) on CPU
# --------------------------------------------------------------------------------------
def fit_b0_alpha_schedule_from_val(b1_val_npz: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Fit horizon-bucketed oracle alpha*(t) strictly on val.h5 (no test leakage)."""
    z = np.load(b1_val_npz, allow_pickle=True)
    alphas = z["alphas"]
    t_val = z["t"]
    # h1_gradient with non-negative clip (index 1) was best on val.h5
    rmse = z["h1_gradient/rmse"][:, :, 1]  # (n_val, n_alphas)
    edges = np.quantile(t_val, [0.0, 0.25, 0.5, 0.75, 1.0])
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bucket_alphas = []
    for b in range(4):
        sel = (t_val >= edges[b]) & (t_val < edges[b + 1])
        best_idx = int(np.argmin(rmse[sel].mean(axis=0)))
        bucket_alphas.append(float(alphas[best_idx]))
    return edges, np.array(bucket_alphas, dtype=np.float64)


def _b0_worker(args):
    idx, T_t, kxx, kxy, kyy, mask, T0, t, alpha, max_iter = args
    torch.set_num_threads(1)
    from src.baselines.tikhonov import _prepare_sparse_system, _solve_from_sparse

    to4 = lambda a: torch.from_numpy(a).double().view(1, 1, *a.shape)  # noqa: E731
    kxx4, kxy4, kyy4, m4, T04, Tt4 = map(to4, (kxx, kxy, kyy, mask, T0, T_t))
    A, R, solid, n_steps = _prepare_sparse_system(
        kxx4, kxy4, kyy4, m4, t=float(t), reg_type="h1_gradient", cfl_safety=0.5, qk=None
    )
    y = T_t.astype(np.float64).ravel()[solid]
    x, _, _, _, _, conv = _solve_from_sparse(
        y, A, R, n_steps, alpha=float(alpha), method="cg", grad_tol=1e-7, max_iter=max_iter
    )
    full = np.zeros(mask.size, dtype=np.float64)
    full[solid] = np.maximum(x, 0.0)
    pred_np = full.reshape(mask.shape).astype(np.float32)

    pred4 = torch.from_numpy(pred_np).view(1, 1, *mask.shape)
    met = reconstruction_metrics(pred4, T04.float(), m4.float())
    Ft = fvm_forward_per_sample(
        pred4, kxx4.float(), kxy4.float(), kyy4.float(), m4.float(),
        torch.tensor([float(t)], dtype=torch.float32), tag="b0_eval",
    )
    n_m = m4.float().sum((1, 2, 3)).clamp(min=1.0)
    met["e_pde"] = ((Ft - Tt4.float()) * m4.float()).pow(2).sum((1, 2, 3)) / n_m
    met["energy_drift"] = energy_drift(pred4, Tt4.float(), m4.float())
    psd = radial_psd(pred4, m4.float())[0].numpy()
    return idx, {k: float(v.item()) for k, v in met.items()}, psd, pred_np, bool(conv)


def eval_b0(splits: dict[str, dict], b1_val_npz: str, workers: int, out_dir: Path) -> None:
    edges, bucket_alphas = fit_b0_alpha_schedule_from_val(b1_val_npz)
    print(f"[B0] Val-calibrated alpha*(t): edges={edges.round(5).tolist()} alphas={bucket_alphas.tolist()}", flush=True)

    report = {"model": "B0", "name": "Tikhonov Deterministico", "val_edges": edges.tolist(),
              "val_alphas": bucket_alphas.tolist(), "splits": {}}
    psd_save = {}
    qual_save = {}

    for sname, sp in splits.items():
        n = len(sp["t"])
        showcase = pick_showcase_indices(sp) if sname == "test_ood" else {}
        showcase_set = set(showcase.values())
        jobs = []
        for i in range(n):
            b = int(np.clip(np.searchsorted(edges, sp["t"][i], side="right") - 1, 0, len(bucket_alphas) - 1))
            jobs.append((
                i, sp["T_t"][i], sp["k_xx"][i], sp["k_xy"][i], sp["k_yy"][i],
                sp["mask"][i], sp["T0"][i], float(sp["t"][i]), float(bucket_alphas[b]), 250,
            ))
        t0 = time.time()
        mets = {k: np.zeros(n, dtype=np.float64) for k in ("rmse", "psnr", "ssim", "hf_lsd", "e_pde", "energy_drift")}
        psds = []
        conv_count = 0
        with Pool(workers) as pool:
            for done, (i, m, psd, pred_np, conv) in enumerate(pool.imap_unordered(_b0_worker, jobs), 1):
                for k, v in m.items():
                    mets[k][i] = v
                psds.append(psd)
                conv_count += int(conv)
                if i in showcase_set:
                    gname = [g for g, gi in showcase.items() if gi == i][0]
                    qual_save[f"{gname}/pred"] = pred_np
                    qual_save[f"{gname}/T0"] = sp["T0"][i]
                    qual_save[f"{gname}/T_t"] = sp["T_t"][i]
                    qual_save[f"{gname}/mask"] = sp["mask"][i]
                    qual_save[f"{gname}/k_xx"] = sp["k_xx"][i]
                    qual_save[f"{gname}/k_xy"] = sp["k_xy"][i]
                    qual_save[f"{gname}/k_yy"] = sp["k_yy"][i]
                    qual_save[f"{gname}/pocket_mask"] = sp["pocket_mask"][i]
                    qual_save[f"{gname}/t"] = np.array(sp["t"][i])
                if done % 200 == 0 or done == n:
                    print(f"[B0 {sname}] {done}/{n} ({time.time() - t0:.0f}s)", flush=True)
        report["splits"][sname] = {
            "seed0": summarize_per_sample(mets, sp),
            "cg_converged_frac": float(conv_count / n),
        }
        psd_save[f"{sname}/pred"] = np.mean(psds, axis=0)
        # Also save target PSD once
        T0_t = torch.from_numpy(sp["T0"]).unsqueeze(1)
        m_t = torch.from_numpy(sp["mask"]).unsqueeze(1)
        psd_save[f"{sname}/target"] = radial_psd(T0_t, m_t).mean(0).numpy()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_B0.json").write_text(json.dumps(report, indent=2))
    np.savez(out_dir / "psd_B0.npz", **psd_save)
    np.savez(out_dir / "qual_B0.npz", **qual_save)
    print(f"[B0] Saved results to {out_dir}", flush=True)


# --------------------------------------------------------------------------------------
# Neural models D0 (B2), D1 (A1), D2 (OURS) — 5 seeds on GPU
# --------------------------------------------------------------------------------------
def load_d0_ema(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, B2Config, CosineDDPMSchedule]:
    sd = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
    cfg_raw = {k: (tuple(v) if k in ("channel_mults", "attention_resolutions") else v)
               for k, v in sd["config"].items()}
    cfg = B2Config(**cfg_raw)
    model = build_b2_model(cfg).to(device)
    model.load_state_dict(sd["ema"])
    sched = CosineDDPMSchedule(cfg.num_timesteps, device=device)
    return model.eval(), cfg, sched


def reliability_curve(samples: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    s_solid = samples.float()[:, mask > 0.5]
    t_solid = target.float()[mask > 0.5]
    curve = {}
    for lvl in ECE_LEVELS:
        a = 0.5 * (1.0 - lvl)
        q_lo = torch.quantile(s_solid, a, dim=0)
        q_hi = torch.quantile(s_solid, 1.0 - a, dim=0)
        curve[f"{lvl:.1f}"] = float(((t_solid >= q_lo) & (t_solid <= q_hi)).float().mean().item())
    return curve


@torch.no_grad()
def eval_neural_model(
    model_id: str,
    splits: dict[str, dict],
    device: torch.device,
    out_dir: Path,
    uq_n: int = 200,
    K: int = 32,
    gamma_rev: float = 0.5,
    chunk_det: int = 200,
    chunk_uq: int = 16,
) -> None:
    if model_id == "D0":
        name = "Isotropic Diffusion"
        run_dirs = {s: Path(f"outputs/b2_isotropic_ddpm/seed{s}") for s in SEEDS}
    elif model_id == "D1":
        name = "Anisotropic Diffusion"
        run_dirs = {s: Path(f"outputs/a1_aniso_no_pde/masked_l1/seed{s}") for s in SEEDS}
    elif model_id == "D2":
        name = "Physics-Informed Anisotropic Diffusion"
        run_dirs = {s: Path(f"outputs/ours_piad/masked_l1/seed{s}") for s in SEEDS}
    else:
        raise ValueError(model_id)

    report = {"model": model_id, "name": name, "gamma_rev": gamma_rev, "K": K, "uq_n": uq_n, "splits": {}}
    psd_save = {}
    qual_save = {}

    for sname, sp in splits.items():
        report["splits"][sname] = {}
        n = len(sp["t"])
        uq_idxs = stratified_indices(sp, n=uq_n)
        showcase = pick_showcase_indices(sp) if sname == "test_ood" else {}
        psd_seeds = []

        for seed in SEEDS:
            rd = run_dirs[seed]
            t0 = time.time()
            if model_id == "D0":
                net, cfg, sched = load_d0_ema(rd, device)
            else:
                net, cfg, _ = load_ema(rd, device)
                sched = None

            # 1) Full deterministic evaluation (S=40)
            mets = {k: [] for k in ("rmse", "psnr", "ssim", "hf_lsd", "e_pde", "energy_drift")}
            psds = []
            preds_all = np.zeros((n, 64, 64), dtype=np.float32) if (seed == SEEDS[0] and showcase) else None
            for i in range(0, n, chunk_det):
                sl = slice(i, min(n, i + chunk_det))
                if model_id == "D0":
                    pred = sample_b2(
                        net, sp["T_t_t"][sl], sp["mask_t"][sl], sp["t_t"][sl],
                        sched, sampling_steps=cfg.sampling_steps, eta=0.0, num_samples=1,
                        t_max=cfg.t_max, amp=True,
                    )[0]
                else:
                    pred = reverse_sample(
                        net, sp["T_t_t"][sl], sp["k_xx_t"][sl], sp["k_xy_t"][sl], sp["k_yy_t"][sl],
                        sp["mask_t"][sl], sp["t_t"][sl], t_max=cfg.t_max, macro_steps=cfg.macro_steps,
                        sigma=cfg.sigma, gamma_rev=0.0, num_samples=1,
                    )[0]
                if preds_all is not None:
                    preds_all[sl] = pred[:, 0].cpu().numpy()
                m = reconstruction_metrics(pred, sp["T0_t"][sl], sp["mask_t"][sl])
                Ft = fvm_forward_per_sample(
                    pred, sp["k_xx_t"][sl], sp["k_xy_t"][sl], sp["k_yy_t"][sl],
                    sp["mask_t"][sl], sp["t_t"][sl], tag="eval_final",
                )
                n_m = sp["mask_t"][sl].sum((1, 2, 3)).clamp(min=1.0)
                m["e_pde"] = ((Ft - sp["T_t_t"][sl]) * sp["mask_t"][sl]).pow(2).sum((1, 2, 3)) / n_m
                m["energy_drift"] = energy_drift(pred, sp["T_t_t"][sl], sp["mask_t"][sl])
                for k, v in m.items():
                    mets[k].append(v.float().cpu().numpy())
                psds.append(radial_psd(pred, sp["mask_t"][sl]).cpu().numpy())

            arr = {k: np.concatenate(vs) for k, vs in mets.items()}
            psd_seeds.append(np.concatenate(psds, axis=0).mean(0))
            seed_res = summarize_per_sample(arr, sp)

            # 2) Stochastic UQ evaluation (K=32) on stratified uq_idxs
            u_idx_t = torch.from_numpy(uq_idxs).to(device)
            samples_list = []
            for j in range(0, len(uq_idxs), chunk_uq):
                sub = u_idx_t[j:j + chunk_uq]
                if model_id == "D0":
                    s_ens = sample_b2(
                        net, sp["T_t_t"][sub], sp["mask_t"][sub], sp["t_t"][sub],
                        sched, sampling_steps=cfg.sampling_steps, eta=1.0, num_samples=K,
                        t_max=cfg.t_max, amp=True,
                    )
                else:
                    s_ens = reverse_sample(
                        net, sp["T_t_t"][sub], sp["k_xx_t"][sub], sp["k_xy_t"][sub], sp["k_yy_t"][sub],
                        sp["mask_t"][sub], sp["t_t"][sub], t_max=cfg.t_max, macro_steps=cfg.macro_steps,
                        sigma=cfg.sigma, gamma_rev=gamma_rev, num_samples=K,
                    )
                samples_list.append(s_ens.cpu())
            samples_all = torch.cat(samples_list, dim=1)  # (K, uq_n, 1, H, W)
            tgt_uq = sp["T0_t"][u_idx_t].cpu()
            msk_uq = sp["mask_t"][u_idx_t].cpu()
            seed_res["uq"] = uq_metrics(samples_all, tgt_uq, msk_uq)
            seed_res["uq_reliability"] = reliability_curve(samples_all, tgt_uq, msk_uq)

            # Save qualitative showcase for seed 101 on test_ood (including UQ mean & std!)
            if seed == SEEDS[0] and showcase:
                for gname, gi in showcase.items():
                    qual_save[f"{gname}/pred"] = preds_all[gi]
                    gi_t = torch.tensor([gi], device=device)
                    if model_id == "D0":
                        q_ens = sample_b2(
                            net, sp["T_t_t"][gi_t], sp["mask_t"][gi_t], sp["t_t"][gi_t],
                            sched, sampling_steps=cfg.sampling_steps, eta=1.0, num_samples=K,
                            t_max=cfg.t_max, amp=True,
                        )
                    else:
                        q_ens = reverse_sample(
                            net, sp["T_t_t"][gi_t], sp["k_xx_t"][gi_t], sp["k_xy_t"][gi_t], sp["k_yy_t"][gi_t],
                            sp["mask_t"][gi_t], sp["t_t"][gi_t], t_max=cfg.t_max, macro_steps=cfg.macro_steps,
                            sigma=cfg.sigma, gamma_rev=gamma_rev, num_samples=K,
                        )
                    qual_save[f"{gname}/uq_mean"] = q_ens.mean(0)[0, 0].cpu().numpy()
                    qual_save[f"{gname}/uq_std"] = q_ens.std(0)[0, 0].cpu().numpy()

            report["splits"][sname][f"seed{seed}"] = seed_res
            print(
                f"[{model_id} {sname} seed{seed}] rmse={seed_res['all']['rmse']:.4f} "
                f"ssim={seed_res['all']['ssim']:.4f} dE={seed_res['all']['energy_drift']*100:.2f}% "
                f"cov90={seed_res['uq']['cov90']*100:.1f}% r={seed_res['uq']['pearson_r']:.3f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
            del net
            torch.cuda.empty_cache()

        psd_save[f"{sname}/pred"] = np.mean(psd_seeds, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"results_{model_id}.json").write_text(json.dumps(report, indent=2))
    np.savez(out_dir / f"psd_{model_id}.npz", **psd_save)
    np.savez(out_dir / f"qual_{model_id}.npz", **qual_save)
    print(f"[{model_id}] Saved results to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["B0", "D0", "D1", "D2"])
    ap.add_argument("--test-id", default="data/test_id.h5")
    ap.add_argument("--test-ood", default="data/test_ood.h5")
    ap.add_argument("--b1-val", default="outputs/b1_val/b1_val_sweep.npz")
    ap.add_argument("--out-dir", default="outputs/final_eval")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--uq-n", type=int, default=200)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--gamma-rev", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.model == "B0":
        splits = {
            "test_id": load_split(args.test_id, device=None),
            "test_ood": load_split(args.test_ood, device=None),
        }
        eval_b0(splits, args.b1_val, args.workers, out_dir)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        splits = {
            "test_id": load_split(args.test_id, device=device),
            "test_ood": load_split(args.test_ood, device=device),
        }
        eval_neural_model(
            args.model, splits, device, out_dir,
            uq_n=args.uq_n, K=args.K, gamma_rev=args.gamma_rev,
        )


if __name__ == "__main__":
    main()
