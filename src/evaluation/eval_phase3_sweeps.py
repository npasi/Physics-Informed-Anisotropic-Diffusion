"""Phase 3 validation sweeps on val.h5:
1) Select optimal lambda_pde in {0.1, 0.5, 1.0, 2.0, 5.0} by comparing RMSE, sharp SSIM,
   HF-LSD, forward PDE residual E_pde, and unoptimized energy drift Delta_E_rel against A1.
2) Calibrate reverse UQ noise scale gamma_rev on val.h5 (K=32 ensemble) for ECE, 90% coverage
   in [85%, 95%], and Error-Std Pearson r / Spearman rho > 0.50 (Gate G3.5).

Usage:
    python -m src.evaluation.eval_phase3_sweeps \
        --sweep-dir outputs/sweep_lambda_pde \
        --a1-ref outputs/pilot_l1_vs_l2/masked_l1/seed101 \
        --out outputs/sweep_lambda_pde/phase3_sweep_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.evaluation.eval_pilot import load_ema
from src.evaluation.metrics import energy_drift, reconstruction_metrics, uq_metrics
from src.models.sampler import reverse_sample
from src.physics.fast_rollout import fvm_forward_per_sample
from src.training.trainer import load_h5_to_device


@torch.no_grad()
def eval_deterministic(run_dir: Path, v: dict, device: torch.device, chunk: int = 250) -> dict[str, float]:
    model, cfg, step = load_ema(run_dir, device)
    n = int(v["T0"].shape[0])
    is_sharp = v["is_sharp"].cpu().numpy()
    acc = {k: [] for k in ("rmse", "psnr", "ssim", "hf_lsd", "e_pde", "energy_drift")}
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        pred = reverse_sample(
            model, v["T_t"][sl], v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl], v["mask"][sl],
            v["t"][sl], t_max=cfg.t_max, macro_steps=cfg.macro_steps, sigma=cfg.sigma,
            gamma_rev=0.0, num_samples=1,
        )[0]
        m = reconstruction_metrics(pred, v["T0"][sl], v["mask"][sl])
        Ft = fvm_forward_per_sample(
            pred, v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl], v["mask"][sl], v["t"][sl], tag="eval_p3"
        )
        n_m = v["mask"][sl].sum((1, 2, 3)).clamp(min=1.0)
        m["e_pde"] = ((Ft - v["T_t"][sl]) * v["mask"][sl]).pow(2).sum((1, 2, 3)) / n_m
        m["energy_drift"] = energy_drift(pred, v["T_t"][sl], v["mask"][sl])
        for k, t in m.items():
            acc[k].append(t.float().cpu().numpy())
    arr = {k: np.concatenate(vs) for k, vs in acc.items()}
    return {
        "step": step,
        "lambda_pde": float(cfg.lambda_pde),
        "rmse": float(arr["rmse"].mean()),
        "rmse_smooth": float(arr["rmse"][~is_sharp].mean()),
        "rmse_sharp": float(arr["rmse"][is_sharp].mean()),
        "ssim": float(arr["ssim"].mean()),
        "ssim_sharp": float(arr["ssim"][is_sharp].mean()),
        "hf_lsd": float(arr["hf_lsd"].mean()),
        "e_pde": float(arr["e_pde"].mean()),
        "energy_drift": float(arr["energy_drift"].mean()),
    }


@torch.no_grad()
def sweep_gamma_rev(
    run_dir: Path,
    v: dict,
    device: torch.device,
    gammas: list[float],
    K: int = 32,
    n_val: int = 128,
    chunk: int = 16,
) -> dict[str, dict[str, float]]:
    model, cfg, _ = load_ema(run_dir, device)
    n = min(n_val, int(v["T0"].shape[0]))
    out = {}
    for g in gammas:
        samples_list = []
        for i in range(0, n, chunk):
            sl = slice(i, min(n, i + chunk))
            s = reverse_sample(
                model, v["T_t"][sl], v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl], v["mask"][sl],
                v["t"][sl], t_max=cfg.t_max, macro_steps=cfg.macro_steps, sigma=cfg.sigma,
                gamma_rev=float(g), num_samples=K,
            )
            samples_list.append(s.cpu())
        samples = torch.cat(samples_list, dim=1)  # (K, n, 1, H, W)
        m = uq_metrics(samples, v["T0"][:n].cpu(), v["mask"][:n].cpu())
        out[f"{g:.3f}"] = m
        print(f"  gamma={g:.3f}: r={m['pearson_r']:.3f} rho={m['spearman_rho']:.3f} "
              f"cov90={m['cov90']:.3f} cov95={m['cov95']:.3f} ece={m['ece']:.4f} "
              f"mean_rmse={m['mean_rmse']:.4f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", default="outputs/sweep_lambda_pde")
    ap.add_argument("--a1-ref", default="outputs/pilot_l1_vs_l2/masked_l1/seed101")
    ap.add_argument("--val", default="data/val.h5")
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--uq-n", type=int, default=128)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--gammas", nargs="*", type=float, default=[0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--out", default="outputs/sweep_lambda_pde/phase3_sweep_report.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = load_h5_to_device(args.val, device, n=args.n_val, with_obs=True)

    lpde_results = {}
    a1_path = Path(args.a1_ref)
    if (a1_path / "latest.pt").exists():
        print("[eval] A1 reference", flush=True)
        lpde_results["A1_ref_0.0"] = eval_deterministic(a1_path, v, device)

    sweep_root = Path(args.sweep_dir)
    candidates = sorted(p.parent for p in sweep_root.rglob("latest.pt"))
    for rd in candidates:
        tag = str(rd.relative_to(sweep_root))
        print(f"[eval] {tag}", flush=True)
        lpde_results[tag] = eval_deterministic(rd, v, device)

    # Pick best lambda_pde: lowest RMSE among runs that cut E_pde vs A1 (or lowest RMSE overall)
    sweep_only = {k: val for k, val in lpde_results.items() if k != "A1_ref_0.0"}
    best_tag = min(sweep_only, key=lambda k: (sweep_only[k]["rmse"], sweep_only[k]["e_pde"])) if sweep_only else None
    best_rd = next((rd for rd in candidates if str(rd.relative_to(sweep_root)) == best_tag), None)

    gamma_results = {}
    if best_rd is not None:
        print(f"[UQ gamma_rev sweep] on {best_tag} (K={args.K}, n={args.uq_n})", flush=True)
        gamma_results = sweep_gamma_rev(best_rd, v, device, args.gammas, K=args.K, n_val=args.uq_n)

    report = {
        "lambda_pde_sweep": lpde_results,
        "best_lambda_pde_tag": best_tag,
        "best_lambda_pde": sweep_only[best_tag]["lambda_pde"] if best_tag else None,
        "gamma_rev_sweep": gamma_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
