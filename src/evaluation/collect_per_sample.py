"""Fast per-sample deterministic metric collector (no UQ) for statistical testing on test_id & test_ood.

Saves ``outputs/final_eval/per_sample_<MODEL>.npz`` containing arrays of shape (n_seeds, N)
for ``rmse``, ``ssim``, ``energy_drift``, ``e_pde`` on both ``test_id`` (N=1000) and ``test_ood`` (N=800),
using the exact same ``latest.pt`` checkpoints as ``eval_final_test.py``.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from src.baselines.isotropic_ddpm import sample_b2
from src.evaluation.eval_final_test import (
    SEEDS,
    _b0_worker,
    fit_b0_alpha_schedule_from_val,
    load_d0_ema,
    load_ema,
    load_split,
)
from src.evaluation.metrics import energy_drift, masked_rmse, masked_sobolev_h1, masked_ssim
from src.models.sampler import reverse_sample
from src.physics.fast_rollout import fvm_forward_per_sample


def collect_b0(splits: dict, b1_val_npz: str, workers: int, out_dir: Path) -> None:
    edges, bucket_alphas = fit_b0_alpha_schedule_from_val(b1_val_npz)
    save = {}
    for sname, sp in splits.items():
        n = len(sp["t"])
        jobs = []
        for i in range(n):
            b = int(np.clip(np.searchsorted(edges, sp["t"][i], side="right") - 1, 0, len(bucket_alphas) - 1))
            jobs.append((
                i, sp["T_t"][i], sp["k_xx"][i], sp["k_xy"][i], sp["k_yy"][i],
                sp["mask"][i], sp["T0"][i], float(sp["t"][i]), float(bucket_alphas[b]), 250,
            ))
        t0 = time.time()
        mets = {k: np.zeros((1, n), dtype=np.float64) for k in ("rmse", "ssim", "energy_drift", "e_pde", "sobolev_h1")}
        with Pool(workers) as pool:
            for i, m, _, pred_np, _ in pool.imap_unordered(_b0_worker, jobs):
                for k in ("rmse", "ssim", "energy_drift", "e_pde"):
                    mets[k][0, i] = m[k]
                p4 = torch.from_numpy(pred_np).view(1, 1, *pred_np.shape)
                t4 = torch.from_numpy(sp["T0"][i]).view(1, 1, *pred_np.shape)
                m4 = torch.from_numpy(sp["mask"][i]).view(1, 1, *pred_np.shape)
                mets["sobolev_h1"][0, i] = float(masked_sobolev_h1(p4, t4, m4).item())
        for k, v in mets.items():
            save[f"{sname}/{k}"] = v
        save[f"{sname}/is_sharp"] = sp["is_sharp"]
        print(f"[B0 {sname}] collected {n} samples in {time.time()-t0:.1f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "per_sample_B0.npz", **save)


@torch.no_grad()
def collect_neural(model_id: str, splits: dict, device: torch.device, out_dir: Path, chunk: int = 200) -> None:
    if model_id == "D0":
        run_dirs = {s: Path(f"outputs/b2_isotropic_ddpm/seed{s}") for s in SEEDS}
    elif model_id == "D1":
        run_dirs = {s: Path(f"outputs/a1_aniso_no_pde/masked_l1/seed{s}") for s in SEEDS}
    elif model_id == "D2":
        run_dirs = {s: Path(f"outputs/ours_piad/masked_l1/seed{s}") for s in SEEDS}
    else:
        raise ValueError(model_id)

    save = {}
    for sname, sp in splits.items():
        n = len(sp["t"])
        mets = {k: np.zeros((len(SEEDS), n), dtype=np.float64) for k in ("rmse", "ssim", "energy_drift", "e_pde", "sobolev_h1")}
        for s_idx, seed in enumerate(SEEDS):
            t0 = time.time()
            rd = run_dirs[seed]
            if model_id == "D0":
                net, cfg, sched = load_d0_ema(rd, device)
            else:
                net, cfg, _ = load_ema(rd, device)
                sched = None
            for i in range(0, n, chunk):
                sl = slice(i, min(n, i + chunk))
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
                mets["rmse"][s_idx, sl] = masked_rmse(pred, sp["T0_t"][sl], sp["mask_t"][sl]).cpu().numpy()
                mets["ssim"][s_idx, sl] = masked_ssim(pred, sp["T0_t"][sl], sp["mask_t"][sl]).cpu().numpy()
                mets["sobolev_h1"][s_idx, sl] = masked_sobolev_h1(pred, sp["T0_t"][sl], sp["mask_t"][sl]).cpu().numpy()
                mets["energy_drift"][s_idx, sl] = energy_drift(pred, sp["T_t_t"][sl], sp["mask_t"][sl]).cpu().numpy()
                Ft = fvm_forward_per_sample(
                    pred, sp["k_xx_t"][sl], sp["k_xy_t"][sl], sp["k_yy_t"][sl],
                    sp["mask_t"][sl], sp["t_t"][sl], tag="ps_eval",
                )
                n_m = sp["mask_t"][sl].sum((1, 2, 3)).clamp(min=1.0)
                mets["e_pde"][s_idx, sl] = (((Ft - sp["T_t_t"][sl]) * sp["mask_t"][sl]).pow(2).sum((1, 2, 3)) / n_m).cpu().numpy()
            print(f"[{model_id} {sname} seed{seed}] done in {time.time()-t0:.1f}s", flush=True)
            del net
            torch.cuda.empty_cache()
        for k, v in mets.items():
            save[f"{sname}/{k}"] = v
        save[f"{sname}/is_sharp"] = sp["is_sharp"]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"per_sample_{model_id}.npz", **save)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["B0", "D0", "D1", "D2"])
    ap.add_argument("--test-id", default="data/test_id.h5")
    ap.add_argument("--test-ood", default="data/test_ood.h5")
    ap.add_argument("--b1-val", default="outputs/b1_val/b1_val_sweep.npz")
    ap.add_argument("--out-dir", default="outputs/final_eval")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.model == "B0":
        splits = {"test_id": load_split(args.test_id), "test_ood": load_split(args.test_ood)}
        collect_b0(splits, args.b1_val, args.workers, out_dir)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        splits = {
            "test_id": load_split(args.test_id, device=device),
            "test_ood": load_split(args.test_ood, device=device),
        }
        collect_neural(args.model, splits, device, out_dir)


if __name__ == "__main__":
    main()
