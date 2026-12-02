"""Tuned B1 (Tikhonov) baseline on val.h5 for Phase 2 gate G2.3 (CPU, multiprocess).

For every selected val sample and both regularizers {h1_gradient, l2_zeroth}, sweeps the
25-point log alpha grid of configs/b1_tikhonov.yaml (warm-started CG, fp64, grad tol 1e-7),
optionally projects onto T >= 0, and records per-alpha masked RMSE / SSIM / HF-LSD plus the
Hansen L-curve corner. Selection protocols are applied afterwards (eval_pilot.py):
  - 'lcurve'        : per-sample L-curve corner,
  - 'oracle_t'      : val-oracle alpha*(t, reg) per horizon bucket (min mean RMSE),
  - 'oracle_sample' : per-sample best alpha (upper bound, unfair in B1's favour).

    python -m src.evaluation.eval_b1_val --n 200 --workers 12
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def _work(args):
    idx, T_t, kxx, kxy, kyy, mask, T0, t, alphas, regs, max_iter = args
    import torch

    torch.set_num_threads(1)
    from src.baselines.tikhonov import _prepare_sparse_system, _solve_from_sparse, select_alpha_l_curve
    from src.evaluation.metrics import reconstruction_metrics

    to4 = lambda a: torch.from_numpy(a).double().view(1, 1, *a.shape)  # noqa: E731
    kxx4, kxy4, kyy4, m4, T04, Tt4 = map(to4, (kxx, kxy, kyy, mask, T0, T_t))
    out = {}
    for r_i, reg in enumerate(regs):
        A, R, solid, n_steps = _prepare_sparse_system(kxx4, kxy4, kyy4, m4, t=float(t), reg_type=reg,
                                                      cfl_safety=0.5, qk=None)
        y = T_t.astype(np.float64).ravel()[solid]
        res_n = np.zeros(len(alphas))
        reg_n = np.zeros(len(alphas))
        preds = np.zeros((len(alphas), 2, mask.size))
        conv = np.zeros(len(alphas), dtype=bool)
        x_prev = None
        for a_i in np.argsort(alphas)[::-1]:
            x, rn, gn_, _, _, c = _solve_from_sparse(y, A, R, n_steps, alpha=float(alphas[a_i]),
                                                     method="cg", grad_tol=1e-7, max_iter=max_iter,
                                                     x_init=x_prev)
            x_prev = x
            res_n[a_i], reg_n[a_i], conv[a_i] = rn, gn_, c
            full = np.zeros(mask.size)
            full[solid] = x
            preds[a_i, 0] = full
            preds[a_i, 1] = np.maximum(full, 0.0)
        lc_idx, _ = select_alpha_l_curve(alphas, res_n, reg_n)
        P = torch.from_numpy(preds.reshape(-1, 1, *mask.shape)).float()
        n_p = P.shape[0]
        met = reconstruction_metrics(P, T04.float().expand(n_p, -1, -1, -1),
                                     m4.float().expand(n_p, -1, -1, -1))
        for k, v in met.items():
            out[(reg, k)] = v.numpy().reshape(len(alphas), 2)
        out[(reg, "lcurve_idx")] = lc_idx
        out[(reg, "converged")] = conv
    return idx, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="data/val.h5")
    ap.add_argument("--n", type=int, default=200, help="stratified subset size (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--out", default="outputs/b1_val/b1_val_sweep.npz")
    args = ap.parse_args()

    import h5py

    with h5py.File(args.val, "r") as f:
        d = {k: f[k][:] for k in ("T_t", "k_xx", "k_xy", "k_yy", "mask", "T0", "t")}
        cats = np.array([c.decode() for c in f["source_category"][:]])
    total = len(d["t"])
    if args.n and args.n < total:
        rng = np.random.default_rng(0)
        sharp = np.where(cats == "sharp_defect")[0]
        smooth = np.where(cats != "sharp_defect")[0]
        idxs = np.sort(np.concatenate([rng.choice(sharp, args.n // 2, replace=False),
                                       rng.choice(smooth, args.n - args.n // 2, replace=False)]))
    else:
        idxs = np.arange(total)

    alphas = np.logspace(-7.0, -1.0, 25)
    regs = ["h1_gradient", "l2_zeroth"]
    jobs = [(int(i), d["T_t"][i], d["k_xx"][i], d["k_xy"][i], d["k_yy"][i], d["mask"][i],
             d["T0"][i], float(d["t"][i]), alphas, regs, args.max_iter) for i in idxs]

    from multiprocessing import Pool

    t0 = time.time()
    results = {}
    with Pool(args.workers) as pool:
        for n_done, (i, out) in enumerate(pool.imap_unordered(_work, jobs), 1):
            results[i] = out
            if n_done % 10 == 0 or n_done == len(jobs):
                el = time.time() - t0
                print(f"[B1] {n_done}/{len(jobs)} samples, {el:.0f}s elapsed, "
                      f"ETA {el / n_done * (len(jobs) - n_done):.0f}s", flush=True)

    save = {"indices": idxs, "alphas": alphas, "t": d["t"][idxs], "is_sharp": cats[idxs] == "sharp_defect",
            "regs": np.array(regs)}
    for reg in regs:
        for k in ("rmse", "ssim", "hf_lsd", "psnr"):
            save[f"{reg}/{k}"] = np.stack([results[i][(reg, k)] for i in idxs])  # (n, A, 2)
        save[f"{reg}/lcurve_idx"] = np.array([results[i][(reg, "lcurve_idx")] for i in idxs])
        save[f"{reg}/converged"] = np.stack([results[i][(reg, "converged")] for i in idxs])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **save)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
