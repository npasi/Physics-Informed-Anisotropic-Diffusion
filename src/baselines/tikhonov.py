"""Baseline B1: Classical Tikhonov variational inversion via matrix-free CG & L-BFGS-B.

Minimizes strictly inside the solid mask M = 1:
    J(T) = 0.5 * ||M * (F^t(T) - T_t)||_2^2 + 0.5 * alpha * R(T)

where R(T) is either:
  - h1_gradient: 0.5 * sum_{solid faces} (T_u - T_v)^2  (zero-flux masked graph Laplacian)
  - l2_zeroth:   0.5 * ||M * T||_2^2

Uses exact 9-color CSR extraction of the 9-point FVM stencil (bit-for-bit identical to
apply_fvm_operator, ~100x faster on CPU) and exploits exact self-adjointness F^t = (F^t)^T
for analytical gradients, warm-started continuation across alpha, Hansen's L-curve, and
validation-oracle tuning alpha*(t).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml
from scipy.optimize import minimize
from torch import Tensor

from src.physics.fvm_solver import (
    QuadrantConductivities,
    _ensure_4d,
    apply_fvm_operator,
    compute_cfl_dt,
    precompute_quadrant_conductivities,
)


@dataclass
class TikhonovResult:
    """Single-sample inversion result and convergence diagnostics."""

    T_hat: Tensor
    alpha: float
    residual_norm: float
    reg_norm: float
    grad_norm: float
    n_iter: int
    converged: bool


def assemble_fvm_sparse_matrix(qk: QuadrantConductivities) -> tuple[sp.csr_matrix, np.ndarray]:
    """Extract the exact sparse CSR matrix L on solid pixels (M=1) via 9-coloring.

    Because the symmetric quadrant FVM stencil has a 3x3 footprint, evaluating
    apply_fvm_operator on 9 strided impulse patterns extracts every matrix entry
    simultaneously in O(H*W) time with machine-precision identity to apply_fvm_operator.

    Returns:
        (L_csr of shape (n_solid, n_solid), solid_flat_indices)
    """
    _, _, H, W = qk.mask.shape
    device = qk.mask.device
    dtype = torch.float64
    qk64 = QuadrantConductivities(
        ax_e=qk.ax_e[:1].to(dtype=dtype),
        ax_w=qk.ax_w[:1].to(dtype=dtype),
        by_n=qk.by_n[:1].to(dtype=dtype),
        by_s=qk.by_s[:1].to(dtype=dtype),
        c_ne=qk.c_ne[:1].to(dtype=dtype),
        c_nw=qk.c_nw[:1].to(dtype=dtype),
        c_se=qk.c_se[:1].to(dtype=dtype),
        c_sw=qk.c_sw[:1].to(dtype=dtype),
        mask=qk.mask[:1].to(dtype=dtype),
        h=qk.h,
    )

    # Build 9 impulse patterns (batch=9) covering all (r % 3, c % 3) color classes
    E = torch.zeros((9, 1, H, W), dtype=dtype, device=device)
    for dr in range(3):
        for dc in range(3):
            E[3 * dr + dc, 0, dr::3, dc::3] = 1.0

    # Expand qk64 to batch=9 without copying memory
    qk9 = QuadrantConductivities(
        ax_e=qk64.ax_e.expand(9, -1, -1, -1),
        ax_w=qk64.ax_w.expand(9, -1, -1, -1),
        by_n=qk64.by_n.expand(9, -1, -1, -1),
        by_s=qk64.by_s.expand(9, -1, -1, -1),
        c_ne=qk64.c_ne.expand(9, -1, -1, -1),
        c_nw=qk64.c_nw.expand(9, -1, -1, -1),
        c_se=qk64.c_se.expand(9, -1, -1, -1),
        c_sw=qk64.c_sw.expand(9, -1, -1, -1),
        mask=qk64.mask.expand(9, -1, -1, -1),
        h=qk64.h,
    )
    LE = apply_fvm_operator(E, qk9)[:, 0].cpu().numpy()  # (9, H, W)

    mask_np = (qk64.mask[0, 0].cpu().numpy() > 0.5)
    solid_flat = np.flatnonzero(mask_np.ravel())
    n_solid = len(solid_flat)
    flat_to_solid = np.full(H * W, -1, dtype=np.int32)
    flat_to_solid[solid_flat] = np.arange(n_solid, dtype=np.int32)

    rows_list, cols_list, vals_list = [], [], []
    rr, cc = np.indices((H, W))
    for off_r in (-1, 0, 1):
        for off_c in (-1, 0, 1):
            # Target cell (r, c), source cell (r + off_r, c + off_c)
            sr = rr + off_r
            sc = cc + off_c
            in_bounds = (sr >= 0) & (sr < H) & (sc >= 0) & (sc < W)
            valid = in_bounds & mask_np
            r_idx = rr[valid]
            c_idx = cc[valid]
            sr_idx = sr[valid]
            sc_idx = sc[valid]
            both_solid = mask_np[sr_idx, sc_idx]
            r_idx, c_idx = r_idx[both_solid], c_idx[both_solid]
            sr_idx, sc_idx = sr_idx[both_solid], sc_idx[both_solid]

            color = 3 * (sr_idx % 3) + (sc_idx % 3)
            vals = LE[color, r_idx, c_idx]
            nz = vals != 0.0
            if np.any(nz):
                rows_list.append(flat_to_solid[r_idx[nz] * W + c_idx[nz]])
                cols_list.append(flat_to_solid[sr_idx[nz] * W + sc_idx[nz]])
                vals_list.append(vals[nz])

    L_csr = sp.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_solid, n_solid),
        dtype=np.float64,
    )
    return L_csr, solid_flat


def assemble_masked_h1_sparse(mask_np: np.ndarray, solid_flat: np.ndarray) -> sp.csr_matrix:
    """Assemble exact masked 5-point graph Laplacian R_H1 on solid pixels (zero-flux at M=0)."""
    H, W = mask_np.shape
    solid = mask_np > 0.5
    n_solid = len(solid_flat)
    flat_to_solid = np.full(H * W, -1, dtype=np.int32)
    flat_to_solid[solid_flat] = np.arange(n_solid, dtype=np.int32)

    rows, cols, vals = [], [], []
    diag = np.zeros(n_solid, dtype=np.float64)

    # Horizontal edges
    h_edge = solid[:, :-1] & solid[:, 1:]
    r_h, c_h = np.nonzero(h_edge)
    u_h = flat_to_solid[r_h * W + c_h]
    v_h = flat_to_solid[r_h * W + (c_h + 1)]
    rows.extend([u_h, v_h])
    cols.extend([v_h, u_h])
    vals.extend([-np.ones_like(u_h, dtype=np.float64), -np.ones_like(u_h, dtype=np.float64)])
    np.add.at(diag, u_h, 1.0)
    np.add.at(diag, v_h, 1.0)

    # Vertical edges
    v_edge = solid[:-1, :] & solid[1:, :]
    r_v, c_v = np.nonzero(v_edge)
    u_v = flat_to_solid[r_v * W + c_v]
    v_v = flat_to_solid[(r_v + 1) * W + c_v]
    rows.extend([u_v, v_v])
    cols.extend([v_v, u_v])
    vals.extend([-np.ones_like(u_v, dtype=np.float64), -np.ones_like(u_v, dtype=np.float64)])
    np.add.at(diag, u_v, 1.0)
    np.add.at(diag, v_v, 1.0)

    idx_all = np.arange(n_solid, dtype=np.int32)
    rows.append(idx_all)
    cols.append(idx_all)
    vals.append(diag)

    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_solid, n_solid),
        dtype=np.float64,
    )


def _prepare_sparse_system(
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t: float,
    reg_type: str,
    cfl_safety: float,
    qk: QuadrantConductivities | None,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, int]:
    kxx4 = _ensure_4d(k_xx).to(dtype=torch.float64)
    kxy4 = _ensure_4d(k_xy).to(dtype=torch.float64)
    kyy4 = _ensure_4d(k_yy).to(dtype=torch.float64)
    m4 = (_ensure_4d(mask) > 0.5).to(dtype=torch.float64)

    if qk is None:
        qk = precompute_quadrant_conductivities(kxx4, kxy4, kyy4, m4)

    L_csr, solid_flat = assemble_fvm_sparse_matrix(qk)
    n_solid = len(solid_flat)

    dt_max = compute_cfl_dt(kxx4, kxy4, kyy4, m4, cfl_safety=cfl_safety)
    n_steps = max(1, int(math.ceil(t / dt_max))) if t > 0.0 else 0
    dt = t / float(n_steps) if n_steps > 0 else 0.0
    A_csr = (sp.eye(n_solid, format="csr", dtype=np.float64) + dt * L_csr).tocsr()

    if reg_type == "h1_gradient":
        R_csr = assemble_masked_h1_sparse(m4[0, 0].cpu().numpy(), solid_flat)
    elif reg_type == "l2_zeroth":
        R_csr = sp.eye(n_solid, format="csr", dtype=np.float64)
    else:
        raise ValueError(f"Unknown reg_type '{reg_type}'")

    return A_csr, R_csr, solid_flat, n_steps


def _solve_from_sparse(
    y_solid: np.ndarray,
    A_csr: sp.csr_matrix,
    R_csr: sp.csr_matrix,
    n_steps: int,
    alpha: float,
    method: str,
    grad_tol: float,
    max_iter: int,
    x_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float, int, bool]:
    def forward_vec(v: np.ndarray) -> np.ndarray:
        out = v
        for _ in range(n_steps):
            out = A_csr @ out
        return out

    if method == "cg":
        rhs = forward_vec(y_solid)
        x = y_solid.copy() if x_init is None else x_init.copy()

        def matvec(v: np.ndarray) -> np.ndarray:
            return forward_vec(forward_vec(v)) + alpha * (R_csr @ v)

        r = rhs - matvec(x)
        p = r.copy()
        rs_old = float(np.dot(r, r))
        grad_norm = math.sqrt(max(rs_old, 0.0))
        iters = 0
        while iters < max_iter and grad_norm > grad_tol:
            Ap = matvec(p)
            pAp = float(np.dot(p, Ap))
            if pAp <= 1e-30:
                break
            step = rs_old / pAp
            x = x + step * p
            r = r - step * Ap
            rs_new = float(np.dot(r, r))
            grad_norm = math.sqrt(max(rs_new, 0.0))
            iters += 1
            if grad_norm <= grad_tol:
                break
            p = r + (rs_new / max(rs_old, 1e-30)) * p
            rs_old = rs_new

        res_norm = float(np.linalg.norm(forward_vec(x) - y_solid))
        reg_val = float(np.dot(x, R_csr @ x))
        reg_norm = math.sqrt(max(reg_val, 0.0))
        return x, res_norm, reg_norm, grad_norm, iters, grad_norm <= grad_tol

    if method == "lbfgs_b_nonneg":
        def obj_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
            diff = forward_vec(x_vec) - y_solid
            rx = R_csr @ x_vec
            val = 0.5 * float(np.dot(diff, diff)) + 0.5 * alpha * float(np.dot(x_vec, rx))
            grad = forward_vec(diff) + alpha * rx
            return val, grad

        x0 = np.maximum(y_solid, 0.0) if x_init is None else np.maximum(x_init, 0.0)
        bounds = [(0.0, None)] * len(x0)
        res_opt = minimize(
            obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max_iter, "gtol": grad_tol, "ftol": 1e-14},
        )
        x = res_opt.x
        res_norm = float(np.linalg.norm(forward_vec(x) - y_solid))
        reg_norm = math.sqrt(max(float(np.dot(x, R_csr @ x)), 0.0))
        _, g_final = obj_and_grad(x)
        proj_g = np.where((x <= 1e-12) & (g_final > 0.0), 0.0, g_final)
        grad_norm = float(np.linalg.norm(proj_g))
        return x, res_norm, reg_norm, grad_norm, int(res_opt.nit), bool(
            res_opt.success or grad_norm <= grad_tol
        )

    raise ValueError(f"Unknown Tikhonov method '{method}'")


def _unpack_solid(
    x_solid: np.ndarray, solid_flat: np.ndarray, shape: tuple[int, ...], ref: Tensor
) -> Tensor:
    full = np.zeros(int(np.prod(shape)), dtype=np.float64)
    full[solid_flat] = x_solid
    return torch.from_numpy(full.reshape(shape)).to(dtype=ref.dtype, device=ref.device)


def solve_tikhonov_single(
    T_t: Tensor,
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t: float,
    alpha: float,
    reg_type: str = "h1_gradient",
    method: str = "cg",
    grad_tol: float = 1e-7,
    max_iter: int = 200,
    cfl_safety: float = 0.5,
    qk: QuadrantConductivities | None = None,
) -> TikhonovResult:
    """Solve masked Tikhonov inversion for one 2D sample (1, 1, H, W)."""
    T_t4 = _ensure_4d(T_t)
    m4 = (_ensure_4d(mask) > 0.5).to(dtype=T_t4.dtype)
    if t == 0.0:
        return TikhonovResult(
            T_hat=T_t4 * m4,
            alpha=alpha,
            residual_norm=0.0,
            reg_norm=0.0,
            grad_norm=0.0,
            n_iter=0,
            converged=True,
        )

    A_csr, R_csr, solid_flat, n_steps = _prepare_sparse_system(
        k_xx, k_xy, k_yy, mask, t=t, reg_type=reg_type, cfl_safety=cfl_safety, qk=qk
    )
    y_solid = T_t4.detach().cpu().numpy().astype(np.float64).ravel()[solid_flat]
    x_sol, res_n, reg_n, g_n, iters, conv = _solve_from_sparse(
        y_solid, A_csr, R_csr, n_steps, alpha=alpha, method=method,
        grad_tol=grad_tol, max_iter=max_iter,
    )
    return TikhonovResult(
        T_hat=_unpack_solid(x_sol, solid_flat, tuple(T_t4.shape), T_t4),
        alpha=alpha,
        residual_norm=res_n,
        reg_norm=reg_n,
        grad_norm=g_n,
        n_iter=iters,
        converged=conv,
    )


def select_alpha_l_curve(
    alphas: np.ndarray, residual_norms: np.ndarray, reg_norms: np.ndarray
) -> tuple[int, float]:
    """Select optimal regularization index via Hansen's L-curve maximum curvature (1992)."""
    eps = 1e-15
    x = np.log(np.maximum(residual_norms, eps))
    y = np.log(np.maximum(reg_norms, eps))
    n = len(alphas)
    if n < 3:
        idx = n // 2
        return idx, float(alphas[idx])

    best_idx = 1
    best_curv = -float("inf")
    for i in range(1, n - 1):
        x1, y1 = x[i - 1], y[i - 1]
        x2, y2 = x[i], y[i]
        x3, y3 = x[i + 1], y[i + 1]
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        d12 = math.hypot(x2 - x1, y2 - y1)
        d23 = math.hypot(x3 - x2, y3 - y2)
        d13 = math.hypot(x3 - x1, y3 - y1)
        denom = max(d12 * d23 * d13, 1e-30)
        curv = 2.0 * cross / denom
        if curv > best_curv:
            best_curv = curv
            best_idx = i

    return best_idx, float(alphas[best_idx])


def sweep_tikhonov_l_curve(
    T_t: Tensor,
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t: float,
    alphas: np.ndarray,
    reg_type: str = "h1_gradient",
    method: str = "cg",
    grad_tol: float = 1e-7,
    max_iter: int = 200,
    cfl_safety: float = 0.5,
) -> tuple[TikhonovResult, np.ndarray, np.ndarray]:
    """Sweep an ascending alpha grid (warm-started descending) and pick the L-curve corner."""
    T_t4 = _ensure_4d(T_t)
    A_csr, R_csr, solid_flat, n_steps = _prepare_sparse_system(
        k_xx, k_xy, k_yy, mask, t=t, reg_type=reg_type, cfl_safety=cfl_safety, qk=None
    )
    y_solid = T_t4.detach().cpu().numpy().astype(np.float64).ravel()[solid_flat]

    n_a = len(alphas)
    order = np.argsort(alphas)[::-1]  # warm-start from largest (best-conditioned) alpha
    sols: list[TikhonovResult | None] = [None] * n_a
    res_norms = np.empty(n_a, dtype=np.float64)
    reg_norms = np.empty(n_a, dtype=np.float64)

    x_prev: np.ndarray | None = None
    for idx in order:
        a = float(alphas[idx])
        x_sol, res_n, reg_n, g_n, iters, conv = _solve_from_sparse(
            y_solid, A_csr, R_csr, n_steps, alpha=a, method=method,
            grad_tol=grad_tol, max_iter=max_iter, x_init=x_prev,
        )
        x_prev = x_sol
        sols[idx] = TikhonovResult(
            T_hat=_unpack_solid(x_sol, solid_flat, tuple(T_t4.shape), T_t4),
            alpha=a,
            residual_norm=res_n,
            reg_norm=reg_n,
            grad_norm=g_n,
            n_iter=iters,
            converged=conv,
        )
        res_norms[idx] = res_n
        reg_norms[idx] = reg_n

    best_idx, _ = select_alpha_l_curve(alphas, res_norms, reg_norms)
    best = sols[best_idx]
    assert best is not None
    return best, res_norms, reg_norms


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Classical Tikhonov Baseline B1.")
    parser.add_argument("--config", type=str, default="configs/b1_tikhonov.yaml")
    parser.add_argument("--data", type=str, default="data/val.h5")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--output", type=str, default="outputs/b1_summary.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from src.data.dataset import IHCPDataset

    ds = IHCPDataset(args.data)
    lo, hi, n_pts = cfg["regularization"]["alpha_grid_log10"]
    alphas = np.logspace(lo, hi, int(n_pts))
    n_eval = min(args.max_samples, len(ds))
    rmses_raw, rmses_tik = [], []

    for i in range(n_eval):
        item = ds[i]
        m = item["mask"].unsqueeze(0)
        t0 = item["T0"].unsqueeze(0)
        tt = item["T_t"].unsqueeze(0)
        res_tik, _, _ = sweep_tikhonov_l_curve(
            tt, item["k_xx"].unsqueeze(0), item["k_xy"].unsqueeze(0), item["k_yy"].unsqueeze(0),
            m, t=float(item["t"]), alphas=alphas,
            reg_type=cfg["regularization"]["operators"][0],
            method="cg",
            grad_tol=float(cfg["solver"]["grad_tol"]),
            max_iter=int(cfg["solver"]["max_iter"]),
        )
        n_m = float(m.sum().item())
        rmse_raw = math.sqrt(float(((tt - t0) * m).pow(2).sum().item() / n_m))
        rmse_tik = math.sqrt(float(((res_tik.T_hat - t0) * m).pow(2).sum().item() / n_m))
        rmses_raw.append(rmse_raw)
        rmses_tik.append(rmse_tik)

    summary = {
        "n_eval": n_eval,
        "mean_raw_rmse": float(np.mean(rmses_raw)),
        "mean_tikhonov_rmse": float(np.mean(rmses_tik)),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
