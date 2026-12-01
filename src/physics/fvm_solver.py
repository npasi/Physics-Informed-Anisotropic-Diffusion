"""Conservative symmetric 9-point FVM solver for 2D anisotropic heat conduction.

Discretizes dT/dt = div(K_eff grad T) on Omega = [0, 1]^2 with homogeneous Neumann
(adiabatic) boundary conditions on exterior borders and arbitrary interior void masks
(M = 0) via a symmetric sub-cell quadrant (corner-triangle) finite-volume stencil.

Key guaranteed properties:
- Second-order spatial accuracy O(h^2) on smooth fields.
- Exact discrete self-adjointness (L = L^T <= 0) and First-Law energy conservation.
- Bit-exact zero flux across solid-void boundaries and diagonal checkerboard corners.
- O(1)-memory exact self-adjoint backpropagation through F^t in float32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class QuadrantConductivities:
    """Precomputed symmetric PSD quadrant conductivity tensors for fixed (K_eff, M).

    Each tensor has shape (B, 1, H, W):
      ax_e, ax_w: harmonic-mean k_xx on East / West faces of each cell
      by_n, by_s: harmonic-mean k_yy on North / South faces of each cell
      c_ne, c_nw, c_se, c_sw: off-diagonal quadrant couplings rho * sqrt(a * b)
    """

    ax_e: Tensor
    ax_w: Tensor
    by_n: Tensor
    by_s: Tensor
    c_ne: Tensor
    c_nw: Tensor
    c_se: Tensor
    c_sw: Tensor
    mask: Tensor
    h: float


def _ensure_4d(t: Tensor) -> Tensor:
    """Normalize input tensor to canonical shape (B, 1, H, W)."""
    if t.ndim == 2:
        return t.unsqueeze(0).unsqueeze(0)
    if t.ndim == 3:
        return t.unsqueeze(1)
    if t.ndim == 4:
        return t
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(t.shape)}")


def build_conductivity_tensor(
    k_par: Tensor,
    k_perp: Tensor,
    theta: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct SPD conductivity components (k_xx, k_xy, k_yy) from (k_par, k_perp, theta).

    Convention: x along columns (dim=-1, East), y along rows (dim=-2, North),
    theta measured counter-clockwise from +x toward +y.
    """
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos2 = cos_t * cos_t
    sin2 = sin_t * sin_t

    k_xx = k_par * cos2 + k_perp * sin2
    k_yy = k_par * sin2 + k_perp * cos2
    k_xy = (k_par - k_perp) * sin_t * cos_t

    if mask is not None:
        m = mask.to(dtype=k_xx.dtype)
        k_xx = k_xx * m
        k_xy = k_xy * m
        k_yy = k_yy * m
    return k_xx, k_xy, k_yy


def max_eigenvalue_k(k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor) -> Tensor:
    """Compute per-sample maximum principal conductivity max_{M=1} lambda_max(K).

    Returns tensor of shape (B,) on the same device/dtype.
    """
    k_xx = _ensure_4d(k_xx)
    k_xy = _ensure_4d(k_xy)
    k_yy = _ensure_4d(k_yy)
    mask = _ensure_4d(mask).to(dtype=k_xx.dtype)

    tr = k_xx + k_yy
    diff = k_xx - k_yy
    disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * k_xy * k_xy, min=0.0))
    lam_max = 0.5 * (tr + disc) * mask
    return lam_max.amax(dim=(1, 2, 3))


def compute_cfl_dt(
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    cfl_safety: float = 0.5,
    domain_length: float = 1.0,
) -> float:
    """Compute global CFL-safe explicit Euler step dt = cfl_safety * h^2 / (4 * k_max).

    With cfl_safety <= 0.5, every eigenvalue of I + dt * L lies in [0, 1],
    guaranteeing oscillation-free L2 decay and ||dF^t/dT_0||_2 <= 1.
    """
    if not (0.0 < cfl_safety < 1.0):
        raise ValueError(f"cfl_safety must lie in (0, 1), got {cfl_safety}")
    k_xx_4d = _ensure_4d(k_xx)
    h = domain_length / k_xx_4d.shape[-1]
    k_max = float(max_eigenvalue_k(k_xx, k_xy, k_yy, mask).amax().item())
    if k_max <= 0.0:
        raise ValueError("Maximum conductivity inside solid mask must be strictly positive.")
    return cfl_safety * (h * h) / (4.0 * k_max)


def precompute_quadrant_conductivities(
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    domain_length: float = 1.0,
) -> QuadrantConductivities:
    """Precompute masked harmonic face conductivities and PSD quadrant couplings.

    All boundary and solid-void faces are bit-exact 0.0.
    """
    k_xx = _ensure_4d(k_xx)
    k_xy = _ensure_4d(k_xy)
    k_yy = _ensure_4d(k_yy)
    m = (_ensure_4d(mask) > 0.5).to(dtype=k_xx.dtype)

    B, C, H, W = k_xx.shape
    if H != W:
        raise ValueError(f"Expected square grid H == W, got ({H}, {W})")
    h = domain_length / float(W)

    # Interior horizontal (East-West) faces: shape (B, C, H, W - 1)
    mx_pair = m[..., :, :-1] * m[..., :, 1:]
    kxx_l = k_xx[..., :, :-1]
    kxx_r = k_xx[..., :, 1:]
    denom_x = kxx_l + kxx_r
    kxx_int = torch.where(
        (mx_pair > 0.0) & (denom_x > 0.0),
        2.0 * kxx_l * kxx_r / torch.where(denom_x > 0.0, denom_x, torch.ones_like(denom_x)),
        torch.zeros_like(kxx_l),
    )

    # Pad exterior West (col 0) and East (col W) boundaries with exact zeros -> (B, C, H, W + 1)
    zero_x = torch.zeros((B, C, H, 1), dtype=k_xx.dtype, device=k_xx.device)
    kxx_faces = torch.cat([zero_x, kxx_int, zero_x], dim=-1)
    ax_w = kxx_faces[..., :, :-1]
    ax_e = kxx_faces[..., :, 1:]

    # Interior vertical (North-South) faces: shape (B, C, H - 1, W)
    my_pair = m[..., :-1, :] * m[..., 1:, :]
    kyy_s = k_yy[..., :-1, :]
    kyy_n = k_yy[..., 1:, :]
    denom_y = kyy_s + kyy_n
    kyy_int = torch.where(
        (my_pair > 0.0) & (denom_y > 0.0),
        2.0 * kyy_s * kyy_n / torch.where(denom_y > 0.0, denom_y, torch.ones_like(denom_y)),
        torch.zeros_like(kyy_s),
    )

    # Pad exterior South (row 0) and North (row H) boundaries with exact zeros -> (B, C, H + 1, W)
    zero_y = torch.zeros((B, C, 1, W), dtype=k_xx.dtype, device=k_xx.device)
    kyy_faces = torch.cat([zero_y, kyy_int, zero_y], dim=-2)
    by_s = kyy_faces[..., :-1, :]
    by_n = kyy_faces[..., 1:, :]

    # Dimensionless cell correlation rho = k_xy / sqrt(k_xx * k_yy) in (-1, 1)
    prod_cell = k_xx * k_yy
    valid_cell = (m > 0.0) & (prod_cell > 0.0)
    safe_sqrt_cell = torch.sqrt(torch.where(valid_cell, prod_cell, torch.ones_like(prod_cell)))
    rho = torch.where(valid_cell, k_xy / safe_sqrt_cell, torch.zeros_like(k_xy))
    # Clamp strictly inside (-1, 1) to protect against floating-point rounding near singular limits
    rho = torch.clamp(rho, min=-1.0 + 1e-7, max=1.0 - 1e-7)

    c_ne = rho * torch.sqrt(ax_e * by_n)
    c_nw = rho * torch.sqrt(ax_w * by_n)
    c_se = rho * torch.sqrt(ax_e * by_s)
    c_sw = rho * torch.sqrt(ax_w * by_s)

    return QuadrantConductivities(
        ax_e=ax_e,
        ax_w=ax_w,
        by_n=by_n,
        by_s=by_s,
        c_ne=c_ne,
        c_nw=c_nw,
        c_se=c_se,
        c_sw=c_sw,
        mask=m,
        h=h,
    )


def apply_fvm_operator(T: Tensor, qk: QuadrantConductivities) -> Tensor:
    """Apply the conservative symmetric 9-point FVM operator L(T) = div(K_eff grad T).

    Preserves exact self-adjointness (L = L^T <= 0), First-Law conservation
    (sum(M * L(T)) == 0), and bit-exact zero flux across solid-void borders/corners.
    """
    T4 = _ensure_4d(T)
    B, C, H, W = T4.shape
    inv_h = 1.0 / qk.h

    # Face finite differences (zero on exterior domain boundaries)
    zero_x = torch.zeros((B, C, H, 1), dtype=T4.dtype, device=T4.device)
    dx_int = (T4[..., :, 1:] - T4[..., :, :-1]) * inv_h
    dx_faces = torch.cat([zero_x, dx_int, zero_x], dim=-1)
    gx_w = dx_faces[..., :, :-1]
    gx_e = dx_faces[..., :, 1:]

    zero_y = torch.zeros((B, C, 1, W), dtype=T4.dtype, device=T4.device)
    dy_int = (T4[..., 1:, :] - T4[..., :-1, :]) * inv_h
    dy_faces = torch.cat([zero_y, dy_int, zero_y], dim=-2)
    gy_s = dy_faces[..., :-1, :]
    gy_n = dy_faces[..., 1:, :]

    # Quadrant fluxes q = -K^q g^q
    qx_ne = -(qk.ax_e * gx_e + qk.c_ne * gy_n)
    qy_ne = -(qk.c_ne * gx_e + qk.by_n * gy_n)

    qx_nw = -(qk.ax_w * gx_w + qk.c_nw * gy_n)
    qy_nw = -(qk.c_nw * gx_w + qk.by_n * gy_n)

    qx_se = -(qk.ax_e * gx_e + qk.c_se * gy_s)
    qy_se = -(qk.c_se * gx_e + qk.by_s * gy_s)

    qx_sw = -(qk.ax_w * gx_w + qk.c_sw * gy_s)
    qy_sw = -(qk.c_sw * gx_w + qk.by_s * gy_s)

    # Assemble net conservative fluxes across interior faces (exterior faces = 0.0)
    fx_int = 0.25 * (
        qx_ne[..., :, :-1] + qx_se[..., :, :-1] + qx_nw[..., :, 1:] + qx_sw[..., :, 1:]
    )
    fx_faces = torch.cat([zero_x, fx_int, zero_x], dim=-1)

    fy_int = 0.25 * (
        qy_ne[..., :-1, :] + qy_nw[..., :-1, :] + qy_se[..., 1:, :] + qy_sw[..., 1:, :]
    )
    fy_faces = torch.cat([zero_y, fy_int, zero_y], dim=-2)

    # Conservative flux divergence: -(dFx/dx + dFy/dy)
    div = -(fx_faces[..., :, 1:] - fx_faces[..., :, :-1]) * inv_h - (
        fy_faces[..., 1:, :] - fy_faces[..., :-1, :]
    ) * inv_h
    return div * qk.mask


def _rollout_no_grad(T: Tensor, qk: QuadrantConductivities, dt: float, n_steps: int) -> Tensor:
    """Execute n_steps explicit Euler steps T <- T + dt * L(T) without autograd graph."""
    out = T * qk.mask
    for _ in range(n_steps):
        out = out + dt * apply_fvm_operator(out, qk)
    return out


class _ExactAdjointFVMFunction(torch.autograd.Function):
    """O(1)-VRAM differentiable deterministic FVM forward rollout exploiting L = L^T.

    Because A = I + dt * L is linear and self-adjoint, the exact Jacobian-vector product
    (A^n)^T g equals A^n (M * g), eliminating activation storage over hundreds of steps.
    """

    @staticmethod
    def forward(
        ctx,
        T0: Tensor,
        qk: QuadrantConductivities,
        dt: float,
        n_steps: int,
    ) -> Tensor:
        ctx.qk = qk
        ctx.dt = dt
        ctx.n_steps = n_steps
        ctx.orig_dtype = T0.dtype
        # Always run physics in float32 (or float64 if explicitly requested)
        phys_dtype = torch.float64 if T0.dtype == torch.float64 else torch.float32
        T_phys = T0.to(dtype=phys_dtype)
        qk_phys = _cast_qk(qk, phys_dtype)
        ctx.qk_phys = qk_phys
        out = _rollout_no_grad(T_phys, qk_phys, dt, n_steps)
        return out.to(dtype=ctx.orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        phys_dtype = torch.float64 if ctx.orig_dtype == torch.float64 else torch.float32
        g_phys = grad_output.to(dtype=phys_dtype)
        grad_T0 = _rollout_no_grad(g_phys, ctx.qk_phys, ctx.dt, ctx.n_steps)
        return grad_T0.to(dtype=ctx.orig_dtype), None, None, None


def _cast_qk(qk: QuadrantConductivities, dtype: torch.dtype) -> QuadrantConductivities:
    if qk.ax_e.dtype == dtype:
        return qk
    return QuadrantConductivities(
        ax_e=qk.ax_e.to(dtype=dtype),
        ax_w=qk.ax_w.to(dtype=dtype),
        by_n=qk.by_n.to(dtype=dtype),
        by_s=qk.by_s.to(dtype=dtype),
        c_ne=qk.c_ne.to(dtype=dtype),
        c_nw=qk.c_nw.to(dtype=dtype),
        c_se=qk.c_se.to(dtype=dtype),
        c_sw=qk.c_sw.to(dtype=dtype),
        mask=qk.mask.to(dtype=dtype),
        h=qk.h,
    )


def _rollout_checkpointed(
    T0: Tensor,
    qk: QuadrantConductivities,
    dt: float,
    n_steps: int,
    chunk_size: int = 25,
) -> Tensor:
    """Reference autograd rollout using chunked gradient checkpointing (cross-check path)."""
    orig_dtype = T0.dtype
    phys_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    qk_phys = _cast_qk(qk, phys_dtype)
    out = T0.to(dtype=phys_dtype) * qk_phys.mask

    def _run_chunk(state: Tensor, steps: int) -> Tensor:
        cur = state
        for _ in range(steps):
            cur = cur + dt * apply_fvm_operator(cur, qk_phys)
        return cur

    remaining = n_steps
    while remaining > 0:
        cur_steps = min(chunk_size, remaining)
        if out.requires_grad:
            out = checkpoint(_run_chunk, out, cur_steps, use_reentrant=False)
        else:
            out = _run_chunk(out, cur_steps)
        remaining -= cur_steps
    return out.to(dtype=orig_dtype)


def solve_fvm_forward(
    T0: Tensor,
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t: float,
    cfl_safety: float = 0.5,
    domain_length: float = 1.0,
    backward_mode: str = "exact_self_adjoint",
    chunk_size: int = 25,
    qk: QuadrantConductivities | None = None,
) -> tuple[Tensor, int, float]:
    """Advance T0 deterministically to dimensionless time t via F^t(T0; K_eff, M).

    Args:
        T0: Initial temperature field, shape (B, 1, H, W).
        k_xx, k_xy, k_yy: Effective conductivity components, shape (B, 1, H, W).
        mask: Binary solid mask M in {0, 1}, shape (B, 1, H, W).
        t: Target dimensionless time >= 0.
        cfl_safety: CFL safety factor in (0, 1); default 0.5 guarantees eigenvalues in [0, 1].
        domain_length: Physical domain side length (default 1.0).
        backward_mode: 'exact_self_adjoint' (O(1) VRAM, default) or 'checkpoint'.
        chunk_size: Steps per checkpoint segment when backward_mode == 'checkpoint'.
        qk: Optional precomputed QuadrantConductivities.

    Returns:
        (T_t, n_steps, dt_used)
    """
    if t < 0.0:
        raise ValueError(f"Diffusion time t must be non-negative, got {t}")

    T0_4d = _ensure_4d(T0)
    if qk is None:
        phys_dtype = torch.float64 if T0_4d.dtype == torch.float64 else torch.float32
        qk = precompute_quadrant_conductivities(
            k_xx.to(dtype=phys_dtype),
            k_xy.to(dtype=phys_dtype),
            k_yy.to(dtype=phys_dtype),
            mask.to(dtype=phys_dtype),
            domain_length=domain_length,
        )

    if t == 0.0:
        return T0_4d * qk.mask.to(dtype=T0_4d.dtype), 0, 0.0

    dt_max = compute_cfl_dt(
        k_xx, k_xy, k_yy, mask, cfl_safety=cfl_safety, domain_length=domain_length
    )
    n_steps = max(1, int(torch.ceil(torch.tensor(t / dt_max)).item()))
    dt = t / float(n_steps)

    if backward_mode == "exact_self_adjoint":
        T_t = _ExactAdjointFVMFunction.apply(T0_4d, qk, dt, n_steps)
    elif backward_mode == "checkpoint":
        T_t = _rollout_checkpointed(T0_4d, qk, dt, n_steps, chunk_size=chunk_size)
    else:
        raise ValueError(f"Unknown backward_mode '{backward_mode}'")

    return T_t, n_steps, dt
