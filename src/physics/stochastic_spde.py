"""Variant B fluctuating anisotropic heat transport (conservative discrete SPDE).

Discretizes:
    dT = div(K_eff grad T) dt + sigma div(M K_eff^{1/2} dW_t)

using the exact factorization L = -D^T K_block D from fvm_solver.py so that
discrete stochastic increments S(Z) = sigma sqrt(dt) D^T K_block^{1/2} Z satisfy:
- Exact discrete fluctuation-dissipation balance: Cov(S(Z)) = -sigma^2 dt L.
- Exact First-Law thermal energy conservation at every step: sum(M * S(Z)) == 0.
- Bit-exact zero stochastic flux across exterior borders and void holes (M = 0).
- Closed-form, branchless 2x2 symmetric PSD matrix square root (K^q)^{1/2}.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from src.physics.fvm_solver import (
    QuadrantConductivities,
    _ensure_4d,
    apply_fvm_operator,
    compute_cfl_dt,
    precompute_quadrant_conductivities,
)


@dataclass(frozen=True)
class QuadrantSqrtConductivities:
    """Precomputed symmetric PSD square roots (K^q)^{1/2} = [[s_a, s_c], [s_c, s_b]]."""

    sa_ne: Tensor
    sb_ne: Tensor
    sc_ne: Tensor
    sa_nw: Tensor
    sb_nw: Tensor
    sc_nw: Tensor
    sa_se: Tensor
    sb_se: Tensor
    sc_se: Tensor
    sa_sw: Tensor
    sb_sw: Tensor
    sc_sw: Tensor
    mask: Tensor
    h: float


def sqrt_2x2_psd(a: Tensor, c: Tensor, b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Branchless closed-form symmetric PSD square root of [[a, c], [c, b]].

    For a >= 0, b >= 0, ab - c^2 >= 0:
      s = sqrt(max(a*b - c^2, 0))
      tau = sqrt(a + b + 2*s)
      K^{1/2} = (1 / tau) * [[a + s, c], [c, b + s]]   (0 where a + b == 0).
    """
    det = torch.clamp(a * b - c * c, min=0.0)
    s = torch.sqrt(det)
    tr_plus = a + b + 2.0 * s
    nonzero = (a + b) > 0.0
    safe_tau = torch.sqrt(torch.where(nonzero, tr_plus, torch.ones_like(tr_plus)))
    inv_tau = torch.where(nonzero, 1.0 / safe_tau, torch.zeros_like(safe_tau))

    sa = (a + s) * inv_tau
    sb = (b + s) * inv_tau
    sc = c * inv_tau
    return sa, sc, sb


def precompute_quadrant_sqrt(qk: QuadrantConductivities) -> QuadrantSqrtConductivities:
    """Precompute closed-form 2x2 PSD matrix square roots for all 4 quadrants."""
    sa_ne, sc_ne, sb_ne = sqrt_2x2_psd(qk.ax_e, qk.c_ne, qk.by_n)
    sa_nw, sc_nw, sb_nw = sqrt_2x2_psd(qk.ax_w, qk.c_nw, qk.by_n)
    sa_se, sc_se, sb_se = sqrt_2x2_psd(qk.ax_e, qk.c_se, qk.by_s)
    sa_sw, sc_sw, sb_sw = sqrt_2x2_psd(qk.ax_w, qk.c_sw, qk.by_s)

    return QuadrantSqrtConductivities(
        sa_ne=sa_ne,
        sb_ne=sb_ne,
        sc_ne=sc_ne,
        sa_nw=sa_nw,
        sb_nw=sb_nw,
        sc_nw=sc_nw,
        sa_se=sa_se,
        sb_se=sb_se,
        sc_se=sc_se,
        sa_sw=sa_sw,
        sb_sw=sb_sw,
        sc_sw=sc_sw,
        mask=qk.mask,
        h=qk.h,
    )


def sample_conservative_stochastic_increment(
    qsqrt: QuadrantSqrtConductivities,
    sigma: float,
    dt: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one conservative Variant B stochastic increment sigma * sqrt(dt) * D^T K^{1/2} Z.

    Satisfies Cov(dT_stoch) = -sigma^2 * dt * L and sum(M * dT_stoch) == 0 exactly.
    """
    if sigma == 0.0 or dt == 0.0:
        return torch.zeros_like(qsqrt.mask)

    B, C, H, W = qsqrt.mask.shape
    dtype = qsqrt.mask.dtype
    device = qsqrt.mask.device
    inv_h = 1.0 / qsqrt.h

    # Draw 4 independent 2D standard normal fields (one per quadrant: NE, NW, SE, SW)
    z = torch.randn((8, B, C, H, W), dtype=dtype, device=device, generator=generator)

    # Apply (K^q)^{1/2} Z^q in each quadrant
    vx_ne = qsqrt.sa_ne * z[0] + qsqrt.sc_ne * z[1]
    vy_ne = qsqrt.sc_ne * z[0] + qsqrt.sb_ne * z[1]

    vx_nw = qsqrt.sa_nw * z[2] + qsqrt.sc_nw * z[3]
    vy_nw = qsqrt.sc_nw * z[2] + qsqrt.sb_nw * z[3]

    vx_se = qsqrt.sa_se * z[4] + qsqrt.sc_se * z[5]
    vy_se = qsqrt.sc_se * z[4] + qsqrt.sb_se * z[5]

    vx_sw = qsqrt.sa_sw * z[6] + qsqrt.sc_sw * z[7]
    vy_sw = qsqrt.sc_sw * z[6] + qsqrt.sb_sw * z[7]

    # Adjoint face assembly D^T (factor 0.5 matches <v, D T> where D = 0.5 * g^q)
    zero_x = torch.zeros((B, C, H, 1), dtype=dtype, device=device)
    vx_int = 0.5 * (
        vx_ne[..., :, :-1] + vx_se[..., :, :-1] + vx_nw[..., :, 1:] + vx_sw[..., :, 1:]
    )
    vx_faces = torch.cat([zero_x, vx_int, zero_x], dim=-1)

    zero_y = torch.zeros((B, C, 1, W), dtype=dtype, device=device)
    vy_int = 0.5 * (
        vy_ne[..., :-1, :] + vy_nw[..., :-1, :] + vy_se[..., 1:, :] + vy_sw[..., 1:, :]
    )
    vy_faces = torch.cat([zero_y, vy_int, zero_y], dim=-2)

    # Conservative negative divergence on each cell
    d_transpose_v = -(vx_faces[..., :, 1:] - vx_faces[..., :, :-1]) * inv_h - (
        vy_faces[..., 1:, :] - vy_faces[..., :-1, :]
    ) * inv_h

    scale = sigma * (dt**0.5)
    return (scale * d_transpose_v) * qsqrt.mask


def make_quadratic_time_schedule(t_max: float = 0.012, macro_steps: int = 40) -> Tensor:
    """Quadratic macro diffusion schedule t_s = t_max * (s / S)^2 for s = 0..S."""
    s = torch.linspace(0.0, 1.0, macro_steps + 1, dtype=torch.float64)
    return t_max * (s * s)


@torch.no_grad()
def forward_variant_b_spde(
    T0: Tensor,
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t: float,
    sigma: float = 0.02,
    readout_sigma: float = 0.0,
    cfl_safety: float = 0.5,
    domain_length: float = 1.0,
    generator: torch.Generator | None = None,
    qk: QuadrantConductivities | None = None,
    qsqrt: QuadrantSqrtConductivities | None = None,
) -> tuple[Tensor, int, float]:
    """Simulate Variant B fluctuating anisotropic heat transport from 0 to time t.

    Args:
        T0: Initial temperature field, shape (B, 1, H, W).
        k_xx, k_xy, k_yy: Effective conductivity tensor components, shape (B, 1, H, W).
        mask: Binary solid mask M in {0, 1}, shape (B, 1, H, W).
        t: Target dimensionless time >= 0.
        sigma: Conservative fluctuating transport amplitude (default 0.02).
        readout_sigma: Optional additive masked IR sensor noise at observation time t.
        cfl_safety: Explicit Euler CFL factor in (0, 1) (default 0.5).
        domain_length: Spatial domain side length (default 1.0).
        generator: Optional PyTorch RNG for deterministic reproducibility.
        qk, qsqrt: Optional precomputed quadrant tensors.

    Returns:
        (T_t_obs, n_steps, dt_used)
    """
    if t < 0.0:
        raise ValueError(f"Diffusion time t must be non-negative, got {t}")

    T0_4d = _ensure_4d(T0)
    phys_dtype = torch.float64 if T0_4d.dtype == torch.float64 else torch.float32

    if qk is None:
        qk = precompute_quadrant_conductivities(
            k_xx.to(dtype=phys_dtype),
            k_xy.to(dtype=phys_dtype),
            k_yy.to(dtype=phys_dtype),
            mask.to(dtype=phys_dtype),
            domain_length=domain_length,
        )
    if qsqrt is None:
        qsqrt = precompute_quadrant_sqrt(qk)

    state = T0_4d.to(dtype=phys_dtype) * qk.mask

    if t == 0.0:
        n_steps, dt = 0, 0.0
    else:
        dt_max = compute_cfl_dt(
            k_xx, k_xy, k_yy, mask, cfl_safety=cfl_safety, domain_length=domain_length
        )
        n_steps = max(1, int(torch.ceil(torch.tensor(t / dt_max)).item()))
        dt = t / float(n_steps)
        for _ in range(n_steps):
            det_inc = dt * apply_fvm_operator(state, qk)
            stoch_inc = sample_conservative_stochastic_increment(
                qsqrt, sigma=sigma, dt=dt, generator=generator
            )
            state = state + det_inc + stoch_inc

    if readout_sigma > 0.0:
        eps = torch.randn(
            state.shape, dtype=state.dtype, device=state.device, generator=generator
        )
        state = (state + readout_sigma * eps) * qk.mask

    return state.to(dtype=T0_4d.dtype), n_steps, dt
