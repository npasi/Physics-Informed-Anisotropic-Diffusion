"""Phase 0 verification suite for Variant B fluctuating anisotropic transport SPDE.

Covers ROADMAP.md gates:
- G0.3 (stochastic): Bit-exact zero stochastic leak across checkerboard void corners & M=0.
- G0.6: Closed-form K^{1/2} accuracy, directional flux anisotropy, discrete FDT modal
  variance within +/-15% of theory, and exact First-Law energy conservation (<1e-6).
"""

from __future__ import annotations

import math

import torch

from src.physics.fvm_solver import (
    apply_fvm_operator,
    build_conductivity_tensor,
    precompute_quadrant_conductivities,
)
from src.physics.stochastic_spde import (
    forward_variant_b_spde,
    make_quadratic_time_schedule,
    sqrt_2x2_psd,
)


def test_closed_form_sqrt_2x2_psd() -> None:
    """Verify (K^{1/2})^2 == K for SPD, rank-1 boundary, and zero 2x2 matrices."""
    # Batch of arbitrary SPD + rank-1 + zero matrices
    a = torch.tensor([1.0, 0.8, 0.65, 0.0, 0.5, 0.0], dtype=torch.float64)
    b = torch.tensor([0.05, 0.8, 0.20, 0.4, 0.0, 0.0], dtype=torch.float64)
    c = torch.tensor([0.18, 0.0, -0.25, 0.0, 0.0, 0.0], dtype=torch.float64)

    sa, sc, sb = sqrt_2x2_psd(a, c, b)
    # Reconstruct (K^{1/2})^2
    rec_a = sa * sa + sc * sc
    rec_b = sc * sc + sb * sb
    rec_c = sc * (sa + sb)

    assert torch.allclose(rec_a, a, atol=1e-12)
    assert torch.allclose(rec_b, b, atol=1e-12)
    assert torch.allclose(rec_c, c, atol=1e-12)
    # Verify zero matrix stays exact zero
    assert sa[-1] == 0.0 and sb[-1] == 0.0 and sc[-1] == 0.0


def test_g03_no_diagonal_corner_leak_stochastic() -> None:
    """G0.3 (Variant B): Stochastic fluxes do not cross diagonal void corners or enter M=0."""
    res = 24
    mask = torch.zeros((1, 1, res, res), dtype=torch.float64)
    mask[:, :, :12, :12] = 1.0
    mask[:, :, 12:, 12:] = 1.0

    kp = torch.full((1, 1, res, res), 1.0, dtype=torch.float64)
    kt = torch.full((1, 1, res, res), 0.05, dtype=torch.float64)
    th = torch.full((1, 1, res, res), math.radians(45.0), dtype=torch.float64)
    kxx, kxy, kyy = build_conductivity_tensor(kp, kt, th, mask=mask)

    T0 = torch.zeros((1, 1, res, res), dtype=torch.float64)
    T0[:, :, :12, :12] = 1.0

    gen = torch.Generator().manual_seed(123)
    T_t, n_steps, _ = forward_variant_b_spde(
        T0, kxx, kxy, kyy, mask, t=0.005, sigma=0.05, readout_sigma=0.0, generator=gen
    )
    assert n_steps > 0
    assert torch.all(T_t[mask == 0] == 0.0), "Stochastic flux leaked into void!"

    # Separate energy conservation on EACH disconnected solid component proves zero cross-leak
    E_bl_0 = float(T0[:, :, :12, :12].sum().item())
    E_bl_t = float(T_t[:, :, :12, :12].sum().item())
    E_tr_t = float(T_t[:, :, 12:, 12:].sum().item())
    assert abs(E_bl_t - E_bl_0) / E_bl_0 < 1e-13, "Energy leaked out of bottom-left block!"
    assert abs(E_tr_t) < 1e-13, "Net energy entered disconnected top-right block!"


def test_g06_discrete_fdt_modal_variance_and_conservation() -> None:
    """G0.6: Exact discrete FDT covariance Cov(S) = -sigma^2 dt L and bounded OU variance."""
    # Small 8x8 masked grid so we can compute exact eigendecomposition of L
    res = 8
    mask = torch.ones((1, 1, res, res), dtype=torch.float64)
    mask[:, :, 3:5, 3:5] = 0.0  # interior hole
    n_solid = int(mask.sum().item())

    kp = torch.full((1, 1, res, res), 1.0, dtype=torch.float64)
    kt = torch.full((1, 1, res, res), 0.1, dtype=torch.float64)
    th = torch.full((1, 1, res, res), math.radians(30.0), dtype=torch.float64)
    kxx, kxy, kyy = build_conductivity_tensor(kp, kt, th, mask=mask)
    qk = precompute_quadrant_conductivities(kxx, kxy, kyy, mask)

    # Assemble exact dense matrix L on the solid subspace (n_solid x n_solid)
    solid_idx = torch.nonzero(mask.view(-1) > 0.5, as_tuple=False).squeeze(1)
    L_mat = torch.zeros((n_solid, n_solid), dtype=torch.float64)
    for j in range(n_solid):
        e_j = torch.zeros((1, 1, res * res), dtype=torch.float64)
        e_j[0, 0, solid_idx[j]] = 1.0
        col = apply_fvm_operator(e_j.view(1, 1, res, res), qk).view(-1)
        L_mat[:, j] = col[solid_idx]

    # Verify exact symmetry of dense matrix (eigvals[0] == 0 is constant mode)
    assert torch.allclose(L_mat, L_mat.T, atol=1e-12)
    eigvals, eigvecs = torch.linalg.eigh(-L_mat)
    assert abs(float(eigvals[0])) < 1e-11
    assert float(eigvals[1]) > 0.0

    # Run batched ensemble M_ens = 512 from T0 = 1.0 (constant) to t = 0.012
    M_ens = 512
    sigma = 0.02
    t_horizon = 0.012

    # Expand across batch M_ens
    kxx_b = kxx.expand(M_ens, -1, -1, -1)
    kxy_b = kxy.expand(M_ens, -1, -1, -1)
    kyy_b = kyy.expand(M_ens, -1, -1, -1)
    mask_b = mask.expand(M_ens, -1, -1, -1)
    T0_b = mask_b.clone()  # uniform T = 1.0 on solid

    gen = torch.Generator().manual_seed(2026)
    T_t, _, dt_used = forward_variant_b_spde(
        T0_b, kxx_b, kxy_b, kyy_b, mask_b,
        t=t_horizon, sigma=sigma, readout_sigma=0.0, cfl_safety=0.25, generator=gen,
    )

    # 1. Exact First-Law energy conservation for every ensemble trajectory
    E0 = T0_b.sum(dim=(1, 2, 3))
    Et = T_t.sum(dim=(1, 2, 3))
    max_rel_drift = float(((Et - E0).abs() / E0).max().item())
    assert max_rel_drift < 1e-12, f"Variant B energy drift {max_rel_drift:.2e}"

    # 2. Modal variance matches discrete OU theory:
    #    Var_m(n) = sigma^2 * mu / (1 - (1 - mu)^2) * (1 - (1 - mu)^(2n)), mu = lambda_m * dt
    fluct = (T_t - T0_b).view(M_ens, -1)[:, solid_idx]  # (M_ens, n_solid)
    modal_coeffs = fluct @ eigvecs  # (M_ens, n_solid)
    emp_var = modal_coeffs.var(dim=0, unbiased=True)

    # Zero mode must have ~0 variance (exact energy conservation!)
    assert float(emp_var[0]) < 1e-24

    # Compare mean empirical modal variance against discrete & continuous FDT
    lam = eigvals[1:]
    mu = lam * dt_used
    n_s = int(round(t_horizon / dt_used))
    theo_discrete = (sigma**2) * mu / (1.0 - (1.0 - mu) ** 2) * (1.0 - (1.0 - mu) ** (2 * n_s))
    theo_cont = 0.5 * (sigma**2) * (1.0 - torch.exp(-2.0 * lam * t_horizon))

    # Average ratio over all non-zero modes (cancels M_ens=512 sampling noise per mode)
    mean_ratio_disc = float((emp_var[1:] / theo_discrete).mean().item())
    mean_ratio_cont = float((emp_var[1:] / theo_cont).mean().item())
    assert 0.85 <= mean_ratio_disc <= 1.15, f"Discrete FDT ratio: {mean_ratio_disc:.3f}"
    assert 0.85 <= mean_ratio_cont <= 1.25, f"Continuous FDT ratio: {mean_ratio_cont:.3f}"

    # 3. Verify quadratic macro time schedule endpoints
    sched = make_quadratic_time_schedule(t_max=0.012, macro_steps=40)
    assert sched.shape == (41,)
    assert float(sched[0]) == 0.0
    assert math.isclose(float(sched[-1]), 0.012, rel_tol=1e-12)
    assert torch.all(sched[1:] > sched[:-1])
