"""Phase 0 verification suite for the conservative 9-point symmetric FVM solver.

Covers ROADMAP.md gates:
- G0.1: O(h^2) spatial convergence on smooth oblique anisotropic field.
- G0.2: Exact First-Law thermal energy conservation (<1e-6 fp32, <1e-13 fp64).
- G0.3: Bit-exact zero boundary flux & zero diagonal checkerboard corner leak.
- G0.4: Exact self-adjointness & O(1)-VRAM adjoint gradient verification.
- G0.5: CFL L2 stability across all 5 materials & monotonicity/undershoot audit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.physics.fvm_solver import (
    apply_fvm_operator,
    build_conductivity_tensor,
    compute_cfl_dt,
    precompute_quadrant_conductivities,
    solve_fvm_forward,
)
from src.physics.geometries import generate_geometry_mask, generate_initial_temperature
from src.physics.materials import MATERIALS, generate_conductivity_field, make_grid


def test_g01_spatial_convergence_order() -> None:
    """G0.1: Observed spatial convergence order p >= 1.90 for theta=30 deg, r=10."""
    theta_val = math.radians(30.0)
    k_par_val, k_perp_val = 1.0, 0.1
    sigma0 = 0.08
    errors = []

    for res in (32, 64, 128):
        X, Y = make_grid(res, domain_length=1.0)
        dx = X - 0.5
        dy = Y - 0.5
        T_np = np.exp(-0.5 * (dx * dx + dy * dy) / (sigma0 * sigma0))

        k_par = torch.full((1, 1, res, res), k_par_val, dtype=torch.float64)
        k_perp = torch.full((1, 1, res, res), k_perp_val, dtype=torch.float64)
        theta = torch.full((1, 1, res, res), theta_val, dtype=torch.float64)
        mask = torch.ones((1, 1, res, res), dtype=torch.float64)

        k_xx, k_xy, k_yy = build_conductivity_tensor(k_par, k_perp, theta, mask=mask)
        qk = precompute_quadrant_conductivities(k_xx, k_xy, k_yy, mask)

        T = torch.from_numpy(T_np).to(torch.float64).unsqueeze(0).unsqueeze(0)
        L_num = apply_fvm_operator(T, qk).squeeze().numpy()

        kxx_s = float(k_xx[0, 0, 0, 0])
        kxy_s = float(k_xy[0, 0, 0, 0])
        kyy_s = float(k_yy[0, 0, 0, 0])
        L_exact = T_np * (
            (kxx_s * dx * dx + 2.0 * kxy_s * dx * dy + kyy_s * dy * dy) / (sigma0**4)
            - (kxx_s + kyy_s) / (sigma0**2)
        )
        # Measure L2 error over interior (excluding outer 2-cell ring where bump ~1e-9)
        diff = L_num[2:-2, 2:-2] - L_exact[2:-2, 2:-2]
        err_l2 = math.sqrt(float(np.mean(diff * diff)))
        errors.append(err_l2)

    order_32_64 = math.log2(errors[0] / errors[1])
    order_64_128 = math.log2(errors[1] / errors[2])
    assert order_32_64 >= 1.90, f"32->64 order too low: {order_32_64:.3f}"
    assert order_64_128 >= 1.90, f"64->128 order too low: {order_64_128:.3f}"


@pytest.mark.parametrize("geometry", ["naca_4digit_airfoil", "perforated_plate"])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
def test_g02_exact_first_law_energy_conservation(
    geometry: str, dtype: torch.dtype, tol: float
) -> None:
    """G0.2: 500-step deterministic rollout conserves sum(M * T) to machine tolerance."""
    rng = np.random.default_rng(7)
    mask_np = generate_geometry_mask(geometry, resolution=64, rng=rng)
    topo = "contour_sdf_tangent" if geometry == "naca_4digit_airfoil" else "sinusoidal"
    mat = generate_conductivity_field(
        mask_np, "carbon_fiber_cfrp", topo, rng=rng, dtype=dtype
    )
    T0, _ = generate_initial_temperature(mask_np, "sharp_defect", rng=rng, dtype=dtype)

    k_xx = mat["k_xx"].unsqueeze(0)
    k_xy = mat["k_xy"].unsqueeze(0)
    k_yy = mat["k_yy"].unsqueeze(0)
    mask = mat["mask"].unsqueeze(0)
    T0_b = T0.unsqueeze(0)

    qk = precompute_quadrant_conductivities(k_xx, k_xy, k_yy, mask)
    dt = compute_cfl_dt(k_xx, k_xy, k_yy, mask, cfl_safety=0.5)

    E0 = float((T0_b * mask).sum().item())
    state = T0_b * mask
    for _ in range(500):
        state = state + dt * apply_fvm_operator(state, qk)

    E_final = float((state * mask).sum().item())
    rel_drift = abs(E_final - E0) / abs(E0)
    assert rel_drift < tol, f"Energy drift {rel_drift:.2e} exceeded {tol:.1e}"
    # Void pixels must remain bit-exact zero
    assert torch.all(state[mask == 0] == 0.0)


def test_g03_no_diagonal_corner_leak_deterministic() -> None:
    """G0.3: Zero heat crosses diagonal checkerboard void corner under 45 deg CFRP."""
    res = 32
    mask = torch.zeros((1, 1, res, res), dtype=torch.float64)
    # Bottom-left and top-right quadrants touch ONLY at diagonal corner (15,15)<->(16,16)
    mask[:, :, :16, :16] = 1.0
    mask[:, :, 16:, 16:] = 1.0

    k_par = torch.full((1, 1, res, res), 1.0, dtype=torch.float64)
    k_perp = torch.full((1, 1, res, res), 0.05, dtype=torch.float64)
    theta = torch.full((1, 1, res, res), math.radians(45.0), dtype=torch.float64)
    k_xx, k_xy, k_yy = build_conductivity_tensor(k_par, k_perp, theta, mask=mask)
    qk = precompute_quadrant_conductivities(k_xx, k_xy, k_yy, mask)
    dt = compute_cfl_dt(k_xx, k_xy, k_yy, mask, cfl_safety=0.5)

    T = torch.zeros((1, 1, res, res), dtype=torch.float64)
    T[:, :, :16, :16] = 1.0

    for _ in range(500):
        T = T + dt * apply_fvm_operator(T, qk)

    # Disconnected top-right solid block and all void cells must remain bit-exact 0.0
    assert torch.all(T[:, :, 16:, 16:] == 0.0), "Heat leaked across diagonal void corner!"
    assert torch.all(T[mask == 0] == 0.0), "Heat leaked into void cells!"
    # Bottom-left block should remain constant at 1.0 (insulated uniform state)
    assert torch.allclose(T[:, :, :16, :16], torch.ones_like(T[:, :, :16, :16]), atol=1e-13)


def test_g04_self_adjointness_and_exact_adjoint_gradcheck() -> None:
    """G0.4: Exact symmetry <u, Lv> == <Lu, v> and exact-adjoint backward verification."""
    rng = np.random.default_rng(13)
    mask_np = generate_geometry_mask("naca_4digit_airfoil", resolution=32, rng=rng)
    mat = generate_conductivity_field(
        mask_np, "carbon_fiber_cfrp", "bimaterial_pocket", rng=rng, dtype=torch.float64
    )
    k_xx = mat["k_xx"].unsqueeze(0)
    k_xy = mat["k_xy"].unsqueeze(0)
    k_yy = mat["k_yy"].unsqueeze(0)
    mask = mat["mask"].unsqueeze(0)
    qk = precompute_quadrant_conductivities(k_xx, k_xy, k_yy, mask)

    gen = torch.Generator().manual_seed(42)
    u = torch.randn((1, 1, 32, 32), dtype=torch.float64, generator=gen) * mask
    v = torch.randn((1, 1, 32, 32), dtype=torch.float64, generator=gen) * mask

    Lu = apply_fvm_operator(u, qk)
    Lv = apply_fvm_operator(v, qk)
    lhs = float((u * Lv).sum().item())
    rhs = float((Lu * v).sum().item())
    scale = float(u.norm() * Lv.norm()) + 1e-12
    assert abs(lhs - rhs) / scale < 1e-13, f"Asymmetry detected: {abs(lhs - rhs) / scale:.2e}"
    # Negative semi-definiteness: <u, L u> <= 0
    assert float((u * Lu).sum().item()) <= 1e-13

    # Cross-check exact_self_adjoint vs chunked checkpoint backward in float32 over ~80 steps
    base_t0 = torch.rand((1, 1, 32, 32), dtype=torch.float32, generator=gen) * mask.float()
    T0_a = base_t0.clone().requires_grad_(True)
    T0_b = base_t0.clone().requires_grad_(True)
    target = torch.rand((1, 1, 32, 32), dtype=torch.float32, generator=gen) * mask.float()

    out_adj, n_steps, _ = solve_fvm_forward(
        T0_a, k_xx.float(), k_xy.float(), k_yy.float(), mask.float(),
        t=0.008, backward_mode="exact_self_adjoint",
    )
    out_chk, _, _ = solve_fvm_forward(
        T0_b, k_xx.float(), k_xy.float(), k_yy.float(), mask.float(),
        t=0.008, backward_mode="checkpoint", chunk_size=15,
    )
    assert n_steps >= 20
    assert torch.allclose(out_adj, out_chk, rtol=1e-5, atol=1e-6)

    loss_a = ((out_adj - target) * mask.float()).pow(2).sum()
    loss_b = ((out_chk - target) * mask.float()).pow(2).sum()
    loss_a.backward()
    loss_b.backward()

    rel_grad_err = float((T0_a.grad - T0_b.grad).norm() / (T0_b.grad.norm() + 1e-12))
    assert rel_grad_err < 1e-5, f"Adjoint vs checkpoint grad mismatch: {rel_grad_err:.2e}"

    # Finite-difference gradcheck in float64 on a compact 8x8 masked problem
    m_small = torch.ones((1, 1, 8, 8), dtype=torch.float64)
    m_small[:, :, 3:5, 3:5] = 0.0
    kp = torch.full((1, 1, 8, 8), 1.0, dtype=torch.float64)
    kt = torch.full((1, 1, 8, 8), 0.1, dtype=torch.float64)
    th = torch.full((1, 1, 8, 8), 0.7, dtype=torch.float64)
    kxx_s, kxy_s, kyy_s = build_conductivity_tensor(kp, kt, th, mask=m_small)
    T_s = (torch.rand((1, 1, 8, 8), dtype=torch.float64, generator=gen) * m_small).requires_grad_(
        True
    )

    assert torch.autograd.gradcheck(
        lambda x: solve_fvm_forward(
            x, kxx_s, kxy_s, kyy_s, m_small, t=0.004, backward_mode="exact_self_adjoint"
        )[0],
        (T_s,),
        eps=1e-6,
        atol=1e-5,
    )


def test_g05_cfl_stability_and_nonnegativity_audit() -> None:
    """G0.5: Monotonic L2 decay across all 5 materials; M-matrix non-negativity & oblique audit."""
    rng = np.random.default_rng(99)
    mask_np = generate_geometry_mask("perforated_plate", resolution=64, rng=rng)
    T0, _ = generate_initial_temperature(
        mask_np, "sharp_defect", rng=rng, sharp_subtype="rectangle", dtype=torch.float32
    )
    T0_b = T0.unsqueeze(0)

    # 1. All 5 materials obey strict L2 energy decay under automatic CFL (eta=0.5)
    for mat_name in MATERIALS:
        mat = generate_conductivity_field(mask_np, mat_name, "straight", rng=rng)
        k_xx = mat["k_xx"].unsqueeze(0)
        k_xy = mat["k_xy"].unsqueeze(0)
        k_yy = mat["k_yy"].unsqueeze(0)
        mask = mat["mask"].unsqueeze(0)
        qk = precompute_quadrant_conductivities(k_xx, k_xy, k_yy, mask)
        dt = compute_cfl_dt(k_xx, k_xy, k_yy, mask, cfl_safety=0.5)

        state = T0_b * mask
        prev_norm = float(state.norm().item())
        for _ in range(100):
            state = state + dt * apply_fvm_operator(state, qk)
            cur_norm = float(state.norm().item())
            assert cur_norm <= prev_norm + 1e-6, f"L2 instability for {mat_name}"
            prev_norm = cur_norm

    # 2. Strict non-negativity in M-matrix regime (isotropic, mild 2.5:1, and grid-aligned CFRP)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)
    m_matrix_cases = [
        (0.8, 0.8, 0.0),
        (0.45, 0.18, 22.5),
        (1.0, 0.05, 0.0),
        (1.0, 0.05, 90.0),
    ]
    for k_par_v, k_perp_v, deg in m_matrix_cases:
        kp = torch.full_like(mask_t, k_par_v)
        kt = torch.full_like(mask_t, k_perp_v)
        th = torch.full_like(mask_t, math.radians(deg))
        kxx, kxy, kyy = build_conductivity_tensor(kp, kt, th, mask=mask_t)
        T_out, _, _ = solve_fvm_forward(T0_b, kxx, kxy, kyy, mask_t, t=0.006, cfl_safety=0.5)
        assert float(T_out.min().item()) >= -1e-7, (
            f"Unexpected negative temperature {float(T_out.min()):.2e} in M-matrix regime"
        )

    # 3. Extreme oblique 30:1 graphite (22.5 deg): L2 stable, energy conserving, bounded undershoot
    kp = torch.full_like(mask_t, 1.0)
    kt = torch.full_like(mask_t, 1.0 / 30.0)
    th = torch.full_like(mask_t, math.radians(22.5))
    kxx, kxy, kyy = build_conductivity_tensor(kp, kt, th, mask=mask_t)
    T_obl, _, _ = solve_fvm_forward(T0_b, kxx, kxy, kyy, mask_t, t=0.006, cfl_safety=0.5)
    assert float(T_obl.min().item()) > -0.05, f"Excessive oblique undershoot: {float(T_obl.min())}"
    assert float(T_obl.norm()) <= float(T0_b.norm()) + 1e-6
