"""Phase 1 tests for Conditional U-Net architecture parity and Tikhonov B1 baseline."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.baselines.tikhonov import solve_tikhonov_single, sweep_tikhonov_l_curve
from src.models.unet import ConditionalUNet, count_parameters, pack_anisotropic_input
from src.physics.geometries import generate_geometry_mask, generate_initial_temperature
from src.physics.materials import generate_conductivity_field
from src.physics.stochastic_spde import forward_variant_b_spde


def test_b2_ours_param_parity_and_resolution_portability() -> None:
    """Verify bit-exact parameter parity between B2 and OURS, plus 64x64 & 128x128 support."""
    model_ours = ConditionalUNet(
        in_channels=5,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        attention_levels=(2, 3),
        time_emb_dim=256,
        log_warp_time=True,
        residual_t0_prediction=True,
    )
    model_b2 = ConditionalUNet(
        in_channels=5,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        attention_levels=(2, 3),
        time_emb_dim=256,
        log_warp_time=False,
        residual_t0_prediction=False,
    )
    assert count_parameters(model_ours) == count_parameters(model_b2)

    # Check zero-init residual identity at initialization: output == M * T_t
    mask = torch.zeros((2, 1, 64, 64))
    mask[:, :, 16:48, 16:48] = 1.0
    T_t = torch.rand((2, 1, 64, 64)) * mask
    kxx = torch.ones_like(mask) * mask
    kxy = torch.zeros_like(mask)
    kyy = torch.ones_like(mask) * mask
    x = pack_anisotropic_input(T_t, kxx, kxy, kyy, mask)
    t = torch.tensor([0.002, 0.012])

    y64 = model_ours(x, t)
    assert y64.shape == (2, 1, 64, 64)
    assert torch.allclose(y64, T_t, atol=1e-6)
    assert torch.all(y64[mask == 0] == 0.0)

    # Verify gradient flow
    loss = y64.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model_ours.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # Verify 128x128 resolution portability
    with torch.no_grad():
        x128 = torch.randn((1, 5, 128, 128))
        x128[:, 4:5] = (x128[:, 4:5] > 0).float()
        y128 = model_ours(x128, t[:1])
        assert y128.shape == (1, 1, 128, 128)
        assert torch.all(y128[x128[:, 4:5] == 0] == 0.0)


def test_g14_tikhonov_cg_lbfgs_and_l_curve() -> None:
    """G1.4 unit check: CG & L-BFGS-B converge tightly, clean L-curve, beat raw T_t."""
    rng = np.random.default_rng(17)
    mask_np = generate_geometry_mask("perforated_plate", resolution=32, rng=rng)
    mat = generate_conductivity_field(mask_np, "carbon_fiber_cfrp", "straight", rng=rng)
    T0, _ = generate_initial_temperature(
        mask_np, "sharp_defect", rng=rng, sharp_subtype="rectangle"
    )

    m = mat["mask"].unsqueeze(0)
    kxx = mat["k_xx"].unsqueeze(0)
    kxy = mat["k_xy"].unsqueeze(0)
    kyy = mat["k_yy"].unsqueeze(0)
    T0_b = T0.unsqueeze(0)

    gen = torch.Generator().manual_seed(5)
    T_t, _, _ = forward_variant_b_spde(
        T0_b, kxx, kxy, kyy, m, t=0.006, sigma=0.02, readout_sigma=0.01, generator=gen
    )

    # 1. Matrix-free CG convergence
    res_cg = solve_tikhonov_single(
        T_t, kxx, kxy, kyy, m, t=0.006, alpha=1e-3,
        reg_type="h1_gradient", method="cg", grad_tol=1e-7, max_iter=150,
    )
    assert res_cg.converged and res_cg.n_iter < 150
    assert res_cg.grad_norm <= 1e-7
    assert torch.all(res_cg.T_hat[m == 0] == 0.0)

    # 2. Projected non-negative L-BFGS-B convergence
    res_lbfgs = solve_tikhonov_single(
        T_t, kxx, kxy, kyy, m, t=0.006, alpha=1e-3,
        reg_type="h1_gradient", method="lbfgs_b_nonneg", grad_tol=1e-7, max_iter=150,
    )
    assert res_lbfgs.converged
    assert float(res_lbfgs.T_hat.min().item()) >= -1e-9

    # 3. L-curve sweep beats raw observation T_t on masked RMSE
    alphas = np.logspace(-6, -1, 12)
    best_tik, res_norms, reg_norms = sweep_tikhonov_l_curve(
        T_t, kxx, kxy, kyy, m, t=0.006, alphas=alphas, reg_type="h1_gradient", method="cg"
    )
    assert np.all(np.diff(res_norms) >= -1e-6)  # residual increases with alpha
    assert np.all(np.diff(reg_norms) <= 1e-6)   # regularizer decreases with alpha

    n_m = float(m.sum().item())
    rmse_raw = math.sqrt(float(((T_t - T0_b) * m).pow(2).sum().item() / n_m))
    rmse_tik = math.sqrt(float(((best_tik.T_hat - T0_b) * m).pow(2).sum().item() / n_m))
    assert rmse_tik < rmse_raw, f"Tikhonov ({rmse_tik:.4f}) failed to beat raw ({rmse_raw:.4f})"
