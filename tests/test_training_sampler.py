"""Phase 2 smoke tests: fast rollouts, 2-term loss gradient flow, EMA, checkpoints, sampler."""

from __future__ import annotations

import math

import pytest
import torch

from src.evaluation.metrics import high_freq_lsd, masked_rmse, masked_ssim
from src.models.sampler import build_reverse_times, reverse_sample
from src.physics.fast_rollout import fvm_forward_per_sample, variant_b_per_sample
from src.physics.fvm_solver import build_conductivity_tensor, solve_fvm_forward
from src.training.trainer import (
    TrainConfig,
    Trainer,
    lambda_pde_at,
    lr_factor,
    masked_rec_loss,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N = 32


def _synthetic_batch(B: int = 6, n: int = N, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, n), torch.linspace(0, 1, n), indexing="ij")
    mask = torch.ones(B, 1, n, n)
    mask[:, :, n // 3: n // 3 + 4, n // 3: n // 3 + 4] = 0.0  # interior void hole
    mask[1::2, :, :, : n // 4] = 0.0  # cut-out on every other sample
    theta = torch.rand(B, 1, 1, 1, generator=g) * math.pi * torch.ones(B, 1, n, n)
    k_par = torch.full((B, 1, n, n), 1.0)
    k_perp = k_par / (1.0 + 19.0 * torch.rand(B, 1, 1, 1, generator=g))
    k_xx, k_xy, k_yy = build_conductivity_tensor(k_par, k_perp, theta, mask)
    cx, cy = torch.rand(B, 1, 1, 1, generator=g) * 0.4 + 0.5, torch.rand(B, 1, 1, 1, generator=g) * 0.4 + 0.5
    T0 = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.08**2)) * mask
    T0[2:4, :, n // 2 + 2: n // 2 + 8, n // 2 + 2: n // 2 + 8] = 0.9  # sharp defects
    T0 = T0 * mask
    return {k: v.to(DEV) for k, v in
            dict(mask=mask, k_xx=k_xx * mask, k_xy=k_xy * mask, k_yy=k_yy * mask, T0=T0).items()}


def _tiny_cfg(**kw) -> TrainConfig:
    cfg = TrainConfig(
        name="smoke", steps=4, batch_size=4, base_channels=8, channel_mults=(1, 2),
        attention_resolutions=(16,), time_emb_dim=32, resolution=N, warmup_steps=2,
        log_every=2, eval_every=2, ckpt_every=2, val_subset=0, val_path="",
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _trainer(tmp_path, **kw) -> Trainer:
    data = _synthetic_batch(B=8)
    val = {k: v[:4] for k, v in data.items()}
    val["t"] = torch.full((4,), 0.004, device=DEV)
    val["T_t"] = variant_b_per_sample(val["T0"], val["k_xx"], val["k_xy"], val["k_yy"],
                                      val["mask"], val["t"], sigma=0.02, readout_sigma=0.01)
    return Trainer(_tiny_cfg(**kw), seed=101, device=DEV, run_dir=tmp_path, data=data, val=val)


# ---- fast rollout ---------------------------------------------------------------------
def test_fast_rollout_matches_reference_single_sample():
    b = _synthetic_batch(B=1)
    ref, _, _ = solve_fvm_forward(b["T0"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"], t=0.005)
    out = fvm_forward_per_sample(b["T0"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"],
                                 t=torch.tensor([0.005], device=DEV))
    assert torch.allclose(out, ref, atol=1e-6)


def test_fast_rollout_per_sample_adjoint_and_conservation():
    b = _synthetic_batch(B=6)
    K = (b["k_xx"], b["k_xy"], b["k_yy"], b["mask"])
    t = torch.tensor([0.0, 0.001, 0.003, 0.006, 0.009, 0.012], device=DEV)
    x = (torch.randn_like(b["T0"]) * b["mask"]).requires_grad_(True)
    y = torch.randn_like(b["T0"]) * b["mask"]
    (fvm_forward_per_sample(x, *K, t=t) * y).sum().backward()
    Fy = fvm_forward_per_sample(y, *K, t=t)
    assert torch.allclose(x.grad, Fy, atol=1e-5)
    Tt = variant_b_per_sample(b["T0"], *K, t=t, sigma=0.02)
    e0 = (b["T0"] * b["mask"]).sum((1, 2, 3))
    e1 = (Tt * b["mask"]).sum((1, 2, 3))
    assert torch.all((e1 - e0).abs() / e0 < 1e-5)
    assert torch.equal(Tt * (1 - b["mask"]), torch.zeros_like(Tt))
    assert torch.allclose(Tt[0], b["T0"][0])  # t = 0 sample is untouched


# ---- loss & schedules -------------------------------------------------------------------
@pytest.mark.parametrize("rec", ["masked_l1", "masked_l2", "masked_smooth_l1"])
def test_masked_rec_loss_ignores_void(rec):
    b = _synthetic_batch(B=2)
    pred = b["T0"] + 1000.0 * (1 - b["mask"])  # garbage only in voids
    assert float(masked_rec_loss(pred, b["T0"], b["mask"], rec)) == 0.0


def test_energy_penalty_forbidden():
    with pytest.raises(ValueError):
        _tiny_cfg(energy_loss_weight=0.1).validate()


def test_schedules():
    assert lr_factor(0, 10, 100) == pytest.approx(0.1)
    assert lr_factor(10, 10, 100) == pytest.approx(1.0)
    assert lr_factor(100, 10, 100) == pytest.approx(0.0, abs=1e-12)
    assert lambda_pde_at(0, 1.0, 100) == 0.0
    assert lambda_pde_at(50, 1.0, 100) == pytest.approx(0.5)
    assert lambda_pde_at(500, 1.0, 100) == 1.0


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_two_term_loss_gradient_flow(tmp_path, lam):
    tr = _trainer(tmp_path, lambda_pde=lam)
    # Perturb the zero-initialized head so the PDE term has a non-trivial gradient path.
    torch.nn.init.normal_(tr.model.out_conv.weight, std=1e-2)
    tr.step = 10
    b = tr.make_batch()
    loss, stats = tr.compute_loss(b)
    loss.backward()
    gn = sum(float(p.grad.norm()) for p in tr.model.parameters() if p.grad is not None)
    assert math.isfinite(stats["loss"]) and gn > 0.0
    if lam == 0.0:
        assert math.isnan(stats["pde"])
    else:
        assert stats["pde"] > 0.0 and stats["loss"] > stats["rec"]


def test_pde_gradient_matches_checkpoint_reference(tmp_path):
    from src.training.trainer import pde_residual_loss
    b = _synthetic_batch(B=1)
    t = torch.tensor([0.004], device=DEV)
    x = (b["T0"] * 0.7).requires_grad_(True)
    Tt = solve_fvm_forward(b["T0"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"], t=0.004)[0]
    pde_residual_loss(x, Tt * 1.01, b["k_xx"], b["k_xy"], b["k_yy"], b["mask"], t).backward()
    g_fast = x.grad.clone()
    x.grad = None
    Ft, _, _ = solve_fvm_forward(x, b["k_xx"], b["k_xy"], b["k_yy"], b["mask"], t=0.004,
                                 backward_mode="checkpoint")
    (((Ft - Tt * 1.01) * b["mask"]).pow(2).sum() / b["mask"].sum()).backward()
    assert torch.allclose(g_fast, x.grad, atol=1e-6, rtol=1e-4)


# ---- EMA & checkpoints ------------------------------------------------------------------
def test_ema_update_and_checkpoint_roundtrip(tmp_path):
    tr = _trainer(tmp_path)
    ema_before = [p.clone() for p in tr.ema.parameters()]
    for _ in range(3):
        stats = tr.train_step()
        assert math.isfinite(stats["loss"])
    changed = any(not torch.equal(a, b) for a, b in zip(ema_before, tr.ema.parameters(), strict=True))
    assert changed, "EMA parameters did not move"
    # EMA lags the online model
    diff = sum(float((a - b).abs().sum()) for a, b in zip(tr.ema.parameters(), tr.model.parameters(), strict=True))
    assert diff > 0.0
    path = tr.save("latest.pt")
    tr2 = _trainer(tmp_path)
    tr2.load(path)
    assert tr2.step == tr.step
    for a, b in zip(tr.model.state_dict().values(), tr2.model.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(tr.ema.state_dict().values(), tr2.ema.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert tr2.sched.last_epoch == tr.sched.last_epoch


def test_fit_writes_logs_and_checkpoints(tmp_path):
    tr = _trainer(tmp_path)
    final = tr.fit(resume=False)
    assert final["step"] == 4 and math.isfinite(final["val_rmse"])
    for f in ("latest.pt", "best.pt", "train_log.csv", "final_metrics.json", "config.json"):
        assert (tmp_path / f).exists(), f


# ---- sampler ----------------------------------------------------------------------------
def test_reverse_time_chain_padding():
    times = build_reverse_times(torch.tensor([0.012, 0.003]), t_max=0.012, macro_steps=40)
    assert times.shape[0] == 41  # 40 transitions for t_obs = t_max
    assert torch.all(times[-1] == 0.0)
    assert torch.all(times[:-1] >= times[1:])  # monotone non-increasing per column
    assert times[0, 1] == pytest.approx(0.003)


def test_reverse_sampler_stability_and_zero_void_leak(tmp_path):
    tr = _trainer(tmp_path)
    torch.nn.init.normal_(tr.model.out_conv.weight, std=1e-2)
    v = tr.val
    t_obs = torch.tensor([0.012, 0.006, 0.002, 0.004], device=DEV)
    s = reverse_sample(tr.model.eval(), v["T_t"], v["k_xx"], v["k_xy"], v["k_yy"], v["mask"],
                       t_obs, gamma_rev=1.0, num_samples=3)
    assert s.shape == (3, 4, 1, N, N)
    assert torch.isfinite(s).all()
    assert torch.equal(s * (1 - v["mask"]), torch.zeros_like(s))
    assert float(s.std(0).mean()) > 0.0  # stochastic ensemble members differ
    assert float(s.abs().max()) < 10.0
    d = reverse_sample(tr.model.eval(), v["T_t"], v["k_xx"], v["k_xy"], v["k_yy"], v["mask"],
                       t_obs, gamma_rev=0.0, num_samples=2)
    assert torch.allclose(d[0], d[1])  # deterministic with gamma_rev = 0


def test_metrics_sanity():
    b = _synthetic_batch(B=3)
    T0, m = b["T0"], b["mask"]
    assert torch.allclose(masked_rmse(T0, T0, m), torch.zeros(3, device=DEV))
    assert torch.allclose(masked_ssim(T0, T0, m), torch.ones(3, device=DEV), atol=1e-5)
    assert torch.allclose(high_freq_lsd(T0, T0, m), torch.zeros(3, device=DEV), atol=1e-4)
    blurred = solve_fvm_forward(T0, b["k_xx"], b["k_xy"], b["k_yy"], m, t=0.01)[0]
    assert torch.all(masked_ssim(blurred, T0, m) < 1.0)
    assert torch.all(high_freq_lsd(blurred, T0, m) > 1.0)
