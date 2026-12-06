"""Phase 3 tests: B2 Isotropic DDPM parameter parity, sampler, trainer, and UQ calibration metrics."""

from __future__ import annotations

import torch

from src.baselines.isotropic_ddpm import (
    B2Config,
    B2Trainer,
    CosineDDPMSchedule,
    build_b2_model,
    load_b2_config,
    pack_isotropic_b2_input,
    sample_b2,
)
from src.evaluation.metrics import uq_metrics
from src.models.unet import count_parameters
from src.training.trainer import TrainConfig, build_model


def _tiny_b2_cfg(**kw) -> B2Config:
    cfg = B2Config(
        name="b2_smoke", steps=4, batch_size=4, base_channels=8, channel_mults=(1, 2),
        attention_resolutions=(16,), time_emb_dim=32, resolution=32, warmup_steps=2,
        num_timesteps=50, sampling_steps=5, log_every=2, eval_every=2, ckpt_every=2,
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_b2_ours_exact_parameter_parity():
    b2_cfg = load_b2_config("configs/b2_isotropic_ddpm.yaml")
    b2_model = build_b2_model(b2_cfg)
    ours_model = build_model(TrainConfig())
    n_b2 = count_parameters(b2_model)
    n_ours = count_parameters(ours_model)
    assert n_b2 == 27_020_481
    assert n_b2 == n_ours


def test_b2_schedule_and_zero_void_leak():
    sched = CosineDDPMSchedule(num_timesteps=100)
    assert torch.all(sched.alpha_bar[:-1] > sched.alpha_bar[1:])
    B, H, W = 3, 32, 32
    mask = torch.ones(B, 1, H, W)
    mask[:, :, 10:18, 10:18] = 0.0
    T0 = torch.rand(B, 1, H, W) * mask
    tau = torch.tensor([0, 49, 99])
    x_tau = sched.q_sample(T0, tau, mask)
    assert torch.all(x_tau[mask == 0] == 0.0)

    t_obs = torch.tensor([0.002, 0.006, 0.012])
    inp = pack_isotropic_b2_input(x_tau, T0, t_obs, mask)
    assert inp.shape == (B, 5, H, W)
    assert torch.all(inp[:, 3] == 0.0)
    assert torch.all(inp[:, :4][mask.expand(-1, 4, -1, -1) == 0] == 0.0)

    model = build_b2_model(_tiny_b2_cfg()).eval()
    for eta in (0.0, 1.0):
        out = sample_b2(model, T0, mask, t_obs, sched, sampling_steps=5, eta=eta, num_samples=3, amp=False)
        assert out.shape == (3, B, 1, H, W)
        assert torch.isfinite(out).all()
        assert torch.all(out[:, mask == 0] == 0.0)


def test_b2_trainer_smoke_and_resume(tmp_path):
    torch.manual_seed(0)
    B, N = 8, 32
    mask = torch.ones(B, 1, N, N)
    mask[:, :, 8:14, 8:14] = 0.0
    k_xx = torch.ones_like(mask) * mask
    k_xy = torch.zeros_like(mask)
    k_yy = torch.full_like(mask, 0.2) * mask
    T0 = torch.rand(B, 1, N, N) * mask
    data = dict(mask=mask, k_xx=k_xx, k_xy=k_xy, k_yy=k_yy, T0=T0)
    val = {k: v[:4] for k, v in data.items()}
    val["t"] = torch.full((4,), 0.004)
    val["T_t"] = val["T0"] * 0.5
    val["is_sharp"] = torch.tensor([True, True, False, False])

    cfg = _tiny_b2_cfg(out_root=str(tmp_path), steps=4)
    tr = B2Trainer(cfg, seed=101, device=torch.device("cpu"), data=data, val=val)
    res = tr.fit(resume=False)
    assert res["step"] == 4
    assert (tr.run_dir / "latest.pt").exists()
    assert (tr.run_dir / "final_metrics.json").exists()

    # Resume to step 6
    cfg2 = _tiny_b2_cfg(out_root=str(tmp_path), steps=6)
    tr2 = B2Trainer(cfg2, seed=101, device=torch.device("cpu"), data=data, val=val)
    res2 = tr2.fit(resume=True)
    assert res2["step"] == 6


def test_uq_calibration_metrics():
    g = torch.Generator().manual_seed(42)
    K, B, H, W = 64, 4, 32, 32
    mask = torch.ones(B, 1, H, W)
    mask[:, :, :8, :8] = 0.0
    # Spatially varying true uncertainty sigma_true in [0.02, 0.20]
    sigma_true = (0.02 + 0.18 * torch.rand(B, 1, H, W, generator=g)) * mask
    mean_pred = torch.rand(B, 1, H, W, generator=g) * mask
    # True target drawn from N(mean_pred, sigma_true^2)
    target = (mean_pred + sigma_true * torch.randn(B, 1, H, W, generator=g)) * mask
    # Well-calibrated ensemble drawn from N(mean_pred, sigma_true^2)
    samples = (mean_pred.unsqueeze(0) + sigma_true.unsqueeze(0) * torch.randn(K, B, 1, H, W, generator=g)) * mask.unsqueeze(0)

    m = uq_metrics(samples, target, mask)
    assert 0.85 <= m["cov90"] <= 0.95
    assert 0.90 <= m["cov95"] <= 0.99
    assert m["ece"] < 0.05
    assert m["pearson_r"] > 0.45
    assert m["spearman_rho"] > 0.45
