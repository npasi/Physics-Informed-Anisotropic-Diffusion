"""Baseline B2: Parameter-matched Conditional Isotropic DDPM (BLUEPRINT Sec. 7).

Reuses the exact 5-channel ``ConditionalUNet`` (27,020,481 trainable parameters,
``log_warp_time=False``, ``residual_t0_prediction=False``) with conditioning input

    x = [M * x_tau, M * T_t, M * t_tilde, 0, M]

where ``x_tau = M * (sqrt(alpha_bar_tau) * T0 + sqrt(1 - alpha_bar_tau) * eps)`` follows a
1000-step cosine noise schedule (Nichol & Dhariwal, 2021) and ``t_tilde`` is the log-warped
physical observation horizon. Trains with the exact same budget, optimizer, EMA, online
Variant B observation generator, and locked masked reconstruction loss as A1 / OURS, and
samples in 40 strided DDIM/DDPM steps (``eta = 0`` deterministic, ``eta = 1`` stochastic UQ).

Usage:
    python -m src.baselines.isotropic_ddpm --config configs/b2_isotropic_ddpm.yaml
    python -m src.baselines.isotropic_ddpm --config configs/b2_isotropic_ddpm.yaml --seeds 101
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from src.evaluation.metrics import masked_rmse
from src.models.unet import ConditionalUNet, count_parameters
from src.physics.fast_rollout import make_schedule, variant_b_per_sample
from src.physics.fvm_solver import precompute_quadrant_conductivities
from src.training.trainer import (
    load_h5_to_device,
    lr_factor,
    masked_rec_loss,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Conditioning & Cosine Schedule
# --------------------------------------------------------------------------------------
def log_warp_horizon(t: Tensor, t_max: float = 0.012, t_ref: float = 1e-4) -> Tensor:
    """Map physical horizon t in [0, t_max] to normalized [0, 1] log-warped scalar."""
    denom = math.log(1.0 + t_max / t_ref)
    return torch.log1p(torch.clamp(t.float(), min=0.0) / t_ref) / denom


def pack_isotropic_b2_input(
    x_tau: Tensor,
    T_t: Tensor,
    t_phys: Tensor,
    mask: Tensor,
    t_max: float = 0.012,
    t_ref: float = 1e-4,
) -> Tensor:
    """Pack canonical 5-channel B2 input [M*x_tau, M*T_t, M*t_tilde, 0, M]."""
    t_tilde = log_warp_horizon(t_phys, t_max=t_max, t_ref=t_ref).view(-1, 1, 1, 1)
    t_map = t_tilde.expand_as(mask) * mask
    zeros = torch.zeros_like(mask)
    return torch.cat([mask * x_tau, mask * T_t, t_map, zeros, mask], dim=1)


class CosineDDPMSchedule:
    """1000-step cosine alpha_bar schedule (Nichol & Dhariwal, 2021)."""

    def __init__(self, num_timesteps: int = 1000, s: float = 0.008, device: torch.device | str = "cpu") -> None:
        self.num_timesteps = int(num_timesteps)
        self.s = float(s)
        steps = torch.linspace(0, self.num_timesteps, self.num_timesteps + 1, dtype=torch.float64)
        f = torch.cos(((steps / self.num_timesteps) + self.s) / (1.0 + self.s) * (math.pi / 2.0)) ** 2
        alphas_cumprod = f / f[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = betas.clamp(min=1e-5, max=0.999)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas.float().to(device)
        self.alphas = alphas.float().to(device)
        self.alpha_bar = alpha_bar.float().to(device)
        self.sqrt_alpha_bar = self.alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - self.alpha_bar).sqrt()

    def to(self, device: torch.device | str) -> CosineDDPMSchedule:
        for attr in ("betas", "alphas", "alpha_bar", "sqrt_alpha_bar", "sqrt_one_minus_alpha_bar"):
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    def q_sample(self, x0: Tensor, tau: Tensor, mask: Tensor, noise: Tensor | None = None) -> Tensor:
        """Forward isotropic Gaussian corruption strictly inside M = 1."""
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self.sqrt_alpha_bar[tau].view(-1, 1, 1, 1)
        so = self.sqrt_one_minus_alpha_bar[tau].view(-1, 1, 1, 1)
        return (sa * x0 + so * noise) * mask


# --------------------------------------------------------------------------------------
# Model builder & 40-step DDIM/DDPM Reverse Sampler
# --------------------------------------------------------------------------------------
@dataclass
class B2Config:
    name: str = "b2_isotropic_ddpm"
    rec_type: str = "masked_l1"
    smooth_l1_beta: float = 0.05
    energy_loss_weight: float = 0.0
    steps: int = 100000
    batch_size: int = 64
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    warmup_steps: int = 2000
    min_lr_ratio: float = 0.0
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    unet_precision: str = "bf16"
    # model (identical architecture to A1 / OURS -> 27,020,481 params)
    in_channels: int = 5
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 4, 8)
    attention_resolutions: tuple[int, ...] = (16, 8)
    time_emb_dim: int = 256
    resolution: int = 64
    # isotropic DDPM
    num_timesteps: int = 1000
    sampling_steps: int = 40
    # physical observation simulator (identical to A1 / OURS)
    t_max: float = 0.012
    macro_steps: int = 40
    sigma: float = 0.02
    readout_sigma: float = 0.01
    cfl_safety: float = 0.5
    # data / io
    train_path: str = "data/train.h5"
    val_path: str = "data/val.h5"
    val_subset: int = 256
    out_root: str = "outputs"
    log_every: int = 100
    eval_every: int = 5000
    ckpt_every: int = 5000
    seeds: list[int] = field(default_factory=lambda: [101, 202, 303, 404, 505])


def build_b2_model(cfg: B2Config) -> ConditionalUNet:
    """Construct B2 ConditionalUNet with bit-exact parameter parity to A1 / OURS."""
    attn_lvls = tuple(
        i for i in range(len(cfg.channel_mults))
        if (cfg.resolution // (2**i)) in cfg.attention_resolutions
    )
    return ConditionalUNet(
        in_channels=cfg.in_channels,
        out_channels=1,
        base_channels=cfg.base_channels,
        channel_mults=tuple(cfg.channel_mults),
        attention_levels=attn_lvls,
        time_emb_dim=cfg.time_emb_dim,
        t_max=1.0,
        log_warp_time=False,
        residual_t0_prediction=False,
    )


def load_b2_config(path: str | Path, **overrides) -> B2Config:
    raw = yaml.safe_load(Path(path).read_text())
    exp = raw.get("experiment", {})
    mdl = raw.get("model", {})
    dif = raw.get("diffusion", {})
    lss = raw.get("loss", {})
    opt = raw.get("optimizer", {})
    cfg = B2Config(
        name=exp.get("name", Path(path).stem),
        seeds=list(exp.get("seeds", [101, 202, 303, 404, 505])),
        steps=int(exp.get("steps", 100000)),
        batch_size=int(exp.get("batch_size", 64)),
        in_channels=int(mdl.get("in_channels", 5)),
        base_channels=int(mdl.get("base_channels", 64)),
        channel_mults=tuple(mdl.get("channel_mults", (1, 2, 4, 8))),
        attention_resolutions=tuple(mdl.get("attention_resolutions", (16, 8))),
        time_emb_dim=int(mdl.get("time_emb_dim", 256)),
        num_timesteps=int(dif.get("num_timesteps", 1000)),
        sampling_steps=int(dif.get("sampling_steps", 40)),
        rec_type=str(lss.get("rec_type", "masked_l1")),
        energy_loss_weight=float(lss.get("energy_loss_weight", 0.0)),
        lr=float(opt.get("lr", 2.0e-4)),
        weight_decay=float(opt.get("weight_decay", 1.0e-4)),
        warmup_steps=int(opt.get("warmup_steps", 2000)),
        grad_clip_norm=float(opt.get("grad_clip_norm", 1.0)),
        ema_decay=float(opt.get("ema_decay", 0.999)),
        unet_precision=str(opt.get("unet_precision", "bf16")),
    )
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    if cfg.energy_loss_weight != 0.0:
        raise ValueError(f"energy_loss_weight must be 0.0, got {cfg.energy_loss_weight}")
    return cfg


@torch.no_grad()
def sample_b2(
    model: nn.Module,
    T_obs: Tensor,
    mask: Tensor,
    t_obs: Tensor,
    schedule: CosineDDPMSchedule,
    sampling_steps: int = 40,
    eta: float = 1.0,
    num_samples: int = 1,
    t_max: float = 0.012,
    amp: bool = True,
    clip_x0: tuple[float, float] | None = (-0.2, 1.5),
) -> Tensor:
    """Strided DDIM/DDPM reverse sampler for B2; returns (K, B, 1, H, W) strictly masked on M=1."""
    B = T_obs.shape[0]
    K = int(num_samples)
    dev = T_obs.device
    rep = lambda z: z.repeat(K, *([1] * (z.ndim - 1)))  # noqa: E731
    T_t = rep(T_obs.float() * mask)
    m = rep(mask.float())
    t_p = rep(t_obs.float())
    T_tot = schedule.num_timesteps

    # Descending strided indices from T_tot - 1 down to 0
    ts = torch.linspace(T_tot - 1, 0, steps=sampling_steps, device=dev).round().long()
    x = torch.randn_like(T_t) * m

    for i in range(len(ts)):
        tau_i = ts[i]
        tau_vec = torch.full((B * K,), float(tau_i.item()) / float(T_tot - 1), device=dev)
        inp = pack_isotropic_b2_input(x, T_t, t_p, m, t_max=t_max)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=amp and dev.type == "cuda"):
            x0_hat = model(inp, tau_vec)
        x0_hat = x0_hat.float() * m
        if clip_x0 is not None:
            x0_hat = x0_hat.clamp(clip_x0[0], clip_x0[1]) * m

        if i == len(ts) - 1:
            x = x0_hat
            break

        tau_prev = ts[i + 1]
        ab_t = schedule.alpha_bar[tau_i]
        ab_prev = schedule.alpha_bar[tau_prev]
        eps_hat = ((x - ab_t.sqrt() * x0_hat) / (1.0 - ab_t).sqrt().clamp(min=1e-6)) * m

        sigma_t = eta * torch.sqrt(
            ((1.0 - ab_prev) / (1.0 - ab_t).clamp(min=1e-6))
            * (1.0 - ab_t / ab_prev.clamp(min=1e-6)).clamp(min=0.0)
        )
        dir_xt = torch.sqrt((1.0 - ab_prev - sigma_t**2).clamp(min=0.0)) * eps_hat
        noise = torch.randn_like(x) * m if eta > 0.0 else 0.0
        x = (ab_prev.sqrt() * x0_hat + dir_xt + sigma_t * noise) * m
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"Non-finite state in B2 sampler at step {i}")

    return x.view(K, B, *x.shape[1:])


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------
class B2Trainer:
    def __init__(self, cfg: B2Config, seed: int, device: torch.device, data: dict, val: dict | None = None) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device
        _seed_everything(self.seed)

        self.model = build_b2_model(cfg).to(device)
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.schedule = CosineDDPMSchedule(cfg.num_timesteps, device=device)

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.data = data
        self.val = val
        self.n_train = int(data["T0"].shape[0])
        self.t_sched = torch.tensor(make_schedule(cfg.t_max, cfg.macro_steps)[1:], dtype=torch.float32, device=device)
        self.use_amp = device.type == "cuda" and cfg.unet_precision == "bf16"

        self.run_dir = Path(cfg.out_root) / cfg.name / f"seed{self.seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(
            json.dumps({**asdict(cfg), "seed": self.seed, "params": count_parameters(self.model)}, indent=2)
        )
        self.csv_path = self.run_dir / "metrics.csv"
        self.step = 0
        self.best_val = math.inf

    def _sample_batch(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        idx = torch.randint(0, self.n_train, (self.cfg.batch_size,), device=self.device)
        mask, T0 = self.data["mask"][idx], self.data["T0"][idx]
        kxx, kxy, kyy = self.data["k_xx"][idx], self.data["k_xy"][idx], self.data["k_yy"][idx]
        t_phys = self.t_sched[torch.randint(0, len(self.t_sched), (self.cfg.batch_size,), device=self.device)]
        qk = precompute_quadrant_conductivities(kxx, kxy, kyy, mask)
        T_t = variant_b_per_sample(
            T0, kxx, kxy, kyy, mask, t_phys,
            sigma=self.cfg.sigma, readout_sigma=self.cfg.readout_sigma,
            cfl_safety=self.cfg.cfl_safety, qk=qk, tag="b2_obs",
        )
        return T0, T_t, mask, t_phys

    def train_step(self) -> dict[str, float]:
        self.model.train()
        lr = self.cfg.lr * lr_factor(self.step, self.cfg.warmup_steps, self.cfg.steps, self.cfg.min_lr_ratio)
        for pg in self.opt.param_groups:
            pg["lr"] = lr

        T0, T_t, mask, t_phys = self._sample_batch()
        tau = torch.randint(0, self.cfg.num_timesteps, (T0.shape[0],), device=self.device)
        x_tau = self.schedule.q_sample(T0, tau, mask)
        tau_norm = tau.float() / float(self.cfg.num_timesteps - 1)
        inp = pack_isotropic_b2_input(x_tau, T_t, t_phys, mask, t_max=self.cfg.t_max)

        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            x0_hat = self.model(inp, tau_norm)
        x0_hat_f = x0_hat.float() * mask
        loss = masked_rec_loss(x0_hat_f, T0, mask, self.cfg.rec_type, self.cfg.smooth_l1_beta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite B2 loss at step {self.step}: {loss.item()}")
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm))
        self.opt.step()

        with torch.no_grad():
            d = self.cfg.ema_decay
            for pe, pm in zip(self.ema.parameters(), self.model.parameters(), strict=True):
                pe.mul_(d).add_(pm, alpha=1.0 - d)
            train_rmse = float(masked_rmse(x0_hat_f.detach(), T0, mask).mean())

        self.step += 1
        return {"loss": float(loss.item()), "train_rmse": train_rmse, "grad_norm": gn, "lr": lr}

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val is None:
            return {}
        v = self.val
        n = int(v["T0"].shape[0])
        rmses = []
        bs = min(64, n)
        for i in range(0, n, bs):
            sl = slice(i, min(n, i + bs))
            pred = sample_b2(
                self.ema, v["T_t"][sl], v["mask"][sl], v["t"][sl],
                self.schedule, sampling_steps=self.cfg.sampling_steps,
                eta=0.0, num_samples=1, t_max=self.cfg.t_max, amp=self.use_amp,
            )[0]
            rmses.append(masked_rmse(pred, v["T0"][sl], v["mask"][sl]).cpu())
        r = torch.cat(rmses)
        out = {"val_rmse": float(r.mean())}
        if "is_sharp" in v:
            s = v["is_sharp"].cpu()
            if s.any():
                out["val_rmse_sharp"] = float(r[s].mean())
            if (~s).any():
                out["val_rmse_smooth"] = float(r[~s].mean())
        return out

    def save(self, name: str) -> Path:
        path = self.run_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save({
            "step": self.step,
            "best_val": self.best_val,
            "seed": self.seed,
            "config": asdict(self.cfg),
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "rng": {
                "py": random.getstate(),
                "np": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            },
        }, tmp)
        tmp.replace(path)
        return path

    def load(self, path: Path) -> None:
        sd = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(sd["model"])
        self.ema.load_state_dict(sd["ema"])
        self.opt.load_state_dict(sd["opt"])
        self.step = int(sd["step"])
        self.best_val = float(sd.get("best_val", math.inf))
        rng = sd.get("rng")
        if rng:
            random.setstate(rng["py"])
            np.random.set_state(rng["np"])
            torch.set_rng_state(rng["torch"].cpu())
            if self.device.type == "cuda" and rng.get("cuda") is not None:
                torch.cuda.set_rng_state(rng["cuda"].cpu())

    def fit(self, resume: bool = True) -> dict[str, float]:
        latest = self.run_dir / "latest.pt"
        if resume and latest.exists():
            self.load(latest)
            print(f"[B2 resume] {self.run_dir} at step {self.step}", flush=True)

        cols = ["step", "loss", "train_rmse", "grad_norm", "lr", "sec_per_step",
                "val_rmse", "val_rmse_sharp", "val_rmse_smooth"]
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.writer(f).writerow(cols)

        t0 = time.perf_counter()
        n_since = 0
        while self.step < self.cfg.steps:
            row = self.train_step()
            n_since += 1
            if self.step % self.cfg.log_every == 0 or self.step == self.cfg.steps:
                dt = (time.perf_counter() - t0) / max(n_since, 1)
                row["sec_per_step"] = dt
                t0, n_since = time.perf_counter(), 0
                if self.step % self.cfg.eval_every == 0 or self.step == self.cfg.steps:
                    ev = self.evaluate()
                    row.update(ev)
                    if ev.get("val_rmse", math.inf) < self.best_val:
                        self.best_val = ev["val_rmse"]
                        self.save("best.pt")
                with self.csv_path.open("a", newline="") as f:
                    csv.writer(f).writerow([self.step] + [row.get(c, "") for c in cols[1:]])
                msg = " ".join(f"{k}={v:.4g}" for k, v in row.items())
                print(f"[B2 {self.step:6d}] {msg}", flush=True)
            if self.step % self.cfg.ckpt_every == 0 or self.step == self.cfg.steps:
                self.save("latest.pt")

        final = {"step": self.step, "best_val_rmse": self.best_val, **self.evaluate()}
        (self.run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2))
        return final


def main() -> None:
    ap = argparse.ArgumentParser(description="Baseline B2: Parameter-matched Isotropic DDPM trainer")
    ap.add_argument("--config", default="configs/b2_isotropic_ddpm.yaml")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    cfg = load_b2_config(
        args.config, steps=args.steps, batch_size=args.batch_size,
        out_root=args.out_root, name=args.name,
    )
    seeds = args.seeds or cfg.seeds
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = load_h5_to_device(cfg.train_path, device)
    val = load_h5_to_device(cfg.val_path, device, n=cfg.val_subset, with_obs=True)
    results = {}
    for seed in seeds:
        tr = B2Trainer(copy.deepcopy(cfg), seed, device, data=data, val=val)
        results[f"b2/seed{seed}"] = tr.fit(resume=not args.no_resume)
        del tr
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
