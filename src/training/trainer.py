"""Unified trainer for the anisotropic Variant B reverse model (A1 / OURS / Phase 2 pilot).

- CUDA bf16 autocast for the U-Net, fp32 FVM physics.
- AdamW + linear warmup + cosine decay, grad-clip, EMA.
- Strictly 2-term masked loss  L_rec(M T0_hat, M T0) + lambda_pde(step) * L_pde,
  with ``energy_loss_weight == 0.0`` enforced (no energy-conservation penalty).
- Online GPU Variant B observations with per-sample horizons t ~ t_max (s/S)^2, s ~ U{1..S}.
- CSV logging (+ optional TensorBoard / W&B), latest/best checkpoints, resume, multi-seed runner.

Usage:
    python -m src.training.trainer --config configs/pilot_l1_vs_l2.yaml            # all seeds x losses
    python -m src.training.trainer --config configs/pilot_l1_vs_l2.yaml --rec-type masked_l1 --seeds 101
    python -m src.training.trainer --config configs/ours_piad.yaml --rec-type masked_l2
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

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn

from src.evaluation.metrics import masked_rmse
from src.models.unet import ConditionalUNet, count_parameters, pack_anisotropic_input
from src.physics.fast_rollout import fvm_forward_per_sample, variant_b_per_sample
from src.physics.fvm_solver import precompute_quadrant_conductivities

REC_TYPES = ("masked_l1", "masked_l2", "masked_smooth_l1")
FIELDS = ("mask", "k_xx", "k_xy", "k_yy", "T0")


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    name: str = "run"
    rec_type: str = "masked_l2"
    smooth_l1_beta: float = 0.05
    lambda_pde: float = 0.0
    lambda_pde_warmup_steps: int = 0
    energy_loss_weight: float = 0.0
    steps: int = 15000
    batch_size: int = 64
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.0
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    unet_precision: str = "bf16"
    # model
    in_channels: int = 5
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 4, 8)
    attention_resolutions: tuple[int, ...] = (16, 8)
    time_emb_dim: int = 256
    residual_t0_prediction: bool = True
    resolution: int = 64
    # diffusion
    t_max: float = 0.012
    macro_steps: int = 40
    sigma: float = 0.02
    readout_sigma: float = 0.01
    cfl_safety: float = 0.5
    # data / io
    train_path: str = "data/train.h5"
    val_path: str = "data/val.h5"
    val_subset: int = 512
    out_root: str = "outputs"
    log_every: int = 50
    eval_every: int = 1000
    ckpt_every: int = 1000
    tensorboard: bool = False
    wandb: bool = False
    seeds: list[int] = field(default_factory=lambda: [101])
    rec_candidates: list[str] = field(default_factory=list)

    def attention_levels(self) -> tuple[int, ...]:
        return tuple(
            lvl for lvl in range(len(self.channel_mults))
            if (self.resolution // (2**lvl)) in self.attention_resolutions
        )

    def validate(self) -> None:
        if self.energy_loss_weight != 0.0:
            raise ValueError("energy_loss_weight must be exactly 0.0 (strict 2-term loss).")
        if self.rec_type not in REC_TYPES:
            raise ValueError(f"rec_type '{self.rec_type}' not in {REC_TYPES}")
        if self.lambda_pde < 0:
            raise ValueError("lambda_pde must be >= 0")


def load_config(path: str | Path, **overrides) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text())
    exp = raw.get("experiment", {})
    mdl = raw.get("model", {})
    dif = raw.get("diffusion", {})
    loss = raw.get("loss", {})
    opt = raw.get("optimizer", {})
    if dif.get("type", "variant_b_anisotropic_spde") != "variant_b_anisotropic_spde":
        raise NotImplementedError(
            f"Diffusion type '{dif.get('type')}' is not handled by this trainer "
            "(isotropic B2 lands in Phase 3)."
        )
    cfg = TrainConfig(
        name=exp.get("name", Path(path).stem),
        seeds=list(exp.get("seeds", [101])),
        steps=int(exp.get("steps", 15000)),
        batch_size=int(exp.get("batch_size", 64)),
        in_channels=int(mdl.get("in_channels", 5)),
        base_channels=int(mdl.get("base_channels", 64)),
        channel_mults=tuple(mdl.get("channel_mults", (1, 2, 4, 8))),
        attention_resolutions=tuple(mdl.get("attention_resolutions", (16, 8))),
        time_emb_dim=int(mdl.get("time_emb_dim", 256)),
        residual_t0_prediction=bool(mdl.get("residual_t0_prediction", True)),
        t_max=float(dif.get("t_max", 0.012)),
        macro_steps=int(dif.get("macro_steps", 40)),
        sigma=float(dif.get("variant_b_sigma", 0.02)),
        readout_sigma=float(dif.get("readout_noise_sigma", 0.01)),
        lambda_pde=float(loss.get("lambda_pde", raw.get("lambda_pde", 0.0))),
        lambda_pde_warmup_steps=int(loss.get("lambda_pde_warmup_steps", 0)),
        energy_loss_weight=float(loss.get("energy_loss_weight", raw.get("energy_loss_weight", 0.0))),
        lr=float(opt.get("lr", 2e-4)),
        weight_decay=float(opt.get("weight_decay", 1e-4)),
        warmup_steps=int(opt.get("warmup_steps", 1000)),
        grad_clip_norm=float(opt.get("grad_clip_norm", 1.0)),
        ema_decay=float(opt.get("ema_decay", 0.999)),
        unet_precision=str(opt.get("unet_precision", "bf16")),
        rec_candidates=list(raw.get("loss_candidates", [])),
    )
    rec = loss.get("rec_type")
    if rec and rec != "locked_from_phase2_pilot":
        cfg.rec_type = rec
    elif cfg.rec_candidates:
        cfg.rec_type = cfg.rec_candidates[0]
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    if rec == "locked_from_phase2_pilot" and "rec_type" not in {
        k for k, v in overrides.items() if v is not None
    }:
        raise ValueError(
            f"{path}: loss.rec_type is not locked yet; pass --rec-type or run the Phase 2 pilot."
        )
    return cfg


def build_model(cfg: TrainConfig) -> ConditionalUNet:
    return ConditionalUNet(
        in_channels=cfg.in_channels,
        base_channels=cfg.base_channels,
        channel_mults=cfg.channel_mults,
        attention_levels=cfg.attention_levels(),
        time_emb_dim=cfg.time_emb_dim,
        t_max=cfg.t_max,
        residual_t0_prediction=cfg.residual_t0_prediction,
    )


# --------------------------------------------------------------------------------------
# Loss, schedules, EMA
# --------------------------------------------------------------------------------------
def masked_rec_loss(
    pred: Tensor, target: Tensor, mask: Tensor, rec_type: str, beta: float = 0.05
) -> Tensor:
    """Masked reconstruction loss normalized by the number of active pixels N_M."""
    n_m = mask.sum().clamp(min=1.0)
    d = (pred - target) * mask
    if rec_type == "masked_l1":
        return d.abs().sum() / n_m
    if rec_type == "masked_l2":
        return d.pow(2).sum() / n_m
    if rec_type == "masked_smooth_l1":
        return (F.smooth_l1_loss(d, torch.zeros_like(d), beta=beta, reduction="none") * mask).sum() / n_m
    raise ValueError(rec_type)


def pde_residual_loss(
    x0_hat: Tensor, T_t: Tensor, k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor,
    t: Tensor, cfl_safety: float = 0.5, qk=None,
) -> Tensor:
    """(1 / N_M) || M (F^t(x0_hat) - T_t) ||^2 with exact self-adjoint FVM backward (fp32)."""
    Ft = fvm_forward_per_sample(
        x0_hat.float(), k_xx, k_xy, k_yy, mask, t, cfl_safety=cfl_safety, qk=qk, tag="pde"
    )
    n_m = mask.sum().clamp(min=1.0)
    return ((Ft - T_t) * mask).pow(2).sum() / n_m


def lr_factor(step: int, warmup: int, total: int, min_ratio: float = 0.0) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def lambda_pde_at(step: int, lam: float, warmup: int) -> float:
    if lam == 0.0:
        return 0.0
    if warmup <= 0:
        return lam
    return lam * min(1.0, float(step) / float(warmup))


@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    ep = [p for p in ema.parameters()]
    mp = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(ep, mp, 1.0 - decay)
    for be, bm in zip(ema.buffers(), model.buffers(), strict=True):
        be.copy_(bm)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_h5_to_device(path: str | Path, device: torch.device, n: int | None = None,
                      with_obs: bool = False) -> dict[str, Tensor]:
    keys = list(FIELDS) + (["T_t"] if with_obs else [])
    out: dict[str, Tensor] = {}
    with h5py.File(path, "r") as f:
        total = f["T0"].shape[0]
        sl = slice(0, min(n, total) if n else total)
        for k in keys:
            out[k] = torch.from_numpy(np.asarray(f[k][sl], dtype=np.float32)).unsqueeze(1).to(device)
        if with_obs:
            out["t"] = torch.from_numpy(np.asarray(f["t"][sl], dtype=np.float32)).to(device)
        if "source_category" in f:
            cats = [c.decode() if isinstance(c, bytes) else str(c) for c in f["source_category"][sl]]
            out["is_sharp"] = torch.tensor([c == "sharp_defect" for c in cats], device=device)
    return out


def sample_horizons(B: int, t_max: float, S: int, device, generator=None) -> Tensor:
    s = torch.randint(1, S + 1, (B,), device=device, generator=generator).double()
    return (t_max * (s / S) ** 2).float()


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: TrainConfig, seed: int, device: torch.device,
                 run_dir: Path | None = None, data: dict[str, Tensor] | None = None,
                 val: dict[str, Tensor] | None = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.seed = seed
        self.device = device
        self.run_dir = run_dir or Path(cfg.out_root) / cfg.name / cfg.rec_type / f"seed{seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._seed_all(seed)

        self.data = data if data is not None else load_h5_to_device(cfg.train_path, device)
        self.n_train = self.data["T0"].shape[0]
        self.val = val
        if self.val is None and cfg.val_path and Path(cfg.val_path).exists() and cfg.val_subset > 0:
            self.val = load_h5_to_device(cfg.val_path, device, n=cfg.val_subset, with_obs=True)

        self.model = build_model(cfg).to(device)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
            fused=device.type == "cuda",
        )
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, cfg.warmup_steps, cfg.steps, cfg.min_lr_ratio)
        )
        self.amp = cfg.unet_precision == "bf16" and device.type == "cuda"
        self.step = 0
        self.best_val = float("inf")
        self.n_nonfinite = 0
        self._tb = None
        self._wandb = None

    def _seed_all(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # ---- one optimization step ------------------------------------------------------
    def make_batch(self) -> dict[str, Tensor]:
        cfg = self.cfg
        idx = torch.randint(0, self.n_train, (cfg.batch_size,), device=self.device)
        b = {k: self.data[k][idx] for k in FIELDS}
        t = sample_horizons(cfg.batch_size, cfg.t_max, cfg.macro_steps, self.device)
        b["qk"] = precompute_quadrant_conductivities(b["k_xx"], b["k_xy"], b["k_yy"], b["mask"])
        b["T_t"] = variant_b_per_sample(
            b["T0"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"], t, sigma=cfg.sigma,
            readout_sigma=cfg.readout_sigma, cfl_safety=cfg.cfl_safety, qk=b["qk"], tag="train",
        )
        b["t"] = t
        return b

    def compute_loss(self, b: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        cfg = self.cfg
        x = pack_anisotropic_input(b["T_t"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"])
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            pred = self.model(x, b["t"])
        pred = pred.float()
        rec = masked_rec_loss(pred, b["T0"], b["mask"], cfg.rec_type, cfg.smooth_l1_beta)
        lam = lambda_pde_at(self.step, cfg.lambda_pde, cfg.lambda_pde_warmup_steps)
        total = rec
        pde_val = float("nan")
        if cfg.lambda_pde > 0.0:
            pde = pde_residual_loss(pred, b["T_t"], b["k_xx"], b["k_xy"], b["k_yy"], b["mask"],
                                    b["t"], cfg.cfl_safety, qk=b.get("qk"))
            total = rec + lam * pde
            pde_val = float(pde.detach())
        with torch.no_grad():
            rmse = float(masked_rmse(pred, b["T0"], b["mask"]).mean())
        return total, {"loss": float(total.detach()), "rec": float(rec.detach()),
                       "pde": pde_val, "lambda_pde": lam, "train_rmse": rmse}

    def train_step(self) -> dict[str, float]:
        b = self.make_batch()
        self.model.train()
        loss, stats = self.compute_loss(b)
        self.opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            self.n_nonfinite += 1
            if self.n_nonfinite > 20:
                raise FloatingPointError("Too many non-finite losses; aborting run.")
            stats["skipped"] = 1.0
            self.step += 1
            self.sched.step()
            return stats
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        if not torch.isfinite(gn):
            self.n_nonfinite += 1
            self.opt.zero_grad(set_to_none=True)
        else:
            self.opt.step()
        self.sched.step()
        ema_update(self.ema, self.model, self.cfg.ema_decay)
        self.step += 1
        stats["grad_norm"] = float(gn)
        stats["lr"] = self.opt.param_groups[0]["lr"]
        return stats

    # ---- validation -------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, model: nn.Module | None = None, chunk: int = 256) -> dict[str, float]:
        if self.val is None:
            return {}
        model = model or self.ema
        model.eval()
        v = self.val
        rmses = []
        for i in range(0, v["T0"].shape[0], chunk):
            sl = slice(i, i + chunk)
            x = pack_anisotropic_input(v["T_t"][sl], v["k_xx"][sl], v["k_xy"][sl], v["k_yy"][sl],
                                       v["mask"][sl])
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                p = model(x, v["t"][sl]).float()
            rmses.append(masked_rmse(p, v["T0"][sl], v["mask"][sl]))
        r = torch.cat(rmses)
        out = {"val_rmse": float(r.mean())}
        if "is_sharp" in v:
            s = v["is_sharp"]
            out["val_rmse_sharp"] = float(r[s].mean())
            out["val_rmse_smooth"] = float(r[~s].mean())
        return out

    # ---- checkpointing ---------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "step": self.step,
            "best_val": self.best_val,
            "seed": self.seed,
            "config": asdict(self.cfg),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def save(self, name: str) -> Path:
        path = self.run_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)
        return path

    def load(self, path: str | Path) -> None:
        sd = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(sd["model"])
        self.ema.load_state_dict(sd["ema"])
        self.opt.load_state_dict(sd["opt"])
        self.sched.load_state_dict(sd["sched"])
        self.step = int(sd["step"])
        self.best_val = float(sd.get("best_val", float("inf")))
        torch.set_rng_state(sd["rng_cpu"].cpu())
        if sd.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in sd["rng_cuda"]])

    # ---- logging ---------------------------------------------------------------------
    def _log(self, row: dict) -> None:
        path = self.run_dir / "train_log.csv"
        cols = ["step", "loss", "rec", "pde", "lambda_pde", "train_rmse", "grad_norm", "lr",
                "sec_per_step", "val_rmse", "val_rmse_sharp", "val_rmse_smooth"]
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in cols})
        if self._tb is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and k != "step" and not math.isnan(v):
                    self._tb.add_scalar(k, v, row["step"])
        if self._wandb is not None:
            self._wandb.log(row, step=row["step"])

    def _init_loggers(self) -> None:
        if self.cfg.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self._tb = SummaryWriter(str(self.run_dir / "tb"))
        if self.cfg.wandb:
            import wandb
            self._wandb = wandb.init(project="piad-ihcp", name=f"{self.cfg.name}-{self.cfg.rec_type}-s{self.seed}",
                                     config=asdict(self.cfg), dir=str(self.run_dir))

    # ---- main loop -------------------------------------------------------------------
    def fit(self, resume: bool = True) -> dict:
        cfg = self.cfg
        latest = self.run_dir / "latest.pt"
        if resume and latest.exists():
            self.load(latest)
            print(f"[resume] {latest} at step {self.step}", flush=True)
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self._init_loggers()
        print(f"[train] {cfg.name}/{cfg.rec_type}/seed{self.seed} params={count_parameters(self.model):,} "
              f"steps={cfg.steps} lambda_pde={cfg.lambda_pde}", flush=True)
        t_last = time.time()
        acc: dict[str, list[float]] = {}
        while self.step < cfg.steps:
            stats = self.train_step()
            for k, v in stats.items():
                acc.setdefault(k, []).append(v)
            if self.step % cfg.log_every == 0 or self.step == cfg.steps:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                row = {k: float(np.nanmean(v)) if not all(math.isnan(x) for x in v) else float("nan")
                       for k, v in acc.items()}
                row["step"] = self.step
                row["sec_per_step"] = (now - t_last) / len(acc["loss"])
                t_last = now
                acc = {}
                if self.step % cfg.eval_every == 0 or self.step == cfg.steps:
                    row.update(self.evaluate())
                    if row.get("val_rmse", float("inf")) < self.best_val:
                        self.best_val = row["val_rmse"]
                        self.save("best.pt")
                self._log(row)
                msg = " ".join(f"{k}={v:.4g}" for k, v in row.items() if k != "step" and isinstance(v, float))
                print(f"[{self.step:6d}] {msg}", flush=True)
            if self.step % cfg.ckpt_every == 0 or self.step == cfg.steps:
                self.save("latest.pt")
        final = {"step": self.step, "best_val_rmse": self.best_val, **self.evaluate()}
        (self.run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2))
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:
            self._wandb.finish()
        return final


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified PIAD trainer / multi-seed runner")
    ap.add_argument("--config", required=True)
    ap.add_argument("--rec-type", nargs="*", default=None,
                    help="One or more reconstruction losses (default: config's loss_candidates / rec_type)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lambda-pde", type=float, default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tensorboard", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    rec_list = args.rec_type
    base = load_config(args.config, rec_type=rec_list[0] if rec_list else None, steps=args.steps,
                       batch_size=args.batch_size, lambda_pde=args.lambda_pde,
                       out_root=args.out_root, name=args.name)
    if not rec_list:
        rec_list = base.rec_candidates or [base.rec_type]
    seeds = args.seeds or base.seeds
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = load_h5_to_device(base.train_path, device)
    val = load_h5_to_device(base.val_path, device, n=base.val_subset, with_obs=True)
    results = {}
    for rec in rec_list:
        for seed in seeds:
            cfg = copy.deepcopy(base)
            cfg.rec_type = rec
            cfg.tensorboard, cfg.wandb = args.tensorboard, args.wandb
            tr = Trainer(cfg, seed, device, data=data, val=val)
            results[f"{rec}/seed{seed}"] = tr.fit(resume=not args.no_resume)
            del tr
            torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
