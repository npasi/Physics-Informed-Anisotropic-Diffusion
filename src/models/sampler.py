"""Iterative Cold-Diffusion + Variant B stochastic reverse sampler (BLUEPRINT Sec. 5).

From the observation T^(s) = T_obs at horizon t_obs, iterate over the quadratic schedule
t_j = t_max (j/S)^2 restricted to t_j < t_obs:

    x0_j    = f_theta(T^(j), t_j)
    T^(j-1) = T^(j) - F^{t_j}(x0_j) + F^{t_{j-1}}(x0_j)
              + gamma_rev * sigma * sqrt(t_j - t_{j-1}) * D^T K^{1/2} Z_j      (t_{j-1} > 0)

and return x0 predicted at the last positive horizon. Per-sample observation horizons are
supported: shorter chains are front-padded with exact no-op steps (t_j == t_{j-1}).
F^{t_j}(x0) is evaluated via the semigroup as F^{t_j - t_{j-1}}(F^{t_{j-1}}(x0)).
K-member UQ ensembles are sampled in one batched pass (B * K).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.unet import pack_anisotropic_input
from src.physics.fast_rollout import fvm_forward_per_sample, make_schedule
from src.physics.fvm_solver import precompute_quadrant_conductivities
from src.physics.stochastic_spde import (
    precompute_quadrant_sqrt,
    sample_conservative_stochastic_increment,
)


@torch.no_grad()
def predict_x0(
    model: nn.Module, T_cur: Tensor, k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor,
    t: Tensor, amp: bool = True,
) -> Tensor:
    x = pack_anisotropic_input(T_cur, k_xx, k_xy, k_yy, mask)
    with torch.autocast(device_type=T_cur.device.type, dtype=torch.bfloat16,
                        enabled=amp and T_cur.device.type == "cuda"):
        out = model(x, t)
    return out.float() * mask


def build_reverse_times(t_obs: Tensor, t_max: float, macro_steps: int) -> Tensor:
    """Per-sample descending time chains, front-padded with t_obs: shape (J + 1, B).

    Row 0 is t_obs; the last row is 0. Each column is t_obs, ..., t_obs, t_j (< t_obs), ..., 0.
    """
    sched = torch.tensor(make_schedule(t_max, macro_steps), dtype=torch.float64)
    chains = []
    for tb in t_obs.detach().double().cpu().tolist():
        below = [float(s) for s in sched.flip(0) if s < tb - 1e-9]  # descending, ends with 0
        chains.append([tb] + below)
    J = max(len(c) for c in chains)
    padded = [[c[0]] * (J - len(c)) + c for c in chains]
    return torch.tensor(padded, dtype=torch.float64).T.to(t_obs.device)


@torch.no_grad()
def reverse_sample(
    model: nn.Module,
    T_obs: Tensor,
    k_xx: Tensor,
    k_xy: Tensor,
    k_yy: Tensor,
    mask: Tensor,
    t_obs: Tensor,
    t_max: float = 0.012,
    macro_steps: int = 40,
    sigma: float = 0.02,
    gamma_rev: float = 1.0,
    num_samples: int = 1,
    cfl_safety: float = 0.5,
    amp: bool = True,
) -> Tensor:
    """Run the stochastic reverse sampler; returns samples of shape (K, B, 1, H, W)."""
    B = T_obs.shape[0]
    K = int(num_samples)
    rep = lambda z: z.repeat(K, *([1] * (z.ndim - 1)))  # noqa: E731
    T_cur = rep(T_obs.float() * mask)
    kxx, kxy, kyy, m = rep(k_xx.float()), rep(k_xy.float()), rep(k_yy.float()), rep(mask.float())
    times = build_reverse_times(rep(t_obs.float()), t_max, macro_steps)

    qk = precompute_quadrant_conductivities(kxx, kxy, kyy, m)
    qs = precompute_quadrant_sqrt(qk) if (gamma_rev > 0.0 and sigma > 0.0) else None

    x0 = T_cur
    n_iter = times.shape[0] - 1
    for j in range(n_iter):
        t_cur = times[j]
        t_nxt = times[j + 1]
        active = t_cur > t_nxt
        if not bool(active.any()):
            continue
        x0 = predict_x0(model, T_cur, kxx, kxy, kyy, m, t_cur.float(), amp=amp)
        y_nxt = fvm_forward_per_sample(
            x0, kxx, kxy, kyy, m, t_nxt.float(), cfl_safety=cfl_safety, qk=qk, tag="rev"
        )
        y_cur = fvm_forward_per_sample(
            y_nxt, kxx, kxy, kyy, m, (t_cur - t_nxt).float(), cfl_safety=cfl_safety, qk=qk,
            tag="rev",
        )
        T_new = T_cur - y_cur + y_nxt
        if qs is not None:
            dt = (t_cur - t_nxt).clamp(min=0.0)
            scale = (gamma_rev * sigma * dt.sqrt() * (t_nxt > 0)).float().view(-1, 1, 1, 1)
            T_new = T_new + scale * sample_conservative_stochastic_increment(qs, 1.0, 1.0)
        a = active.view(-1, 1, 1, 1)
        T_cur = torch.where(a, T_new * m, T_cur)
        if not torch.isfinite(T_cur).all():
            raise FloatingPointError(f"Non-finite state in reverse sampler at iteration {j}")

    return x0.view(K, B, *x0.shape[1:])
