"""Launch-overhead-free batched FVM / Variant B rollouts with per-sample horizons.

The reference rollouts in ``fvm_solver.py`` / ``stochastic_spde.py`` use one scalar ``dt``
for the whole batch and issue ~80 tiny CUDA kernels per micro-step, which makes them
kernel-launch bound at N = 64 (hundreds of micro-steps per call). This module provides:

- Per-sample horizons: every sample b advances exactly ``n_steps`` explicit Euler steps
  with its own ``dt_b = t_b / n_steps``, where ``n_steps = max_b ceil(t_b / dt_cfl_b)``.
  Hence ``dt_b <= dt_cfl_b`` for every sample (same CFL guarantee: eig(I + dt_b L_b) in [0, 1]),
  and a batch with heterogeneous ``t`` costs one rollout instead of one per distinct ``t``.
- CUDA Graph replay of fixed-size chunks of micro-steps (static buffers, graph-safe RNG on
  the default CUDA generator), removing per-kernel launch overhead. CPU / non-CUDA devices
  transparently fall back to an eager loop with identical math.
- ``fvm_forward_per_sample``: deterministic F^{t_b}(T0) with the exact O(1)-VRAM self-adjoint
  backward (A_b = I + dt_b L_b is symmetric, so (A_b^n)^T g = A_b^n (M g)).

All physics runs in float32 (or float64 if the inputs are float64).
"""

from __future__ import annotations

import math
from dataclasses import fields

import torch
from torch import Tensor

from src.physics.fvm_solver import (
    QuadrantConductivities,
    _ensure_4d,
    apply_fvm_operator,
    max_eigenvalue_k,
    precompute_quadrant_conductivities,
)
from src.physics.stochastic_spde import (
    QuadrantSqrtConductivities,
    precompute_quadrant_sqrt,
    sample_conservative_stochastic_increment,
)

_QK_KEYS = ("ax_e", "ax_w", "by_n", "by_s", "c_ne", "c_nw", "c_se", "c_sw", "mask")
_QS_KEYS = tuple(f.name for f in fields(QuadrantSqrtConductivities) if f.name not in ("h",))


def per_sample_cfl_dt(
    k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor, cfl_safety: float = 0.5,
    domain_length: float = 1.0,
) -> Tensor:
    """Per-sample CFL step dt_b = cfl_safety * h^2 / (4 * k_max,b), shape (B,)."""
    if not (0.0 < cfl_safety < 1.0):
        raise ValueError(f"cfl_safety must lie in (0, 1), got {cfl_safety}")
    h = domain_length / _ensure_4d(k_xx).shape[-1]
    k_max = max_eigenvalue_k(k_xx, k_xy, k_yy, mask)
    if bool((k_max <= 0.0).any()):
        raise ValueError("Maximum conductivity inside solid mask must be strictly positive.")
    return cfl_safety * (h * h) / (4.0 * k_max)


def plan_per_sample_steps(t: Tensor, dt_cfl: Tensor) -> tuple[int, Tensor]:
    """Common step count n = max_b ceil(t_b / dt_cfl_b) and per-sample dt_b = t_b / n."""
    t64 = t.detach().to(torch.float64)
    ratio = t64 / dt_cfl.detach().to(torch.float64)
    n_steps = int(torch.ceil(ratio.max()).item()) if t64.numel() > 0 else 0
    n_steps = max(n_steps, 1) if bool((t64 > 0).any()) else 0
    if n_steps == 0:
        return 0, torch.zeros_like(t64)
    return n_steps, t64 / float(n_steps)


class _Rollout:
    """Static-buffer rollout engine; one instance per (shape, dtype, device, stochastic)."""

    def __init__(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device,
        stochastic: bool, chunk: int = 16,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.stochastic = stochastic
        self.chunk = chunk
        B = shape[0]
        z = lambda: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        self.state = z()
        self.qk_buf = {k: z() for k in _QK_KEYS}
        self.qs_buf = {k: z() for k in _QS_KEYS} if stochastic else {}
        self.dt = torch.zeros((B, 1, 1, 1), dtype=dtype, device=device)
        self.noise_scale = torch.zeros((B, 1, 1, 1), dtype=dtype, device=device)
        self.h = 1.0
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.use_graphs = device.type == "cuda"

    def _qk(self) -> QuadrantConductivities:
        return QuadrantConductivities(**self.qk_buf, h=self.h)

    def _qs(self) -> QuadrantSqrtConductivities:
        return QuadrantSqrtConductivities(**self.qs_buf, h=self.h)

    def _steps_inplace(self, n: int) -> None:
        qk = self._qk()
        qs = self._qs() if self.stochastic else None
        for _ in range(n):
            nxt = self.state + self.dt * apply_fvm_operator(self.state, qk)
            if qs is not None:
                nxt = nxt + self.noise_scale * sample_conservative_stochastic_increment(
                    qs, sigma=1.0, dt=1.0
                )
            self.state.copy_(nxt)

    def _graph(self, n: int) -> torch.cuda.CUDAGraph:
        g = self.graphs.get(n)
        if g is None:
            saved = self.state.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._steps_inplace(n)  # warm-up outside capture
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._steps_inplace(n)
            self.graphs[n] = g
            self.state.copy_(saved)
        return g

    def load(
        self, qk: QuadrantConductivities, qs: QuadrantSqrtConductivities | None,
        dt: Tensor, noise_scale: Tensor | None,
    ) -> None:
        self.h = qk.h
        for k in _QK_KEYS:
            self.qk_buf[k].copy_(getattr(qk, k))
        if self.stochastic:
            assert qs is not None and noise_scale is not None
            for k in _QS_KEYS:
                self.qs_buf[k].copy_(getattr(qs, k))
            self.noise_scale.copy_(noise_scale.reshape(-1, 1, 1, 1))
        self.dt.copy_(dt.reshape(-1, 1, 1, 1))

    @torch.no_grad()
    def run(self, T0: Tensor, n_steps: int) -> Tensor:
        self.state.copy_(T0 * self.qk_buf["mask"])
        if not self.use_graphs:
            self._steps_inplace(n_steps)
            return self.state.clone()
        if self.h != getattr(self, "_graph_h", self.h):
            self.graphs.clear()
        self._graph_h = self.h
        q, r = divmod(n_steps, self.chunk)
        if q:
            g = self._graph(self.chunk)
            for _ in range(q):
                g.replay()
        if r:
            self._graph(1)
            for _ in range(r):
                self.graphs[1].replay()
        return self.state.clone()


_ENGINES: dict[tuple, _Rollout] = {}


def _engine(shape, dtype, device, stochastic: bool, tag: str) -> _Rollout:
    key = (tuple(shape), dtype, str(device), stochastic, tag)
    eng = _ENGINES.get(key)
    if eng is None:
        eng = _Rollout(tuple(shape), dtype, torch.device(device), stochastic)
        _ENGINES[key] = eng
    return eng


def _phys_dtype(x: Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@torch.no_grad()
def variant_b_per_sample(
    T0: Tensor, k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor, t: Tensor,
    sigma: float = 0.02, readout_sigma: float = 0.0, cfl_safety: float = 0.5,
    qk: QuadrantConductivities | None = None, qsqrt: QuadrantSqrtConductivities | None = None,
    tag: str = "variant_b",
) -> Tensor:
    """Variant B SPDE rollout with a per-sample horizon t (shape (B,)) and graph replay."""
    T0 = _ensure_4d(T0)
    dtype = _phys_dtype(T0)
    if qk is None:
        qk = precompute_quadrant_conductivities(
            k_xx.to(dtype), k_xy.to(dtype), k_yy.to(dtype), mask.to(dtype)
        )
    if qsqrt is None:
        qsqrt = precompute_quadrant_sqrt(qk)
    dt_cfl = per_sample_cfl_dt(k_xx, k_xy, k_yy, mask, cfl_safety)
    n_steps, dt = plan_per_sample_steps(t, dt_cfl)
    state = T0.to(dtype) * qk.mask
    if n_steps > 0:
        dt = dt.to(dtype)
        eng = _engine(T0.shape, dtype, T0.device, stochastic=sigma > 0.0, tag=tag)
        eng.load(qk, qsqrt if sigma > 0.0 else None, dt, sigma * torch.sqrt(dt))
        state = eng.run(state, n_steps)
    if readout_sigma > 0.0:
        state = (state + readout_sigma * torch.randn_like(state)) * qk.mask
    return state.to(T0.dtype)


@torch.no_grad()
def _deterministic_rollout(
    T: Tensor, qk: QuadrantConductivities, dt: Tensor, n_steps: int, tag: str
) -> Tensor:
    if n_steps == 0:
        return T * qk.mask
    eng = _engine(T.shape, T.dtype, T.device, stochastic=False, tag=tag)
    eng.load(qk, None, dt, None)
    return eng.run(T, n_steps)


class _PerSampleExactAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, T0: Tensor, qk: QuadrantConductivities, dt: Tensor, n_steps: int,
                tag: str) -> Tensor:
        ctx.qk, ctx.dt, ctx.n_steps, ctx.tag = qk, dt, n_steps, tag
        ctx.orig_dtype = T0.dtype
        dtype = qk.mask.dtype
        return _deterministic_rollout(T0.to(dtype), qk, dt, n_steps, tag).to(T0.dtype)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        dtype = ctx.qk.mask.dtype
        g = _deterministic_rollout(
            grad_out.to(dtype).contiguous(), ctx.qk, ctx.dt, ctx.n_steps, ctx.tag + "_bwd"
        )
        return g.to(ctx.orig_dtype), None, None, None, None


def fvm_forward_per_sample(
    T0: Tensor, k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor, t: Tensor,
    cfl_safety: float = 0.5, qk: QuadrantConductivities | None = None, tag: str = "fvm",
) -> Tensor:
    """Deterministic F^{t_b}(T0_b) with per-sample horizons and exact self-adjoint backward."""
    T0 = _ensure_4d(T0)
    dtype = _phys_dtype(T0)
    if qk is None:
        qk = precompute_quadrant_conductivities(
            k_xx.to(dtype), k_xy.to(dtype), k_yy.to(dtype), mask.to(dtype)
        )
    dt_cfl = per_sample_cfl_dt(k_xx, k_xy, k_yy, mask, cfl_safety)
    n_steps, dt = plan_per_sample_steps(t, dt_cfl)
    return _PerSampleExactAdjoint.apply(T0, qk, dt.to(qk.mask.dtype), n_steps, tag)


def make_schedule(t_max: float, macro_steps: int) -> list[float]:
    """Quadratic macro schedule t_s = t_max (s/S)^2, s = 0..S (python floats)."""
    return [t_max * (s / macro_steps) ** 2 for s in range(macro_steps + 1)]


def sqrt_safe(x: float) -> float:
    return math.sqrt(max(x, 0.0))
