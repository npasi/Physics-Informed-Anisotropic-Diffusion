"""PyTorch Dataset and GPU-batched online Variant B forward diffusion helpers."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.physics.stochastic_spde import forward_variant_b_spde, make_quadratic_time_schedule


class IHCPDataset(Dataset):
    """HDF5-backed dataset for 2D anisotropic IHCP splits.

    Loads arrays into RAM by default (12k x 5 x 64 x 64 float32 is ~980 MB)
    for zero-bottleneck multi-worker DataLoading. Set preload=False for lazy reads.
    """

    def __init__(self, h5_path: str | Path, preload: bool = True) -> None:
        self.h5_path = Path(h5_path)
        self.preload = preload
        self._file: h5py.File | None = None

        with h5py.File(self.h5_path, "r") as f:
            self.length = int(f["T0"].shape[0])
            self.has_frozen_obs = "T_t" in f and "t" in f
            self.attrs = dict(f.attrs)
            self._meta_keys = [
                k for k in ("geometry", "material", "topology", "source_category", "source_label")
                if k in f
            ]
            if preload:
                self._cache: dict[str, np.ndarray] = {k: f[k][:] for k in f.keys()}
            else:
                self._cache = {}

    def _get_file(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, Tensor | str | float]:
        src = self._cache if self.preload else self._get_file()
        item: dict[str, Tensor | str | float] = {
            "mask": torch.from_numpy(np.array(src["mask"][idx], dtype=np.float32)).unsqueeze(0),
            "k_xx": torch.from_numpy(np.array(src["k_xx"][idx], dtype=np.float32)).unsqueeze(0),
            "k_xy": torch.from_numpy(np.array(src["k_xy"][idx], dtype=np.float32)).unsqueeze(0),
            "k_yy": torch.from_numpy(np.array(src["k_yy"][idx], dtype=np.float32)).unsqueeze(0),
            "T0": torch.from_numpy(np.array(src["T0"][idx], dtype=np.float32)).unsqueeze(0),
            "anisotropy_ratio": float(src["anisotropy_ratio"][idx]),
        }
        if self.has_frozen_obs:
            item["T_t"] = torch.from_numpy(np.array(src["T_t"][idx], dtype=np.float32)).unsqueeze(0)
            item["t"] = torch.tensor(float(src["t"][idx]), dtype=torch.float32)

        for mk in self._meta_keys:
            raw = src[mk][idx]
            item[mk] = raw.decode("utf-8") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
        return item


@torch.no_grad()
def sample_online_variant_b_batch(
    batch: dict[str, Tensor],
    t_max: float = 0.012,
    macro_steps: int = 40,
    sigma: float = 0.02,
    readout_sigma: float = 0.01,
    cfl_safety: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate on-the-fly Variant B noisy observations (T_t, t) for a GPU training batch.

    Draws a single macro diffusion step s ~ Uniform{1, ..., S} per batch (or small grouped
    sub-batches) so all elements advance in one fully vectorized GPU FVM rollout.
    """
    T0 = batch["T0"]
    k_xx = batch["k_xx"]
    k_xy = batch["k_xy"]
    k_yy = batch["k_yy"]
    mask = batch["mask"]
    B = T0.shape[0]
    device = T0.device

    schedule = make_quadratic_time_schedule(t_max=t_max, macro_steps=macro_steps)
    # Sample 4 distinct macro steps per batch for rich horizon diversity with fast vectorization
    n_groups = min(4, B)
    s_choices = torch.randint(
        1, macro_steps + 1, (n_groups,), generator=generator, device=device
    ).cpu()

    T_t = torch.empty_like(T0)
    t_vec = torch.empty((B,), dtype=torch.float32, device=device)
    splits = torch.chunk(torch.arange(B, device=device), n_groups)

    for grp_idx, idxs in enumerate(splits):
        t_val = float(schedule[int(s_choices[grp_idx])].item())
        tt_sub, _, _ = forward_variant_b_spde(
            T0[idxs],
            k_xx[idxs],
            k_xy[idxs],
            k_yy[idxs],
            mask[idxs],
            t=t_val,
            sigma=sigma,
            readout_sigma=readout_sigma,
            cfl_safety=cfl_safety,
            generator=generator,
        )
        T_t[idxs] = tt_sub
        t_vec[idxs] = t_val

    return T_t, t_vec
