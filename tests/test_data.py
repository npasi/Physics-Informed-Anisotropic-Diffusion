"""Phase 1 tests for HDF5 dataset generation, strict OOD disjointness, and radial PSD check."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import IHCPDataset, sample_online_variant_b_batch
from src.data.generate_dataset import generate_all_splits
from src.physics.geometries import OOD_GEOMETRIES, TRAIN_GEOMETRIES
from src.physics.materials import OOD_FIBER_TOPOLOGIES, TRAIN_FIBER_TOPOLOGIES


def compute_radial_psd_2d(
    field: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged 2D radial Fourier power spectrum P(k).

    When mask is provided, subtracts the solid-region mean before zeroing void pixels
    so the binary geometry boundary step does not pollute high-frequency thermal power.
    """
    H, W = field.shape
    if mask is not None:
        solid = mask > 0.5
        mean_val = float(field[solid].mean()) if solid.any() else 0.0
        centered = np.where(solid, field - mean_val, 0.0)
    else:
        centered = field - float(field.mean())
    f_hat = np.fft.fftshift(np.fft.fft2(centered))
    power = np.abs(f_hat) ** 2 / float(H * W)
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_int = np.floor(r).astype(np.int32)
    max_k = min(cx, cy)
    k_bins = np.arange(0, max_k + 1)
    psd = np.zeros(len(k_bins), dtype=np.float64)
    for k in k_bins:
        sel = r_int == k
        if sel.any():
            psd[k] = float(power[sel].mean())
    return k_bins, psd


def test_strict_ood_disjointness_and_dataloader(tmp_path: Path) -> None:
    """Verify mini HDF5 generation, zero NaN/Inf, balance, strict ID/OOD disjointness & batching."""
    written = generate_all_splits(
        config_path="configs/data_generation.yaml",
        output_dir=tmp_path,
        device_str="cpu",
        include_highres=False,
        split_overrides={"train": 16, "val": 12, "test_id": 12, "test_ood": 16},
    )
    assert set(written.keys()) == {"train", "val", "test_id", "test_ood"}

    train_ds = IHCPDataset(written["train"])
    val_ds = IHCPDataset(written["val"])
    ood_ds = IHCPDataset(written["test_ood"])

    assert len(train_ds) == 16 and not train_ds.has_frozen_obs
    assert len(val_ds) == 12 and val_ds.has_frozen_obs
    assert len(ood_ds) == 16 and ood_ds.has_frozen_obs

    # Verify zero NaN/Inf and strict disjointness of geometry, topology, and bi-material pockets
    with h5py.File(written["train"], "r") as ft, h5py.File(written["test_ood"], "r") as fo:
        for grp in (ft, fo):
            for key in ("mask", "k_xx", "k_xy", "k_yy", "T0"):
                arr = grp[key][:]
                assert np.all(np.isfinite(arr))

        train_geoms = {g.decode() for g in ft["geometry"][:]}
        ood_geoms = {g.decode() for g in fo["geometry"][:]}
        train_topos = {t.decode() for t in ft["topology"][:]}
        ood_topos = {t.decode() for t in fo["topology"][:]}

        assert train_geoms <= set(TRAIN_GEOMETRIES)
        assert ood_geoms == set(OOD_GEOMETRIES)
        assert train_geoms.isdisjoint(ood_geoms)

        assert train_topos <= set(TRAIN_FIBER_TOPOLOGIES)
        assert ood_topos == set(OOD_FIBER_TOPOLOGIES)
        assert train_topos.isdisjoint(ood_topos)

        # Zero bi-material pockets in train; present in OOD
        assert float(ft["pocket_mask"][:].sum()) == 0.0
        assert float(fo["pocket_mask"][:].sum()) > 0.0

        # 50/50 smooth vs sharp balance
        cats = [c.decode() for c in ft["source_category"][:]]
        assert cats.count("smooth_gaussian") == 8
        assert cats.count("sharp_defect") == 8

    # Verify online GPU/CPU Variant B batching for training DataLoader
    loader = DataLoader(train_ds, batch_size=8, shuffle=False)
    batch = next(iter(loader))
    gen = torch.Generator().manual_seed(0)
    T_t, t_vec = sample_online_variant_b_batch(batch, generator=gen)
    assert T_t.shape == (8, 1, 64, 64)
    assert t_vec.shape == (8,)
    assert torch.all(torch.isfinite(T_t))
    assert torch.all(T_t[batch["mask"] == 0] == 0.0)
