"""Phase 0 verification suite for materials, fiber topologies, 2D geometries & sources.

Covers ROADMAP.md gate G0.7:
- 100% of 500 sampled ID & OOD shapes have single 4-connected solid component.
- 100% meet minimum wall thickness >= 4 px (at 64x64).
- 100% have strictly SPD tensors (lambda_min(K) > 0) on M = 1 and bit-exact 0 on M = 0.
- Strict disjointness between Train/ID and OOD geometry & fiber topology sets.
"""

from __future__ import annotations

import numpy as np
import torch

from src.physics.geometries import (
    OOD_GEOMETRIES,
    TRAIN_GEOMETRIES,
    generate_geometry_mask,
    generate_initial_temperature,
    has_min_wall_thickness,
    is_single_4connected,
)
from src.physics.materials import (
    OOD_FIBER_TOPOLOGIES,
    TRAIN_FIBER_TOPOLOGIES,
    TRAIN_MATERIALS,
    generate_conductivity_field,
)


def test_strict_train_ood_taxonomy_disjointness() -> None:
    """Confirm zero overlap between Train/ID and OOD shape & fiber-topology taxonomies."""
    assert set(TRAIN_GEOMETRIES).isdisjoint(set(OOD_GEOMETRIES))
    assert set(TRAIN_FIBER_TOPOLOGIES).isdisjoint(set(OOD_FIBER_TOPOLOGIES))


def test_g07_geometry_and_spd_integrity_500_samples() -> None:
    """G0.7: Audit 500 sampled ID & OOD shapes, SPD tensors, and initial thermal sources."""
    rng = np.random.default_rng(42)
    all_geoms = list(TRAIN_GEOMETRIES) + list(OOD_GEOMETRIES)
    n_total = 500

    for idx in range(n_total):
        geom_name = all_geoms[idx % len(all_geoms)]
        is_ood = geom_name in OOD_GEOMETRIES

        mask_np = generate_geometry_mask(geom_name, resolution=64, rng=rng)
        assert mask_np.shape == (64, 64)
        assert is_single_4connected(mask_np), f"Disconnected geometry: {geom_name} (#{idx})"
        assert has_min_wall_thickness(mask_np, min_px=4), f"Thin wall failure: {geom_name} (#{idx})"

        mat_name = str(TRAIN_MATERIALS[idx % len(TRAIN_MATERIALS)])
        topo = (
            str(OOD_FIBER_TOPOLOGIES[idx % len(OOD_FIBER_TOPOLOGIES)])
            if is_ood
            else str(TRAIN_FIBER_TOPOLOGIES[idx % len(TRAIN_FIBER_TOPOLOGIES)])
        )
        if topo == "bimaterial_pocket":
            mat_name = str(rng.choice(["carbon_fiber_cfrp", "aluminum_copper"]))

        field = generate_conductivity_field(mask_np, mat_name, topo, rng=rng)
        k_xx = field["k_xx"]
        k_xy = field["k_xy"]
        k_yy = field["k_yy"]
        mask = field["mask"]

        solid = mask > 0.5
        void = ~solid
        # Strictly SPD inside M == 1: trace > 0, det > 0, lambda_min > 0
        tr = k_xx[solid] + k_yy[solid]
        det = k_xx[solid] * k_yy[solid] - k_xy[solid] ** 2
        diff = k_xx[solid] - k_yy[solid]
        disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * k_xy[solid] ** 2, min=0.0))
        lam_min = 0.5 * (tr - disc)

        assert torch.all(k_xx[solid] > 0.0)
        assert torch.all(k_yy[solid] > 0.0)
        assert torch.all(det > 0.0)
        assert torch.all(lam_min > 0.0), f"Non-SPD tensor for {geom_name}/{mat_name}/{topo}"
        # Bit-exact 0.0 outside mask
        assert torch.all(k_xx[void] == 0.0)
        assert torch.all(k_xy[void] == 0.0)
        assert torch.all(k_yy[void] == 0.0)

        # Spot-check initial thermal sources (both smooth and sharp)
        if idx < 80:
            src_cat = "smooth_gaussian" if idx % 2 == 0 else "sharp_defect"
            T0, _ = generate_initial_temperature(mask_np, src_cat, rng=rng)
            assert T0.shape == (1, 64, 64)
            assert torch.all(T0[void] == 0.0)
            assert float(T0.min()) >= 0.0
            assert 0.799 <= float(T0.max()) <= 1.001


def test_high_res_128_ood_geometries() -> None:
    """Verify all 4 OOD engineering shapes also generate cleanly at 128x128."""
    rng = np.random.default_rng(77)
    for geom_name in OOD_GEOMETRIES:
        mask_np = generate_geometry_mask(geom_name, resolution=128, rng=rng)
        assert mask_np.shape == (128, 128)
        assert is_single_4connected(mask_np)
        assert has_min_wall_thickness(mask_np, min_px=8)
