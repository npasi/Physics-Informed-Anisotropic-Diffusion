"""Real-world engineering material library and 2D fiber orientation field generators.

Strictly separates in-distribution fiber topologies (straight, sinusoidal, single-material)
from zero-shot OOD fiber topologies (SDF contour-following, radial, concentric/vortex,
and bi-material insulating pockets).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from torch import Tensor

from src.physics.fvm_solver import build_conductivity_tensor


@dataclass(frozen=True)
class MaterialSpec:
    """Dimensionless conductivity specification mapped to a real engineering material."""

    name: str
    display_name: str
    ratio_range: tuple[float, float]
    k_par: float


MATERIALS: dict[str, MaterialSpec] = {
    "aluminum_copper": MaterialSpec(
        name="aluminum_copper",
        display_name="Aluminum / Copper (1:1)",
        ratio_range=(1.0, 1.0),
        k_par=0.80,
    ),
    "hardwood_pine": MaterialSpec(
        name="hardwood_pine",
        display_name="Hardwood / Pine (2.5:1)",
        ratio_range=(2.5, 2.5),
        k_par=0.45,
    ),
    "fiberglass_gfrp": MaterialSpec(
        name="fiberglass_gfrp",
        display_name="Fiberglass / GFRP (4-6:1)",
        ratio_range=(4.0, 6.0),
        k_par=0.65,
    ),
    "carbon_fiber_cfrp": MaterialSpec(
        name="carbon_fiber_cfrp",
        display_name="Carbon Fiber / CFRP (10-20:1)",
        ratio_range=(10.0, 20.0),
        k_par=1.00,
    ),
    "pyrolytic_graphite": MaterialSpec(
        name="pyrolytic_graphite",
        display_name="Pyrolytic Graphite (25-30:1)",
        ratio_range=(25.0, 30.0),
        k_par=1.00,
    ),
}

TRAIN_MATERIALS: tuple[str, ...] = tuple(MATERIALS.keys())
TRAIN_FIBER_TOPOLOGIES: tuple[str, ...] = ("straight", "sinusoidal")
OOD_FIBER_TOPOLOGIES: tuple[str, ...] = (
    "contour_sdf_tangent",
    "radial",
    "concentric_vortex",
    "bimaterial_pocket",
)


def make_grid(resolution: int, domain_length: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centered Cartesian coordinate meshgrid (X, Y) with shape (H, W).

    X increases along columns (East, axis 1); Y increases along rows (North, axis 0).
    """
    coords = (np.arange(resolution, dtype=np.float64) + 0.5) * (domain_length / resolution)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    return X, Y


def sample_material_conductivities(
    material_name: str,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Sample (k_par, k_perp, anisotropy_ratio) for a named engineering material."""
    if material_name not in MATERIALS:
        raise ValueError(f"Unknown material '{material_name}'. Valid: {list(MATERIALS)}")
    spec = MATERIALS[material_name]
    r_lo, r_hi = spec.ratio_range
    ratio = float(r_lo if r_lo == r_hi else rng.uniform(r_lo, r_hi))
    k_par = float(spec.k_par)
    k_perp = k_par / ratio
    return k_par, k_perp, ratio


def _compute_sdf_tangent_angle(mask_np: np.ndarray, smooth_sigma: float = 1.2) -> np.ndarray:
    """Compute local boundary-tangent fiber angle from the smoothed SDF of mask."""
    solid = mask_np > 0.5
    dist_in = distance_transform_edt(solid)
    dist_out = distance_transform_edt(~solid)
    sdf = dist_in - dist_out
    sdf_smooth = gaussian_filter(sdf, sigma=smooth_sigma)
    # np.gradient returns (d/drow = d/dy, d/dcol = d/dx)
    gy, gx = np.gradient(sdf_smooth)
    # Tangent perpendicular to outward/inward normal (gx, gy) is (-gy, gx)
    theta = np.arctan2(gx, -gy) % np.pi
    return theta


def generate_fiber_angle_field(
    topology: str,
    mask_np: np.ndarray,
    rng: np.random.Generator,
    domain_length: float = 1.0,
) -> np.ndarray:
    """Generate 2D fiber orientation field theta(x, y) in [0, pi) with shape (H, W)."""
    H, W = mask_np.shape
    X, Y = make_grid(W, domain_length=domain_length)

    if topology == "straight":
        theta0 = rng.uniform(0.0, np.pi)
        return np.full((H, W), theta0, dtype=np.float64)

    if topology == "sinusoidal":
        theta0 = rng.uniform(0.0, np.pi)
        amp = rng.uniform(0.25, np.pi / 4.0)
        freq = rng.uniform(0.5, 1.5)
        phi = rng.uniform(0.0, np.pi)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        proj = (X - 0.5) * np.cos(phi) + (Y - 0.5) * np.sin(phi)
        return (theta0 + amp * np.sin(2.0 * np.pi * freq * proj + phase)) % np.pi

    if topology == "contour_sdf_tangent":
        return _compute_sdf_tangent_angle(mask_np, smooth_sigma=max(1.0, 1.2 * W / 64.0))

    if topology in ("radial", "concentric_vortex"):
        solid = mask_np > 0.5
        if solid.any():
            xc = float(X[solid].mean())
            yc = float(Y[solid].mean())
        else:
            xc, yc = 0.5 * domain_length, 0.5 * domain_length
        base = np.arctan2(Y - yc, X - xc)
        if topology == "radial":
            offset = 0.0
        else:
            offset = float(rng.choice([np.pi / 2.0, np.pi / 4.0, 3.0 * np.pi / 4.0]))
        return (base + offset) % np.pi

    raise ValueError(f"Unknown fiber topology '{topology}'")


def generate_conductivity_field(
    mask_np: np.ndarray,
    material_name: str,
    topology: str,
    rng: np.random.Generator,
    domain_length: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor | np.ndarray | str | float]:
    """Generate full effective conductivity tensor (k_xx, k_xy, k_yy) on mask.

    For topology == 'bimaterial_pocket' (strictly OOD), embeds 1-2 low-conductivity
    isotropic insulating pockets (k_pocket in [0.025, 0.06]) inside a CFRP or Al host.
    """
    H, W = mask_np.shape
    X, Y = make_grid(W, domain_length=domain_length)
    solid = (mask_np > 0.5).astype(np.float64)

    k_par_val, k_perp_val, ratio = sample_material_conductivities(material_name, rng)
    k_par = np.full((H, W), k_par_val, dtype=np.float64)
    k_perp = np.full((H, W), k_perp_val, dtype=np.float64)

    pocket_mask = np.zeros((H, W), dtype=bool)
    if topology == "bimaterial_pocket":
        host_topo = str(rng.choice(["contour_sdf_tangent", "concentric_vortex"]))
        theta = generate_fiber_angle_field(host_topo, solid, rng, domain_length=domain_length)
        # Place 1-2 insulating pockets inside solid region
        eroded = binary_erosion(solid > 0.5, iterations=max(2, W // 32))
        candidates = np.argwhere(eroded if eroded.any() else (solid > 0.5))
        n_pockets = int(rng.integers(1, 3))
        k_pocket = float(rng.uniform(0.025, 0.06))
        for _ in range(n_pockets):
            idx = int(rng.integers(0, len(candidates)))
            r0, c0 = candidates[idx]
            cx, cy = float(X[r0, c0]), float(Y[r0, c0])
            rx = float(rng.uniform(0.05, 0.10))
            ry = float(rng.uniform(0.04, 0.09))
            ang = float(rng.uniform(0.0, np.pi))
            dx, dy = X - cx, Y - cy
            u = dx * np.cos(ang) + dy * np.sin(ang)
            v = -dx * np.sin(ang) + dy * np.cos(ang)
            inc = ((u / rx) ** 2 + (v / ry) ** 2 <= 1.0) & (solid > 0.5)
            pocket_mask |= inc
        k_par = np.where(pocket_mask, k_pocket, k_par)
        k_perp = np.where(pocket_mask, k_pocket, k_perp)
    else:
        theta = generate_fiber_angle_field(topology, solid, rng, domain_length=domain_length)

    k_par_t = torch.from_numpy(k_par).to(dtype=dtype)
    k_perp_t = torch.from_numpy(k_perp).to(dtype=dtype)
    theta_t = torch.from_numpy(theta).to(dtype=dtype)
    mask_t = torch.from_numpy(solid).to(dtype=dtype)

    k_xx, k_xy, k_yy = build_conductivity_tensor(k_par_t, k_perp_t, theta_t, mask=mask_t)
    return {
        "k_xx": k_xx.unsqueeze(0),  # (1, H, W)
        "k_xy": k_xy.unsqueeze(0),
        "k_yy": k_yy.unsqueeze(0),
        "mask": mask_t.unsqueeze(0),
        "theta": theta_t.unsqueeze(0),
        "pocket_mask": torch.from_numpy(pocket_mask.astype(np.float32)).unsqueeze(0),
        "material": material_name,
        "topology": topology,
        "anisotropy_ratio": ratio,
    }
