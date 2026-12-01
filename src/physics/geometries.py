"""Procedural 2D engineering geometries (ID primitives & zero-shot OOD cross-sections)
and initial thermal source generators (smooth Gaussian hot-spots & sharp-edged defects).

All generated masks enforce:
- Exact single 4-connected solid component (no disconnected islands or checkerboard bridges).
- Minimum solid feature/wall thickness >= 4 px (scaled proportionally at 128x128).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import binary_erosion, binary_opening, label
from torch import Tensor

from src.physics.materials import make_grid

TRAIN_GEOMETRIES: tuple[str, ...] = (
    "rectangular_plate",
    "circular_disk",
    "l_t_bracket",
    "perforated_plate",
)

OOD_GEOMETRIES: tuple[str, ...] = (
    "naca_4digit_airfoil",
    "involute_spur_gear",
    "multi_bolt_flange",
    "slotted_brake_rotor",
)

SHARP_SOURCE_TYPES: tuple[str, ...] = ("rectangle", "crack_slit", "thermal_ring")


def is_single_4connected(mask: np.ndarray) -> bool:
    """Return True iff solid pixels (mask > 0.5) form exactly one 4-connected component."""
    solid = mask > 0.5
    if not solid.any():
        return False
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    _, n_comp = label(solid, structure=structure)
    return int(n_comp) == 1


def has_min_wall_thickness(mask: np.ndarray, min_px: int = 4) -> bool:
    """Verify no thin solid slivers exist below min_px via 2D morphological opening check.

    A binary shape whose local feature diameter is >= min_px retains a non-empty
    interior under erosion by a (min_px // 2) radius disk and has minimal lost slivers.
    """
    solid = mask > 0.5
    if not solid.any():
        return False
    # Check using a min_px x min_px or octagonal structuring element of diameter min_px
    r = min_px
    yy, xx = np.ogrid[:r, :r]
    center = (r - 1) / 2.0
    disk = ((xx - center) ** 2 + (yy - center) ** 2) <= (center + 0.35) ** 2
    opened = binary_opening(solid, structure=disk)
    if not opened.any():
        return False
    # Require >= 92% of solid pixels to belong to features of width >= min_px
    # and the opened core itself to remain 4-connected
    retention = float(opened.sum()) / float(solid.sum())
    return retention >= 0.90 and is_single_4connected(opened)


def _keep_largest_4connected(solid: np.ndarray) -> np.ndarray:
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labeled, n_comp = label(solid, structure=structure)
    if n_comp <= 1:
        return solid
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def _rect_mask(
    X: np.ndarray, Y: np.ndarray, cx: float, cy: float, hx: float, hy: float, angle: float
) -> np.ndarray:
    dx, dy = X - cx, Y - cy
    c, s = np.cos(angle), np.sin(angle)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return (np.abs(u) <= hx) & (np.abs(v) <= hy)


def _generate_rectangular_plate(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    hx = float(rng.uniform(0.24, 0.38))
    aspect = float(rng.uniform(0.55, 1.0))
    hy = float(np.clip(hx * aspect, 0.18, 0.38))
    if rng.random() < 0.5:
        hx, hy = hy, hx
    angle = float(rng.uniform(0.0, np.pi))
    # Keep rotated corners cleanly inside [0.04, 0.96]
    max_r = float(np.hypot(hx, hy))
    max_shift = max(0.0, 0.45 - max_r)
    cx = 0.5 + float(rng.uniform(-max_shift, max_shift))
    cy = 0.5 + float(rng.uniform(-max_shift, max_shift))
    return _rect_mask(X, Y, cx, cy, hx, hy, angle)


def _generate_circular_disk(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    radius = float(rng.uniform(0.28, 0.42))
    max_shift = max(0.0, 0.45 - radius)
    cx = 0.5 + float(rng.uniform(-max_shift, max_shift))
    cy = 0.5 + float(rng.uniform(-max_shift, max_shift))
    return (X - cx) ** 2 + (Y - cy) ** 2 <= radius**2


def _generate_lt_bracket(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    is_t = bool(rng.random() < 0.5)
    arm_w = float(rng.uniform(0.18, 0.26))
    span = float(rng.uniform(0.60, 0.72))
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = X - 0.5, Y - 0.5
    u = c * dx + s * dy
    v = -s * dx + c * dy

    half_s = 0.5 * span
    if is_t:
        # Horizontal top bar + centered vertical stem
        bar = (np.abs(u) <= half_s) & (v >= half_s - arm_w) & (v <= half_s)
        stem = (np.abs(u) <= 0.5 * arm_w) & (v >= -half_s) & (v <= half_s)
        return bar | stem
    # L-bracket: bottom horizontal leg + left vertical leg
    horiz = (u >= -half_s) & (u <= half_s) & (v >= -half_s) & (v <= -half_s + arm_w)
    vert = (u >= -half_s) & (u <= -half_s + arm_w) & (v >= -half_s) & (v <= half_s)
    return horiz | vert


def _generate_perforated_plate(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, res: int
) -> np.ndarray:
    base_is_disk = bool(rng.random() < 0.4)
    if base_is_disk:
        radius = float(rng.uniform(0.36, 0.43))
        base = (X - 0.5) ** 2 + (Y - 0.5) ** 2 <= radius**2
    else:
        hx = float(rng.uniform(0.34, 0.42))
        hy = float(rng.uniform(0.30, 0.42))
        base = (np.abs(X - 0.5) <= hx) & (np.abs(Y - 0.5) <= hy)

    n_holes = int(rng.integers(1, 4))
    min_wall_px = max(5, int(round(5 * res / 64.0)))
    mask = base.copy()
    placed: list[tuple[float, float, float]] = []

    for _ in range(n_holes):
        for _attempt in range(30):
            r_hole = float(rng.uniform(0.055, 0.085))
            # Safe center must stay strictly inside base minus hole radius and wall clearance
            safe_erode = binary_erosion(
                base, iterations=int(np.ceil(r_hole * res)) + min_wall_px
            )
            pts = np.argwhere(safe_erode)
            if len(pts) == 0:
                continue
            r_idx, c_idx = pts[int(rng.integers(0, len(pts)))]
            hx_c, hy_c = float(X[r_idx, c_idx]), float(Y[r_idx, c_idx])
            min_sep = min_wall_px / float(res)
            if any(np.hypot(hx_c - px, hy_c - py) < r_hole + pr + min_sep for px, py, pr in placed):
                continue
            if rng.random() < 0.65:
                hole = (X - hx_c) ** 2 + (Y - hy_c) ** 2 <= r_hole**2
            else:
                ang = float(rng.uniform(0.0, np.pi))
                hole = _rect_mask(X, Y, hx_c, hy_c, r_hole * 0.9, r_hole * 0.75, ang)
            cand = mask & (~hole)
            min_w = max(4, res // 16)
            if is_single_4connected(cand) and has_min_wall_thickness(cand, min_px=min_w):
                mask = cand
                placed.append((hx_c, hy_c, r_hole))
                break
    return mask


def _generate_naca_airfoil(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, res: int
) -> np.ndarray:
    """Analytical NACA 4-digit airfoil with optional hollow wing-box spar cavity.

    Uses thick profiles (18-24% thickness) and a clean blunt trailing edge (>= 4 px
    minimum wall thickness) so the rasterized 64x64 cross-section has no 1-px slivers.
    """
    m_camber = float(rng.choice([0.0, 0.02, 0.04]))
    p_camber = 0.4
    tau = float(rng.uniform(0.20, 0.24))
    chord = float(rng.uniform(0.76, 0.84))
    aoa = float(np.deg2rad(rng.uniform(-14.0, 14.0)))

    # Transform grid into airfoil chord frame: u in [0, 1] along chord, v transverse
    dx, dy = X - 0.5, Y - 0.5
    c, s = np.cos(-aoa), np.sin(-aoa)
    u_phys = c * dx - s * dy + 0.48 * chord
    v_phys = s * dx + c * dy
    u = u_phys / chord
    v = v_phys / chord

    # Truncate razor tip at u_max so trailing-edge thickness >= ~4.2 pixels
    u_clipped = np.clip(u, 0.0, 1.0)
    # Closed NACA 4-digit thickness equation
    yt = 5.0 * tau * (
        0.2969 * np.sqrt(u_clipped)
        - 0.1260 * u_clipped
        - 0.3516 * u_clipped**2
        + 0.2843 * u_clipped**3
        - 0.1036 * u_clipped**4
    )
    # Enforce realistic blunt composite trailing edge (minimum half-thickness ~2.2 px)
    min_half_t = max(2.2 / (res * chord), 0.036)
    yt_eff = np.maximum(yt, min_half_t)
    # Smooth leading-edge nose cap for u < 0.03
    yt_eff = np.where(u_clipped < 0.03, yt, yt_eff)

    if m_camber > 0.0:
        yc = np.where(
            u_clipped < p_camber,
            (m_camber / p_camber**2) * (2.0 * p_camber * u_clipped - u_clipped**2),
            (m_camber / (1.0 - p_camber) ** 2)
            * ((1.0 - 2.0 * p_camber) + 2.0 * p_camber * u_clipped - u_clipped**2),
        )
    else:
        yc = np.zeros_like(u_clipped)

    airfoil = (u >= 0.0) & (u <= 0.96) & (np.abs(v - yc) <= yt_eff)

    # Optional internal wing-box spar cavity (only if skin stays >= 4 px thick)
    if rng.random() < 0.35 and res >= 64:
        skin_margin = max(4.2 / (res * chord), 0.08)
        spar_x = (u >= 0.20) & (u <= 0.52)
        spar_y = np.abs(v - yc) <= np.maximum(yt_eff - skin_margin, -1.0)
        cand = airfoil & (~(spar_x & spar_y))
        if is_single_4connected(cand) and has_min_wall_thickness(cand, min_px=max(4, res // 16)):
            airfoil = cand

    return _keep_largest_4connected(airfoil)


def _generate_spur_gear(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, res: int
) -> np.ndarray:
    """Involute-approximated spur gear with Z in {8, 10} teeth and central shaft bore."""
    z_teeth = int(rng.choice([8, 10]))
    r_root = 0.315
    r_outer = 0.435
    r_bore = 0.115
    phase = float(rng.uniform(0.0, 2.0 * np.pi / z_teeth))

    dx, dy = X - 0.5, Y - 0.5
    r = np.hypot(dx, dy)
    ang = (np.arctan2(dy, dx) + phase) % (2.0 * np.pi)
    tooth_pitch = 2.0 * np.pi / z_teeth
    # Normalized angular distance from nearest tooth centerline in [0, 0.5]
    local_a = np.abs(((ang % tooth_pitch) / tooth_pitch) - 0.5)

    # Trapezoidal involute flank profile: wider at root (0.29), slightly tapered at tip (0.20)
    t_frac = np.clip((r - r_root) / (r_outer - r_root), 0.0, 1.0)
    half_tooth_width = 0.29 - 0.09 * t_frac
    in_tooth = (r <= r_outer) & (local_a <= half_tooth_width)
    body = (r <= r_root) | in_tooth
    bore = r <= r_bore

    # Optional rectangular shaft keyway notch
    if rng.random() < 0.5:
        key_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        ck, sk = np.cos(key_ang), np.sin(key_ang)
        uk = ck * dx + sk * dy
        vk = -sk * dx + ck * dy
        keyway = (uk >= 0.0) & (uk <= r_bore + 0.04) & (np.abs(vk) <= 0.032)
        bore = bore | keyway

    return _keep_largest_4connected(body & (~bore))


def _generate_multi_bolt_flange(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Circular pipe flange with central bore and 6-8 equally spaced perimeter bolt holes."""
    r_out = 0.44
    r_bore = float(rng.uniform(0.145, 0.165))
    r_pitch = 0.305
    n_bolts = int(rng.choice([6, 8]))
    r_bolt = 0.038 if n_bolts == 8 else 0.042
    phase = float(rng.uniform(0.0, 2.0 * np.pi / n_bolts))

    dx, dy = X - 0.5, Y - 0.5
    r = np.hypot(dx, dy)
    flange = (r <= r_out) & (r >= r_bore)

    for k in range(n_bolts):
        theta_k = phase + 2.0 * np.pi * k / n_bolts
        bx = 0.5 + r_pitch * np.cos(theta_k)
        by = 0.5 + r_pitch * np.sin(theta_k)
        flange &= (X - bx) ** 2 + (Y - by) ** 2 > r_bolt**2

    return _keep_largest_4connected(flange)


def _generate_slotted_brake_rotor(
    X: np.ndarray, Y: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Annular brake rotor with 6-8 angled cooling slots."""
    r_out = 0.445
    r_in = float(rng.uniform(0.15, 0.17))
    n_slots = int(rng.choice([6, 8]))
    phase = float(rng.uniform(0.0, 2.0 * np.pi / n_slots))
    tilt = float(np.deg2rad(rng.uniform(25.0, 35.0)))
    slot_half_w = 0.017
    slot_len = 0.14

    dx, dy = X - 0.5, Y - 0.5
    r = np.hypot(dx, dy)
    rotor = (r <= r_out) & (r >= r_in)

    r_mid = 0.305
    for k in range(n_slots):
        theta_k = phase + 2.0 * np.pi * k / n_slots
        sx = 0.5 + r_mid * np.cos(theta_k)
        sy = 0.5 + r_mid * np.sin(theta_k)
        slot = _rect_mask(X, Y, sx, sy, 0.5 * slot_len, slot_half_w, theta_k + tilt)
        rotor &= ~slot

    return _keep_largest_4connected(rotor)


def generate_geometry_mask(
    geometry_name: str,
    resolution: int,
    rng: np.random.Generator,
    domain_length: float = 1.0,
) -> np.ndarray:
    """Generate a validated binary mask (H, W) in {0.0, 1.0} for any ID or OOD geometry."""
    X, Y = make_grid(resolution, domain_length=domain_length)
    min_px = max(4, int(round(4 * resolution / 64.0)))

    for _ in range(25):
        if geometry_name == "rectangular_plate":
            solid = _generate_rectangular_plate(X, Y, rng)
        elif geometry_name == "circular_disk":
            solid = _generate_circular_disk(X, Y, rng)
        elif geometry_name == "l_t_bracket":
            solid = _generate_lt_bracket(X, Y, rng)
        elif geometry_name == "perforated_plate":
            solid = _generate_perforated_plate(X, Y, rng, resolution)
        elif geometry_name == "naca_4digit_airfoil":
            solid = _generate_naca_airfoil(X, Y, rng, resolution)
        elif geometry_name == "involute_spur_gear":
            solid = _generate_spur_gear(X, Y, rng, resolution)
        elif geometry_name == "multi_bolt_flange":
            solid = _generate_multi_bolt_flange(X, Y, rng)
        elif geometry_name == "slotted_brake_rotor":
            solid = _generate_slotted_brake_rotor(X, Y, rng)
        else:
            raise ValueError(f"Unknown geometry '{geometry_name}'")

        if is_single_4connected(solid) and has_min_wall_thickness(solid, min_px=min_px):
            return solid.astype(np.float32)

    raise RuntimeError(
        f"Failed to sample valid geometry '{geometry_name}' at resolution {resolution}"
    )


def generate_initial_temperature(
    mask_np: np.ndarray,
    source_category: str,
    rng: np.random.Generator,
    sharp_subtype: str | None = None,
    domain_length: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, str]:
    """Generate initial temperature T_0 strictly inside mask M = 1, peak in [0.8, 1.0].

    Args:
        mask_np: Binary mask (H, W).
        source_category: 'smooth_gaussian' or 'sharp_defect'.
        rng: NumPy RNG.
        sharp_subtype: Optional explicit sharp type ('rectangle', 'crack_slit', 'thermal_ring').

    Returns:
        (T0_tensor of shape (1, H, W), source_label)
    """
    H, W = mask_np.shape
    X, Y = make_grid(W, domain_length=domain_length)
    solid = mask_np > 0.5
    eroded = binary_erosion(solid, iterations=max(2, W // 32))
    interior_pts = np.argwhere(eroded if eroded.any() else solid)

    field = np.zeros((H, W), dtype=np.float64)

    if source_category == "smooth_gaussian":
        n_peaks = int(rng.integers(1, 5))
        for _ in range(n_peaks):
            r0, c0 = interior_pts[int(rng.integers(0, len(interior_pts)))]
            cx, cy = float(X[r0, c0]), float(Y[r0, c0])
            sx = float(rng.uniform(0.035, 0.085))
            sy = float(rng.uniform(0.035, 0.085))
            ang = float(rng.uniform(0.0, np.pi))
            amp = float(rng.uniform(0.5, 1.0))
            dx, dy = X - cx, Y - cy
            u = dx * np.cos(ang) + dy * np.sin(ang)
            v = -dx * np.sin(ang) + dy * np.cos(ang)
            field += amp * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
        label_str = "smooth_gaussian"

    elif source_category == "sharp_defect":
        subtype = sharp_subtype or str(rng.choice(SHARP_SOURCE_TYPES))
        n_feats = int(rng.integers(1, 3))
        for _ in range(n_feats):
            r0, c0 = interior_pts[int(rng.integers(0, len(interior_pts)))]
            cx, cy = float(X[r0, c0]), float(Y[r0, c0])
            amp = float(rng.uniform(0.6, 1.0))
            if subtype == "rectangle":
                hx = float(rng.uniform(0.035, 0.09))
                hy = float(rng.uniform(0.035, 0.09))
                ang = float(rng.uniform(0.0, np.pi))
                region = _rect_mask(X, Y, cx, cy, hx, hy, ang)
            elif subtype == "crack_slit":
                half_len = float(rng.uniform(0.08, 0.16))
                half_w = float(rng.uniform(1.1, 1.6)) / float(W)
                ang = float(rng.uniform(0.0, np.pi))
                region = _rect_mask(X, Y, cx, cy, half_len, half_w, ang)
            elif subtype == "thermal_ring":
                r_in = float(rng.uniform(0.045, 0.085))
                r_out = r_in + float(rng.uniform(0.032, 0.048))
                dist = np.hypot(X - cx, Y - cy)
                region = (dist >= r_in) & (dist <= r_out)
            else:
                raise ValueError(f"Unknown sharp_subtype '{subtype}'")
            field = np.maximum(field, amp * region.astype(np.float64))
        label_str = f"sharp_{subtype}"
    else:
        raise ValueError(f"Unknown source_category '{source_category}'")

    field *= solid.astype(np.float64)
    peak = float(field.max())
    if peak < 1e-8:
        # Fallback: guaranteed sharp 3x3 hot block at an interior solid pixel
        r0, c0 = interior_pts[0]
        r_lo, r_hi = max(0, r0 - 1), min(H, r0 + 2)
        c_lo, c_hi = max(0, c0 - 1), min(W, c0 + 2)
        field[r_lo:r_hi, c_lo:c_hi] = 1.0
        field *= solid.astype(np.float64)
        peak = float(field.max())

    target_peak = float(rng.uniform(0.8, 1.0))
    field = field * (target_peak / peak)
    return torch.from_numpy(field).to(dtype=dtype).unsqueeze(0), label_str
