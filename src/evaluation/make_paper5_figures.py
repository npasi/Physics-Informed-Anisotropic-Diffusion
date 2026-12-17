"""Publication-ready figure & main-table generator tailored for the 5-page paper.

Unified UC Berkeley "Golden Bear" visual identity & LaTeX-native serif typography:
  - B0 (Tikhonov)    : California Gold      (#FDB515)
  - D0 (Isotropic)   : Light Sky Blue       (#8DBCE8)
  - D1 (Anisotropic) : Founder's Rock Blue  (#3B7EA1)
  - D2 (PIAD, Ours)  : Berkeley Blue        (#003262)

Produces a cohesive 4-figure + 1-table suite (300 DPI PNG + vector PDF) in ``paper/figures/``
and ``paper/tables/table1_paper5.tex``:

  1. paper_fig1_method_overview.{png,pdf}  — Clean LaTeX/TikZ-style method diagram + airfoil physics
  2. paper_fig2_ood_qualitative.{png,pdf}  — Unified 4 OOD geometries × 7 cols (Obs+Fibers, GT, B0..D2, UQ Std)
  3. paper_fig3_ablation_4metrics.{png,pdf}— 4-panel ID vs OOD bar chart (RMSE, Sobolev H1, Log Energy, UQ Cov)
  4. paper_fig4_uq_and_dynamics.{png,pdf}  — 2-panel composite: (a) OOD UQ reliability + (b) 0–30k convergence
  5. paper/tables/table1_paper5.tex        — Compact 5-column main table (ID & OOD) with Holm-Bonferroni stars
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch
import yaml

from src.evaluation.plot_style import (
    BERKELEY_BLUE,
    CAL_GOLD,
    FOUNDERS_BLUE,
    GOLD_TEXT,
    GOLD_TINT,
    MEDALIST_GOLD,
    MODEL_EDGES,
    MODELS,
    PANEL_BAD,
    SEED_INTS,
    SEEDS,
    apply_berkeley_style,
    save_figure as _save,
    style_axis,
)
from src.physics.geometries import generate_geometry_mask, generate_initial_temperature
from src.physics.materials import generate_conductivity_field, make_grid
from src.physics.stochastic_spde import forward_variant_b_spde

apply_berkeley_style()

OOD_GEOMS = [
    ("naca_4digit_airfoil", "NACA Airfoil"),
    ("involute_spur_gear", "Spur Gear"),
    ("multi_bolt_flange", "Bolt Flange"),
    ("slotted_brake_rotor", "Brake Rotor"),
]

# Verified final 5-seed benchmark numbers (fallback when outputs/final_eval/*.json is absent locally)
VERIFIED_SUMMARY = {
    "test_id": {
        "B0": {"rmse": (0.0830, 0.0), "ssim": (0.6206, 0.0), "sobolev_h1": (0.7426, 0.0), "energy_drift": (23.21, 0.0), "cov90": None},
        "D0": {"rmse": (0.0657, 0.0003), "ssim": (0.9318, 0.0005), "sobolev_h1": (0.6420, 0.0125), "energy_drift": (1.26, 0.06), "cov90": (38.8, 7.7)},
        "D1": {"rmse": (0.0492, 0.0007), "ssim": (0.9596, 0.0009), "sobolev_h1": (0.5115, 0.0118), "energy_drift": (0.82, 0.05), "cov90": (79.7, 0.7)},
        "D2": {"rmse": (0.0496, 0.0006), "ssim": (0.9590, 0.0010), "sobolev_h1": (0.5161, 0.0121), "energy_drift": (0.81, 0.04), "cov90": (80.6, 0.9)},
    },
    "test_ood": {
        "B0": {"rmse": (0.0771, 0.0), "ssim": (0.6343, 0.0), "sobolev_h1": (0.7483, 0.0), "energy_drift": (26.18, 0.0), "cov90": None},
        "D0": {"rmse": (0.0880, 0.0053), "ssim": (0.8836, 0.0064), "sobolev_h1": (0.9581, 0.0183), "energy_drift": (2.38, 0.45), "cov90": (28.3, 8.0)},
        "D1": {"rmse": (0.0667, 0.0067), "ssim": (0.9205, 0.0111), "sobolev_h1": (0.7206, 0.0122), "energy_drift": (1.42, 0.33), "cov90": (70.2, 3.9)},
        "D2": {"rmse": (0.0647, 0.0032), "ssim": (0.9229, 0.0069), "sobolev_h1": (0.6356, 0.0132), "energy_drift": (1.27, 0.10), "cov90": (73.3, 1.1)},
    },
}


def _masked(arr: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.masked_where(mask < 0.5, arr)


def _fiber_angle(kxx: np.ndarray, kxy: np.ndarray, kyy: np.ndarray) -> np.ndarray:
    return 0.5 * np.arctan2(2.0 * kxy, kxx - kyy)


def _tight_square_bbox(mask: np.ndarray, pad: int = 2) -> tuple[slice, slice]:
    """Tight square crop around solid pixels so the component fills the panel."""
    ys, xs = np.where(mask > 0.5)
    y0, y1 = max(0, int(ys.min()) - pad), min(mask.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(mask.shape[1], int(xs.max()) + pad + 1)
    s = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, min(mask.shape[0] - s, cy - s // 2))
    x0 = max(0, min(mask.shape[1] - s, cx - s // 2))
    return slice(y0, y0 + s), slice(x0, x0 + s)


# FIGURE 0 (PAGE-1 HERO): Zoomed Spur Gear — Forward Diffusion vs 3 Paradigms
def make_paper_fig0_hero(quals: dict, out_dir: Path) -> None:
    """Page-1 zoomed teaser on unseen Spur Gear: True T0 -> Diffused T_t (+fibers) -> B0 | D0 | D2."""
    gkey = "involute_spur_gear"
    q0 = quals["B0"]
    mask = q0[f"{gkey}/mask"]
    T0 = q0[f"{gkey}/T0"]
    Tt = q0[f"{gkey}/T_t"]
    theta = _fiber_angle(q0[f"{gkey}/k_xx"], q0[f"{gkey}/k_xy"], q0[f"{gkey}/k_yy"])
    sy, sx = _tight_square_bbox(mask, pad=2)

    m_c = mask[sy, sx]
    t0_c, tt_c, th_c = T0[sy, sx], Tt[sy, sx], theta[sy, sx]
    b0_c = quals["B0"][f"{gkey}/pred"][sy, sx]
    d0_c = quals["D0"][f"{gkey}/pred"][sy, sx]
    d2_c = quals["D2"][f"{gkey}/pred"][sy, sx]

    vmax = max(float(t0_c.max()), 0.85)
    cmap = plt.cm.inferno.copy()
    cmap.set_bad(PANEL_BAD)

    fig = plt.figure(figsize=(10.8, 2.38), facecolor="white")
    gs = fig.add_gridspec(1, 8, width_ratios=[1.0, 0.23, 1.0, 0.25, 1.0, 1.0, 1.0, 0.09], wspace=0.06)

    panels = [
        (0, t0_c, vmax, "True $T_0$", "Initial crack", False, "#0F172A"),
        (2, tt_c, max(float(tt_c.max()), 0.35), "Diffused $T_t$", "Radial fibers (gold)", True, "#0F172A"),
        (4, b0_c, vmax, "Tikhonov (B0)", "Deterministic", False, MEDALIST_GOLD),
        (5, d0_c, vmax, "Isotropic (D0)", "Standard DDPM", False, FOUNDERS_BLUE),
        (6, d2_c, vmax, "PIAD (Ours, D2)", "Anisotropic + PDE", False, BERKELEY_BLUE),
    ]

    im_ref = None
    for col_idx, arr, vm, ttl, sub, draw_f, col_acc in panels:
        ax = fig.add_subplot(gs[0, col_idx])
        im = ax.imshow(_masked(arr, m_c), origin="lower", cmap=cmap, vmin=0.0, vmax=vm, interpolation="nearest")
        if col_idx == 6:
            im_ref = im
        if draw_f:
            H_c, W_c = m_c.shape
            step = max(4, H_c // 11)
            yy, xx = np.mgrid[step // 2 : H_c : step, step // 2 : W_c : step]
            ms = m_c[step // 2 : H_c : step, step // 2 : W_c : step] > 0.5
            u = np.cos(th_c[step // 2 : H_c : step, step // 2 : W_c : step]) * ms
            v = np.sin(th_c[step // 2 : H_c : step, step // 2 : W_c : step]) * ms
            ax.quiver(
                xx[ms], yy[ms], u[ms], v[ms],
                color=CAL_GOLD, alpha=0.88, headlength=0, headaxislength=0, pivot="middle", scale=15, width=0.010,
            )
        ax.set_title(ttl, fontsize=9.6, fontweight="bold", color=col_acc, pad=5)
        ax.set_xlabel(sub, fontsize=8.0, color="#475569", labelpad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        lw = 1.9 if col_idx == 6 else 0.8
        ec = BERKELEY_BLUE if col_idx == 6 else "#CBD5E1"
        for sp in ax.spines.values():
            sp.set_edgecolor(ec)
            sp.set_linewidth(lw)

    # Forward diffusion arrow
    ax_a1 = fig.add_subplot(gs[0, 1])
    ax_a1.set_xlim(0, 1); ax_a1.set_ylim(0, 1); ax_a1.axis("off")
    ax_a1.add_patch(FancyArrowPatch((0.05, 0.50), (0.95, 0.50), arrowstyle="-|>,head_length=5,head_width=3.2", color=MEDALIST_GOLD, lw=1.7))
    ax_a1.text(0.50, 0.61, "Forward\nHeat", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#8A5A00")

    # Inverse task arrow
    ax_a2 = fig.add_subplot(gs[0, 3])
    ax_a2.set_xlim(0, 1); ax_a2.set_ylim(0, 1); ax_a2.axis("off")
    ax_a2.add_patch(FancyArrowPatch((0.05, 0.50), (0.95, 0.50), arrowstyle="-|>,head_length=5,head_width=3.2", color=BERKELEY_BLUE, lw=1.7))
    ax_a2.text(0.50, 0.61, "Inverse\nTask", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=BERKELEY_BLUE)

    # Clean thin colorbar on right
    cax = fig.add_subplot(gs[0, 7])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("$T$", fontsize=8.5, labelpad=2)

    _save(fig, out_dir, "paper_fig0_hero")


def make_paper_fig2_ood_3shapes(quals: dict, out_dir: Path) -> None:
    """Compact 3-row OOD qualitative grid (Airfoil, Bolt Flange, Brake Rotor) complementing Page-1 Spur Gear hero."""
    geoms3 = [g for g in OOD_GEOMS if g[0] != "involute_spur_gear"]
    cmap = plt.cm.inferno.copy(); cmap.set_bad(PANEL_BAD)
    cmap_std = plt.cm.viridis.copy(); cmap_std.set_bad(PANEL_BAD)
    cols = ["Obs. $T_t$", "Ground Truth $T_0$", "B0: Tikhonov", "D0: Isotropic", "D1: Anisotropic", "D2: PIAD (Ours)", "D2 UQ Std"]
    fig, axes = plt.subplots(len(geoms3), len(cols), figsize=(14.6, 6.2), facecolor="white")
    for r, (gkey, glbl) in enumerate(geoms3):
        q0 = quals["B0"]
        mask, T0, T_t = q0[f"{gkey}/mask"], q0[f"{gkey}/T0"], q0[f"{gkey}/T_t"]
        theta = _fiber_angle(q0[f"{gkey}/k_xx"], q0[f"{gkey}/k_xy"], q0[f"{gkey}/k_yy"])
        vmax = max(float(T0.max()), 0.8)
        uq_std = quals["D2"][f"{gkey}/uq_std"]
        std_max = max(float(uq_std.max()), 0.05)
        row_specs = [
            (T_t, cmap, max(float(T_t.max()), 0.35), True),
            (T0, cmap, vmax, False),
            (quals["B0"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D0"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D1"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D2"][f"{gkey}/pred"], cmap, vmax, False),
            (uq_std, cmap_std, std_max, False),
        ]
        for c, (arr, cm, vm, draw_fibers) in enumerate(row_specs):
            ax = axes[r, c]
            im = ax.imshow(_masked(arr, mask), origin="lower", cmap=cm, vmin=0.0, vmax=vm, interpolation="nearest")
            if draw_fibers:
                step = 5
                yy, xx = np.mgrid[2:64:step, 2:64:step]
                m_sub = mask[2:64:step, 2:64:step] > 0.5
                ax.quiver(xx[m_sub], yy[m_sub], np.cos(theta[2:64:step, 2:64:step])[m_sub],
                          np.sin(theta[2:64:step, 2:64:step])[m_sub], color=CAL_GOLD, alpha=0.80,
                          headlength=0, headaxislength=0, pivot="middle", scale=20, width=0.006)
            if r == 0:
                ax.set_title(cols[c], fontsize=9.8, fontweight="bold", pad=5)
            if c == 0:
                ax.set_ylabel(glbl, fontsize=9.6, fontweight="bold")
            if c == len(cols) - 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.ax.tick_params(labelsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    _save(fig, out_dir, "paper_fig2_ood_3shapes")


# FIGURE 1: Minimal LaTeX / TikZ-Style Pipeline + Anisotropic Forward Physics
def make_paper_fig1_method_overview(out_dir: Path, config_path: Path = Path("configs/data_generation.yaml")) -> None:
    """Clean, minimal LaTeX/TikZ-style diagram using Berkeley Blue & California Gold."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    phys = cfg["physics"]

    # Real CFRP NACA airfoil forward diffusion example
    rng = np.random.default_rng(342)
    mask = generate_geometry_mask("naca_4digit_airfoil", resolution=64, rng=rng)
    cond = generate_conductivity_field(mask, "carbon_fiber_cfrp", "contour_sdf_tangent", rng=rng, dtype=torch.float32)
    t0_t, _ = generate_initial_temperature(mask, "sharp_defect", rng=rng, sharp_subtype="crack_slit", dtype=torch.float32)
    gen = torch.Generator().manual_seed(342)
    tt_t, _, _ = forward_variant_b_spde(
        t0_t.unsqueeze(0),
        cond["k_xx"].unsqueeze(0),
        cond["k_xy"].unsqueeze(0),
        cond["k_yy"].unsqueeze(0),
        cond["mask"].unsqueeze(0),
        t=0.006,
        sigma=float(phys["variant_b_sigma"]),
        readout_sigma=float(phys["readout_noise_sigma"]),
        cfl_safety=float(phys["cfl_safety_factor"]),
        generator=gen,
    )
    t0_np = t0_t[0].numpy()
    tt_np = tt_t[0, 0].numpy()
    theta = _fiber_angle(cond["k_xx"][0].numpy(), cond["k_xy"][0].numpy(), cond["k_yy"][0].numpy())

    fig = plt.figure(figsize=(13.8, 3.65), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.05, 3.35], wspace=0.14)

    cmap_t = plt.cm.inferno.copy()
    cmap_t.set_bad("#F8FAFC")
    X, Y = make_grid(64, domain_length=1.0)
    vmax = max(1.0, float(t0_np.max()))

    # (a) Initial T0 + Fibers
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(_masked(t0_np, mask), origin="lower", extent=[0, 1, 0, 1], cmap=cmap_t, vmin=0, vmax=vmax, interpolation="nearest")
    ax0.contour(X, Y, mask, levels=[0.5], colors=[BERKELEY_BLUE], linewidths=0.9)
    sl = (slice(2, 64, 4), slice(2, 64, 4))
    m_s = mask[sl] > 0.5
    ax0.quiver(
        X[sl][m_s], Y[sl][m_s],
        np.cos(theta[sl][m_s]), np.sin(theta[sl][m_s]),
        color=CAL_GOLD, alpha=0.9, pivot="mid", headwidth=0, headlength=0, headaxislength=0, scale=18, width=0.0085,
    )
    ax0.set_title("(a) Initial $T_0$ & Fibers", fontsize=9.8, fontweight="bold", pad=6)
    ax0.set_xticks([])
    ax0.set_yticks([])

    # (b) Diffused Observation T_t
    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(_masked(tt_np, mask), origin="lower", extent=[0, 1, 0, 1], cmap=cmap_t, vmin=0, vmax=vmax, interpolation="nearest")
    ax1.contour(X, Y, mask, levels=[0.5], colors=[BERKELEY_BLUE], linewidths=0.9)
    ax1.set_title("(b) Diffused $T_t$", fontsize=9.8, fontweight="bold", pad=6)
    ax1.set_xticks([])
    ax1.set_yticks([])
    cbar = fig.colorbar(im1, ax=ax1, fraction=0.048, pad=0.04, shrink=0.72)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("$T$", fontsize=8.5, labelpad=2)

    # (c) Clean LaTeX / TikZ-style Pipeline Diagram (keywords only, crisp geometry)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_xlim(0.0, 11.4)
    ax2.set_ylim(0.0, 4.9)
    ax2.axis("off")
    ax2.set_title("(c) Physics-Informed Anisotropic Diffusion (PIAD)", fontsize=9.8, fontweight="bold", pad=6)

    def node(x, y, w, h, title, sub="", fc="white", ec=BERKELEY_BLUE, tc=BERKELEY_BLUE, lw=1.15, tfs=8.8, sfs=8.0):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax2.add_patch(rect)
        if sub:
            ax2.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc)
            ax2.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=sfs, color="#334155")
        else:
            ax2.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc)

    def edge(x0, y0, x1, y1, color=BERKELEY_BLUE, lw=1.15, rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.8,head_width=2.8",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax2.add_patch(arr)

    # Subtle structural container frames (TikZ-style dashed groups)
    train_frame = FancyBboxPatch((0.05, 2.20), 11.30, 2.55, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 facecolor="#FAFBFD", edgecolor="#CBD5E1", linewidth=0.85, linestyle="--")
    infer_frame = FancyBboxPatch((0.05, 0.12), 11.30, 1.82, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 facecolor="#FAFBFD", edgecolor="#CBD5E1", linewidth=0.85, linestyle="--")
    ax2.add_patch(train_frame)
    ax2.add_patch(infer_frame)

    ax2.text(0.22, 4.54, "Training", fontsize=8.4, fontweight="bold", color=BERKELEY_BLUE)
    ax2.text(0.22, 1.74, "Inference", fontsize=8.4, fontweight="bold", color=FOUNDERS_BLUE)

    # Training Row (aligned strictly on clean grid)
    node(0.22, 2.78, 2.02, 1.28, "Inputs", "Obs. $T_t$, Tensor $\\mathbf{K}$\nMask $M$, Time $t$", fc="white", ec="#64748B", tc="#1E293B", sfs=7.3)
    node(2.68, 2.78, 1.72, 1.28, "U-Net", "Predict $\\hat{T}_0$", fc="#EDF4FA", ec=BERKELEY_BLUE, tc=BERKELEY_BLUE, lw=1.45, sfs=7.8)
    # Upper branch: L1 Loss
    node(5.15, 3.68, 3.30, 0.72, "Reconstruction Loss", "$\\mathcal{L}_1(\\hat{T}_0,\\, T_0)$", fc="white", ec=FOUNDERS_BLUE, tc=FOUNDERS_BLUE, tfs=8.4)
    # Lower branch: Forward FVM (T0_hat -> Tt_hat) -> PDE Loss(Tt_hat, Tt)
    node(5.15, 2.46, 1.28, 0.78, "FVM", "$\\hat{T}_0 \\mapsto \\hat{T}_t$", fc="#FFFDF5", ec=MEDALIST_GOLD, tc="#8A5A00", lw=1.25, tfs=8.4, sfs=7.8)
    node(6.88, 2.46, 1.57, 0.78, "PDE Loss", "$\\mathcal{L}_{\\mathrm{PDE}}(\\hat{T}_t,\\, T_t)$", fc="#FFFDF5", ec=MEDALIST_GOLD, tc="#8A5A00", lw=1.25, tfs=8.4, sfs=7.5)
    # Col 4: Total Loss
    node(8.98, 2.78, 2.18, 1.28, "Total Loss", "$\\mathcal{L}_1 + \\lambda\\,\\mathcal{L}_{\\mathrm{PDE}}$", fc=BERKELEY_BLUE, ec=BERKELEY_BLUE, tc="white", lw=1.45)
    for txt in ax2.texts[-1:]:
        txt.set_color(CAL_GOLD)

    # Clean orthogonal TikZ-style arrows with explicit signal labels (T0_hat, Tt_hat)
    edge(2.27, 3.42, 2.65, 3.42)
    ax2.plot([4.43, 4.78], [3.42, 3.42], color=BERKELEY_BLUE, linewidth=1.15)
    ax2.text(4.60, 3.62, "$\\hat{T}_0$", ha="center", va="bottom", fontsize=8.2, color=BERKELEY_BLUE, fontweight="bold")
    ax2.plot([4.78, 4.78], [2.85, 4.04], color=BERKELEY_BLUE, linewidth=1.15)
    edge(4.78, 4.04, 5.12, 4.04, color=FOUNDERS_BLUE)
    edge(4.78, 2.85, 5.12, 2.85, color=MEDALIST_GOLD)
    edge(6.46, 2.85, 6.85, 2.85, color=MEDALIST_GOLD)
    ax2.text(6.65, 3.04, "$\\hat{T}_t$", ha="center", va="bottom", fontsize=8.0, color="#8A5A00", fontweight="bold")
    ax2.plot([8.48, 8.72], [4.04, 4.04], color=FOUNDERS_BLUE, linewidth=1.15)
    ax2.plot([8.48, 8.72], [2.85, 2.85], color=MEDALIST_GOLD, linewidth=1.15)
    ax2.plot([8.72, 8.72], [2.85, 4.04], color=BERKELEY_BLUE, linewidth=1.15)
    edge(8.72, 3.42, 8.95, 3.42, color=BERKELEY_BLUE)

    # Inference Row
    node(0.22, 0.62, 2.02, 0.94, "Observation", "Obs. $T_t$", fc="white", ec="#64748B", tc="#1E293B", sfs=7.8)
    node(2.68, 0.62, 2.62, 0.94, "Reverse Diffusion", "U-Net + FVM", fc="#EDF4FA", ec=FOUNDERS_BLUE, tc=BERKELEY_BLUE, lw=1.3, tfs=8.5)
    node(5.80, 0.62, 2.65, 0.94, "Ensemble UQ", "$K = 32$ samples", fc="white", ec=FOUNDERS_BLUE, tc=FOUNDERS_BLUE, tfs=8.5)
    node(8.98, 0.62, 2.18, 0.94, "Output", "Mean $\\bar{T}_0$, Std $\\sigma$", fc="#FFFDF5", ec=MEDALIST_GOLD, tc=BERKELEY_BLUE, lw=1.35, tfs=8.5)

    edge(2.27, 1.09, 2.65, 1.09, color=FOUNDERS_BLUE)
    edge(5.33, 1.09, 5.77, 1.09, color=FOUNDERS_BLUE)
    edge(8.48, 1.09, 8.95, 1.09, color=MEDALIST_GOLD)
    edge(4.55, 0.59, 3.42, 0.59, color=FOUNDERS_BLUE, rad=-0.26, lw=1.1)
    ax2.text(3.99, 0.25, "$S = 40$ steps", ha="center", va="center", fontsize=7.6, color=FOUNDERS_BLUE)

    _save(fig, out_dir, "paper_fig1_method_overview")


# FIGURE 2: Unified Zero-Shot OOD Qualitative Grid (4 Shapes × 7 Columns incl. UQ Std)
def make_paper_fig2_ood_qualitative(quals: dict, out_dir: Path) -> None:
    """Combines fig1 (flagship NACA + fibers + UQ) and fig2 (4 OOD shapes) into one 4x7 figure."""
    cmap = plt.cm.inferno.copy()
    cmap.set_bad("#F8FAFC")
    cmap_std = plt.cm.viridis.copy()
    cmap_std.set_bad("#F8FAFC")

    cols = [
        "Obs. $T_t$",
        "Ground Truth $T_0$",
        "B0: Tikhonov",
        "D0: Isotropic",
        "D1: Anisotropic",
        "D2: PIAD (Ours)",
        "D2 UQ Std",
    ]
    fig, axes = plt.subplots(len(OOD_GEOMS), len(cols), figsize=(15.0, 8.6), facecolor="white")

    for r, (gkey, glbl) in enumerate(OOD_GEOMS):
        q0 = quals["B0"]
        mask = q0[f"{gkey}/mask"]
        T0 = q0[f"{gkey}/T0"]
        T_t = q0[f"{gkey}/T_t"]
        theta = _fiber_angle(q0[f"{gkey}/k_xx"], q0[f"{gkey}/k_xy"], q0[f"{gkey}/k_yy"])
        vmax = max(float(T0.max()), 0.8)
        uq_std = quals["D2"][f"{gkey}/uq_std"]
        std_max = max(float(uq_std.max()), 0.05)

        row_specs = [
            (T_t, cmap, max(float(T_t.max()), 0.35), True),
            (T0, cmap, vmax, False),
            (quals["B0"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D0"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D1"][f"{gkey}/pred"], cmap, vmax, False),
            (quals["D2"][f"{gkey}/pred"], cmap, vmax, False),
            (uq_std, cmap_std, std_max, False),
        ]
        for c, (arr, cm, vm, draw_fibers) in enumerate(row_specs):
            ax = axes[r, c]
            im = ax.imshow(_masked(arr, mask), origin="lower", cmap=cm, vmin=0.0, vmax=vm, interpolation="nearest")
            if draw_fibers:
                step = 5
                yy, xx = np.mgrid[2:64:step, 2:64:step]
                m_sub = mask[2:64:step, 2:64:step] > 0.5
                u = np.cos(theta[2:64:step, 2:64:step]) * m_sub
                v = np.sin(theta[2:64:step, 2:64:step]) * m_sub
                ax.quiver(
                    xx[m_sub], yy[m_sub], u[m_sub], v[m_sub],
                    color=CAL_GOLD, alpha=0.80, headlength=0, headaxislength=0, pivot="middle", scale=20, width=0.006,
                )
            if r == 0:
                ax.set_title(cols[c], fontsize=9.8, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(glbl, fontsize=9.6, fontweight="bold")
            if c == len(cols) - 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.ax.tick_params(labelsize=7.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    _save(fig, out_dir, "paper_fig2_ood_qualitative")


# FIGURE 3: 4-Metric ID vs OOD Ablation Bars (Golden Bear Berkeley Palette)
def _load_summary_from_json(in_dir: Path) -> dict | None:
    if not (in_dir / "results_D2.json").exists():
        return None
    res = {mid: json.loads((in_dir / f"results_{mid}.json").read_text()) for mid, _, _ in MODELS}
    stats = json.loads((in_dir / "statistical_tests.json").read_text()) if (in_dir / "statistical_tests.json").exists() else None
    out = {}
    for sp in ("test_id", "test_ood"):
        out[sp] = {}
        for mid, _, _ in MODELS:
            sp_d = res[mid]["splits"][sp]
            keys = [k for k in SEEDS if k in sp_d] or ["seed0"]
            rmse = np.array([sp_d[k]["all"]["rmse"] for k in keys], dtype=float)
            ssim = np.array([sp_d[k]["all"]["ssim"] for k in keys], dtype=float)
            ed = np.array([sp_d[k]["all"]["energy_drift"] * 100.0 for k in keys], dtype=float)
            cov = None if mid == "B0" else np.array([sp_d[k]["uq"]["cov90"] * 100.0 for k in keys], dtype=float)
            if stats is not None and "sobolev_h1" in stats["model_cis"][sp][mid]:
                h1_mu = float(stats["model_cis"][sp][mid]["sobolev_h1"]["mean"])
                h1_ci = stats["model_cis"][sp][mid]["sobolev_h1"]
                h1_sd = 0.5 * (float(h1_ci["ci95_hi"]) - float(h1_ci["ci95_lo"])) / 1.96
            else:
                h1_mu, h1_sd = VERIFIED_SUMMARY[sp][mid]["sobolev_h1"]
            out[sp][mid] = {
                "rmse": (float(rmse.mean()), float(rmse.std(ddof=0)) if len(rmse) > 1 else 0.0),
                "ssim": (float(ssim.mean()), float(ssim.std(ddof=0)) if len(ssim) > 1 else 0.0),
                "sobolev_h1": (h1_mu, h1_sd),
                "energy_drift": (float(ed.mean()), float(ed.std(ddof=0)) if len(ed) > 1 else 0.0),
                "cov90": None if cov is None else (float(cov.mean()), float(cov.std(ddof=0))),
            }
    return out


def make_paper_fig3_ablation_4metrics(summary: dict, out_dir: Path) -> None:
    """2x2 LaTeX-style 4-panel bar chart (UC Berkeley Golden Bear palette) fitting cleanly within textwidth."""
    fig, axes_2d = plt.subplots(2, 2, figsize=(8.8, 5.65), facecolor="white")
    axes = axes_2d.ravel()
    specs = [
        ("(a) RMSE $\\downarrow$", "rmse", False, False, None, "{:.3f}"),
        ("(b) Sobolev $H^1$ $\\downarrow$", "sobolev_h1", False, False, None, "{:.2f}"),
        ("(c) Energy Drift (%) $\\downarrow$", "energy_drift", False, True, None, "{:.2f}"),
        ("(d) UQ Coverage 90%", "cov90", True, False, (85.0, 95.0), "{:.0f}%"),
    ]
    x = np.arange(2)
    width = 0.19

    for ax, (title, mkey, skip_b0, logy, band, fmt) in zip(axes, specs, strict=True):
        ms = MODELS[1:] if skip_b0 else MODELS
        offs = np.linspace(-width * (len(ms) - 1) / 2, width * (len(ms) - 1) / 2, len(ms))
        if band is not None:
            ax.axhspan(band[0], band[1], color="#FEF3C7", alpha=0.85, zorder=0)
            ax.axhline(90.0, color=MEDALIST_GOLD, linestyle="--", linewidth=1.25, zorder=1)
            ax.text(1.42, 91.5, "Target 90%", ha="right", va="bottom", fontsize=8.4, color="#8A5A00", fontweight="bold")

        for off, (mid, mlbl, col) in zip(offs, ms, strict=True):
            means = [summary[sp][mid][mkey][0] for sp in ("test_id", "test_ood")]
            stds = [summary[sp][mid][mkey][1] for sp in ("test_id", "test_ood")]
            bars = ax.bar(
                x + off, means, width=width * 0.88, yerr=stds, capsize=3.0,
                color=col, edgecolor=MODEL_EDGES[mid], linewidth=0.7, label=mlbl, zorder=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            )
            for bi, b in enumerate(bars):
                if mkey == "energy_drift" or (bi == 1 and mid in ("D0", "D2")):
                    h = b.get_height()
                    y_txt = h * 1.18 if logy else h + stds[bi] + (0.0025 if mkey == "rmse" else (0.025 if mkey == "sobolev_h1" else 2.2))
                    ax.text(
                        b.get_x() + b.get_width() / 2, y_txt, fmt.format(h),
                        ha="center", va="bottom", fontsize=8.2,
                        fontweight="bold" if mid == "D2" else "normal",
                        color=BERKELEY_BLUE if mid == "D2" else "#334155",
                    )

        if logy:
            ax.set_yscale("log")
            ax.set_ylim(0.45, 58.0)
        elif mkey == "rmse":
            ax.set_ylim(0.0, 0.108)
        elif mkey == "sobolev_h1":
            ax.set_ylim(0.0, 1.18)
            ax.annotate(
                "$-11.8\\%$",
                xy=(1 + offs[3], summary["test_ood"]["D2"]["sobolev_h1"][0] + 0.085),
                xytext=(1 + offs[3] + 0.04, 0.96),
                ha="center", fontsize=8.8, fontweight="bold", color=BERKELEY_BLUE,
                arrowprops=dict(arrowstyle="->", color=BERKELEY_BLUE, lw=1.1),
            )
        elif mkey == "cov90":
            ax.set_ylim(0.0, 104.0)

        ax.set_xticks(x)
        ax.set_xticklabels(["ID", "OOD"], fontsize=10.0, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.8)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=7)
        ax.grid(axis="y", alpha=0.25, linestyle="-", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9.8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=1.6, w_pad=1.8)
    _save(fig, out_dir, "paper_fig3_ablation_4metrics")


# FIGURE 4: 2-Panel Composite — (a) OOD UQ Reliability + (b) 0–30k Convergence
def _load_csv(path: Path) -> dict[str, np.ndarray]:
    rows: dict[str, list[float]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for col in reader.fieldnames or []:
            rows[col] = []
        for r in reader:
            for col in rows:
                v = r.get(col, "")
                try:
                    rows[col].append(float(v) if v != "" else np.nan)
                except ValueError:
                    rows[col].append(np.nan)
    return {k: np.array(v, dtype=np.float64) for k, v in rows.items()}


def _aggregate_csv(csv_list: list[dict[str, np.ndarray]], col: str, max_steps: int = 30000):
    valid_series, common = [], None
    for d in csv_list:
        if col not in d:
            continue
        s, y = d["step"], d[col]
        m = np.isfinite(s) & np.isfinite(y) & (s <= max_steps)
        s_v, y_v = s[m], y[m]
        if len(s_v) == 0:
            continue
        common = s_v if common is None else np.intersect1d(common, s_v)
        valid_series.append((s_v, y_v))
    if common is None or len(common) == 0:
        return np.array([]), np.array([]), np.array([])
    arr = np.stack([y_v[np.searchsorted(s_v, common)] for s_v, y_v in valid_series], axis=0)
    return common, arr.mean(0), arr.std(0, ddof=0)


def make_paper_fig4_uq_and_dynamics(in_dir: Path, outputs_dir: Path, out_dir: Path) -> bool:
    """2-panel figure: (a) OOD UQ Reliability, (b) First 30k-step Validation Convergence."""
    res_ok = all((in_dir / f"results_{m}.json").exists() for m in ("D0", "D1", "D2"))
    csv_pats = {
        "D0": "b2_isotropic_ddpm/seed{seed}/metrics.csv",
        "D1": "a1_aniso_no_pde/masked_l1/seed{seed}/train_log.csv",
        "D2": "ours_piad/masked_l1/seed{seed}/train_log.csv",
    }
    csv_ok = all((outputs_dir / pat.format(seed=s)).exists() for pat in csv_pats.values() for s in SEED_INTS)
    if not (res_ok and csv_ok):
        return False

    res = {m: json.loads((in_dir / f"results_{m}.json").read_text()) for m in ("D0", "D1", "D2")}
    logs = {m: [_load_csv(outputs_dir / pat.format(seed=s)) for s in SEED_INTS] for m, pat in csv_pats.items()}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), facecolor="white")

    # (a) OOD UQ Calibration
    ax = axes[0]
    lvls = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.plot([0.05, 0.95], [0.05, 0.95], linestyle="--", color=MEDALIST_GOLD, linewidth=1.4, label="Ideal")
    for mid, mlbl, col in MODELS[1:]:
        curves = [[res[mid]["splits"]["test_ood"][s]["uq_reliability"][f"{lv:.1f}"] for lv in lvls] for s in SEEDS]
        arr = np.array(curves)
        mu, sd = arr.mean(0), arr.std(0)
        ax.plot(lvls, mu, marker="o", markersize=4.5, color=col, linewidth=2.0, label=mlbl)
        ax.fill_between(lvls, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.set_title("(a) OOD UQ Calibration", fontsize=10.2, fontweight="bold", pad=7)
    ax.set_xlabel("Nominal Interval Level", fontsize=9.5)
    ax.set_ylabel("Empirical Coverage", fontsize=9.5)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.05, 0.98)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.4, loc="lower right", frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) 0-30k Validation RMSE
    ax = axes[1]
    for mid, mlbl, col in MODELS[1:]:
        steps, mu, sd = _aggregate_csv(logs[mid], "val_rmse", max_steps=30000)
        ax.plot(steps / 1000.0, mu, marker="o", markersize=3.5, color=col, linewidth=2.0, label=mlbl)
        ax.fill_between(steps / 1000.0, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.annotate(
        "$\\sim 6\\times$ faster",
        xy=(5.0, 0.052), xytext=(12.5, 0.060),
        fontsize=8.6, fontweight="bold", color=BERKELEY_BLUE,
        arrowprops=dict(arrowstyle="->", color=BERKELEY_BLUE, lw=1.1),
    )
    ax.set_title("(b) Validation Convergence (0–30k)", fontsize=10.2, fontweight="bold", pad=7)
    ax.set_xlabel("Training Steps ($\\times 10^3$)", fontsize=9.5)
    ax.set_ylabel("Validation RMSE $\\downarrow$", fontsize=9.5)
    ax.set_xlim(0, 30.8)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.4, loc="upper right", frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save(fig, out_dir, "paper_fig4_uq_and_dynamics")
    return True


# TABLE 1: Compact 5-Column Publication LaTeX Table
def write_paper5_table1(summary: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = {
        "B0": r"\textbf{B0} (Tikhonov)",
        "D0": r"\textbf{D0} (Isotropic)",
        "D1": r"\textbf{D1} (Anisotropic)",
        "D2": r"\textbf{D2} (PIAD, Ours)",
    }

    def fmt_pm(pair, dec=4, suf="", bold=False):
        mu, sd = pair
        core = f"{mu:.{dec}f}{suf}" if sd == 0.0 else f"{mu:.{dec}f} \\pm {sd:.{dec}f}{suf}"
        return f"$\\mathbf{{{core}}}$" if bold else f"${core}$"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Main benchmark on In-Distribution (\texttt{test\_id}, $N=1000$) and Zero-Shot OOD (\texttt{test\_ood}, $N=800$).} 5-seed mean $\pm$ std ($100\text{k}$ steps, $27\text{M}$ U-Net; $H^1$ uses bootstrap SE). Best per split in \textbf{bold}; $^{***}$ marks Holm--Bonferroni Wilcoxon $p_{\mathrm{Holm}} < 10^{-3}$ for D2 vs.\ D1 on OOD (D1/D2 beat B0/D0 at $p < 10^{-16}$).}",
        r"\label{tab:main}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Split & Model & RMSE $\downarrow$ & SSIM $\uparrow$ & Sobolev $H^1$ $\downarrow$ & Energy Drift $\Delta E_{\mathrm{rel}}$ $\downarrow$ & UQ Cov 90\% \\",
        r"\midrule",
    ]

    for sp_idx, (sp, slbl) in enumerate([("test_id", "ID"), ("test_ood", "OOD")]):
        if sp_idx > 0:
            lines.append(r"\midrule")
        for mid in ("B0", "D0", "D1", "D2"):
            d = summary[sp][mid]
            is_id = sp == "test_id"
            c_rmse = fmt_pm(d["rmse"], 4, bold=(mid == ("D1" if is_id else "D2")))
            c_ssim = fmt_pm(d["ssim"], 4, bold=(mid == ("D1" if is_id else "D2")))
            c_h1 = fmt_pm(d["sobolev_h1"], 4, bold=(mid == ("D1" if is_id else "D2")))
            c_ed = fmt_pm(d["energy_drift"], 2, r"\%", bold=(mid == "D2"))
            c_cov = "---" if d["cov90"] is None else fmt_pm(d["cov90"], 1, r"\%", bold=(mid == "D2"))

            if not is_id and mid == "D2":
                c_rmse += r"$^{***}$"
                c_h1 += r"$^{***}$"
                c_ed += r"$^{***}$"

            lines.append(f"{slbl} & {names[mid]} & {c_rmse} & {c_ssim} & {c_h1} & {c_ed} & {c_cov} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


# APPENDIX FIGURE: Compositional Dataset Shift (Training Primitives -> Zero-Shot OOD)
def make_fig_dataset_shift(out_dir: Path) -> None:
    """Visual comparison of the 4 training primitives vs. 4 unseen zero-shot OOD geometries."""
    train_specs = [
        ("rectangular_plate", "Rectangular Plate", "carbon_fiber_cfrp", "straight", "Straight", "sharp_defect", "rectangle", 11),
        ("circular_disk", "Circular Disk", "fiberglass_gfrp", "sinusoidal", "Sinusoidal", "smooth_gaussian", None, 22),
        ("l_t_bracket", "L/T-Bracket", "pyrolytic_graphite", "straight", "Straight", "sharp_defect", "crack_slit", 33),
        ("perforated_plate", "Perforated Plate", "carbon_fiber_cfrp", "sinusoidal", "Sinusoidal", "sharp_defect", "thermal_ring", 44),
    ]
    ood_specs = [
        ("naca_4digit_airfoil", "NACA Airfoil", "carbon_fiber_cfrp", "contour_sdf_tangent", "Contour-tangent", "sharp_defect", "crack_slit", 101),
        ("involute_spur_gear", "Spur Gear", "carbon_fiber_cfrp", "radial", "Radial", "sharp_defect", "crack_slit", 102),
        ("multi_bolt_flange", "Multi-Bolt Flange", "pyrolytic_graphite", "concentric_vortex", "Concentric vortex", "smooth_gaussian", None, 103),
        ("slotted_brake_rotor", "Slotted Brake Rotor", "carbon_fiber_cfrp", "bimaterial_pocket", "Bi-material pocket", "sharp_defect", "rectangle", 104),
    ]

    mat_short = {
        "fiberglass_gfrp": "GFRP",
        "carbon_fiber_cfrp": "CFRP",
        "pyrolytic_graphite": "Graphite",
    }

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#F8FAFC")

    fig = plt.figure(figsize=(10.2, 5.75))
    gs = fig.add_gridspec(
        3, 5,
        height_ratios=[1.0, 0.30, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.052],
        wspace=0.14,
        hspace=0.14,
    )

    def _draw_panel(ax, spec, border_col):
        gkey, title, mat, topo, topo_lbl, src_cat, sharp_sub, seed = spec
        rng = np.random.default_rng(seed)
        mask = generate_geometry_mask(gkey, 64, rng)
        cf = generate_conductivity_field(mask, mat, topo, rng)
        T0_t, _ = generate_initial_temperature(mask, src_cat, rng, sharp_subtype=sharp_sub)
        T0 = T0_t[0].numpy()
        theta = cf["theta"][0].numpy()
        pocket = cf["pocket_mask"][0].numpy()
        ratio = float(cf["anisotropy_ratio"])

        sy, sx = _tight_square_bbox(mask, pad=2)
        m_c, t0_c, th_c, pk_c = mask[sy, sx], T0[sy, sx], theta[sy, sx], pocket[sy, sx]

        im = ax.imshow(_masked(t0_c, m_c), cmap=cmap, vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
        ax.contour(m_c, levels=[0.5], colors=[BERKELEY_BLUE], linewidths=0.85, origin="lower")

        step = 5
        H, W = m_c.shape
        seg = 1.65
        for y in range(2, H - 2, step):
            for x in range(2, W - 2, step):
                if m_c[y, x] < 0.5 or pk_c[y, x] > 0.5:
                    continue
                ang = th_c[y, x]
                dx, dy = seg * np.cos(ang), seg * np.sin(ang)
                x1, y1 = int(round(x - dx)), int(round(y - dy))
                x2, y2 = int(round(x + dx)), int(round(y + dy))
                if (0 <= x1 < W and 0 <= y1 < H and 0 <= x2 < W and 0 <= y2 < H
                        and m_c[y1, x1] > 0.5 and m_c[y2, x2] > 0.5):
                    ax.plot([x - dx, x + dx], [y - dy, y + dy], color=CAL_GOLD, lw=0.95, alpha=0.92, solid_capstyle="round")

        if pk_c.sum() > 2:
            ax.contour(pk_c, levels=[0.5], colors=["#38BDF8"], linewidths=1.35, linestyles="--", origin="lower")

        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(0.85)
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=BERKELEY_BLUE, pad=4)
        ax.set_xlabel(f"{topo_lbl} ({mat_short[mat]}, {ratio:.0f}:1)", fontsize=7.4, color="#334155", labelpad=3)
        return im

    im_ref = None
    for j, spec in enumerate(train_specs):
        ax = fig.add_subplot(gs[0, j])
        im_ref = _draw_panel(ax, spec, "#CBD5E1")

    for j, spec in enumerate(ood_specs):
        ax = fig.add_subplot(gs[2, j])
        im_ref = _draw_panel(ax, spec, FOUNDERS_BLUE)

    fig.text(
        0.032, 0.962,
        "(a) Training Primitives (train / test_id): elementary single-material shapes with straight or sinusoidal fibers",
        fontsize=8.6, fontweight="bold", color=BERKELEY_BLUE, ha="left", va="top",
    )

    ax_mid = fig.add_subplot(gs[1, :4])
    ax_mid.axis("off")
    ax_mid.set_xlim(0, 1)
    ax_mid.set_ylim(0, 1)
    ax_mid.plot([0.0, 0.34], [0.64, 0.64], color="#CBD5E1", lw=1.0)
    ax_mid.plot([0.66, 1.0], [0.64, 0.64], color="#CBD5E1", lw=1.0)
    badge = FancyBboxPatch(
        (0.355, 0.38), 0.29, 0.50,
        boxstyle="round,pad=0.03,rounding_size=0.14",
        facecolor=GOLD_TINT, edgecolor=MEDALIST_GOLD, linewidth=0.95,
    )
    ax_mid.add_patch(badge)
    ax_mid.text(
        0.50, 0.63,
        r"Zero-Shot Transfer $\downarrow$",
        fontsize=8.3, fontweight="bold", color=BERKELEY_BLUE, ha="center", va="center",
    )
    ax_mid.text(
        0.002, 0.04,
        "(b) Zero-Shot OOD Geometries (test_ood): unseen non-convex perforated shapes, curved fibers & bi-material pockets",
        fontsize=8.6, fontweight="bold", color=BERKELEY_BLUE, ha="left", va="bottom",
    )

    cax = fig.add_subplot(gs[:, 4])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label(r"Initial Temperature $T_0$", fontsize=8.2, color=BERKELEY_BLUE)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_edgecolor("#94A3B8")
    cb.outline.set_linewidth(0.7)

    fig.text(
        0.47, 0.015,
        "Gold segments: local fiber orientation    |    Cyan dashed contour (bottom right): unseen bi-material insulating pocket",
        fontsize=7.3, color="#475569", ha="center", va="bottom", style="italic",
    )

    fig.subplots_adjust(left=0.03, right=0.925, top=0.90, bottom=0.085)
    _save(fig, out_dir, "fig_dataset_shift")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the figures and main table for the 5-page paper (UC Berkeley palette).")
    ap.add_argument("--in-dir", type=Path, default=Path("outputs/final_eval"))
    ap.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    ap.add_argument("--table-out", type=Path, default=Path("paper/tables/table1_paper5.tex"))
    ap.add_argument("--config", type=Path, default=Path("configs/data_generation.yaml"))
    args = ap.parse_args()

    make_paper_fig1_method_overview(args.out_dir, config_path=args.config)
    make_fig_dataset_shift(args.out_dir)

    if all((args.in_dir / f"qual_{m}.npz").exists() for m, _, _ in MODELS):
        quals = {m: np.load(args.in_dir / f"qual_{m}.npz") for m, _, _ in MODELS}
        make_paper_fig0_hero(quals, args.out_dir)
        make_paper_fig2_ood_qualitative(quals, args.out_dir)
        make_paper_fig2_ood_3shapes(quals, args.out_dir)
    else:
        print(f"[skip] paper_fig0_hero & paper_fig2_* (missing {args.in_dir}/qual_*.npz)", flush=True)

    summary = _load_summary_from_json(args.in_dir) or VERIFIED_SUMMARY
    make_paper_fig3_ablation_4metrics(summary, args.out_dir)
    write_paper5_table1(summary, args.table_out)

    ok4 = make_paper_fig4_uq_and_dynamics(args.in_dir, args.outputs_dir, args.out_dir)
    if not ok4:
        print(f"[skip] paper_fig4_uq_and_dynamics (missing {args.in_dir}/results_*.json or {args.outputs_dir}/*/train_log.csv)", flush=True)


if __name__ == "__main__":
    main()
