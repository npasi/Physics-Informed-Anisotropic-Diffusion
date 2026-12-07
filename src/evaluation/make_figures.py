"""Generate 300 DPI publication-ready figures (PDF + PNG) from outputs/final_eval/.

Figures produced:
  - fig1_flagship_naca.{png,pdf} : Flagship CFRP NACA Airfoil (T_t, T_0, B0, D0, D1, D2, D2 UQ Std)
  - fig2_ood_grid.{png,pdf}      : 4 OOD engineering geometries (NACA, Gear, Flange, Rotor + pocket)
  - fig3_ablation_bars.{png,pdf} : 4-metric main benchmark bars (RMSE, SSIM, Energy Drift %, UQ Cov 90%)
  - fig4_radial_psd.{png,pdf}    : 2D Radial Fourier PSD (test_id & test_ood)
  - fig5_uq_reliability.{png,pdf}: UQ Calibration Reliability Curve (D0, D1, D2 vs Ideal)

Usage:
    python -m src.evaluation.make_figures --in-dir outputs/final_eval --out-dir paper/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = [
    ("B0", "B0: Tikhonov", "#64748b"),
    ("D0", "D0: Isotropic Diff.", "#f59e0b"),
    ("D1", "D1: Anisotropic Diff.", "#2563eb"),
    ("D2", "D2: Physics-Informed (Ours)", "#dc2626"),
]
SEEDS = ("seed101", "seed202", "seed303", "seed404", "seed505")
OOD_GEOMS = [
    ("naca_4digit_airfoil", "NACA Airfoil (CFRP)"),
    ("involute_spur_gear", "Spur Gear"),
    ("multi_bolt_flange", "Multi-Bolt Flange"),
    ("slotted_brake_rotor", "Brake Rotor + Pocket"),
]


def _seed_vals(data: dict, split: str, path: tuple[str, ...]) -> np.ndarray:
    sp = data["splits"][split]
    keys = [k for k in SEEDS if k in sp] or ["seed0"]
    vals = []
    for k in keys:
        cur = sp[k]
        for p in path:
            cur = cur[p]
        vals.append(float(cur))
    return np.array(vals, dtype=np.float64)


def _masked_arr(field: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.masked_where(mask < 0.5, field)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.{{png,pdf}}", flush=True)


def _fiber_angle_from_tensor(kxx: np.ndarray, kxy: np.ndarray, kyy: np.ndarray) -> np.ndarray:
    return 0.5 * np.arctan2(2.0 * kxy, kxx - kyy)


def make_fig1_flagship_naca(quals: dict, out_dir: Path) -> None:
    g = "naca_4digit_airfoil"
    q0 = quals["B0"]
    mask = q0[f"{g}/mask"]
    T0 = q0[f"{g}/T0"]
    T_t = q0[f"{g}/T_t"]
    theta = _fiber_angle_from_tensor(q0[f"{g}/k_xx"], q0[f"{g}/k_xy"], q0[f"{g}/k_yy"])
    vmax = max(float(T0.max()), 0.8)

    cmap = plt.cm.inferno.copy()
    cmap.set_bad("#f1f5f9")
    cmap_std = plt.cm.viridis.copy()
    cmap_std.set_bad("#f1f5f9")

    panels = [
        ("Diffused Obs $T_t$", T_t, cmap, max(float(T_t.max()), 0.35), True),
        ("Ground Truth $T_0$", T0, cmap, vmax, False),
        ("B0: Tikhonov", quals["B0"][f"{g}/pred"], cmap, vmax, False),
        ("D0: Isotropic", quals["D0"][f"{g}/pred"], cmap, vmax, False),
        ("D1: Anisotropic", quals["D1"][f"{g}/pred"], cmap, vmax, False),
        ("D2: PIAD (Ours)", quals["D2"][f"{g}/pred"], cmap, vmax, False),
        ("D2 UQ Std ($K=32$)", quals["D2"][f"{g}/uq_std"], cmap_std, max(float(quals["D2"][f"{g}/uq_std"].max()), 0.05), False),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(17.5, 2.9))
    for ax, (title, arr, cm, vm, show_fibers) in zip(axes, panels, strict=True):
        im = ax.imshow(_masked_arr(arr, mask), origin="lower", cmap=cm, vmin=0.0, vmax=vm, interpolation="nearest")
        if show_fibers:
            step = 5
            yy, xx = np.mgrid[2:64:step, 2:64:step]
            m_sub = mask[2:64:step, 2:64:step] > 0.5
            u = np.cos(theta[2:64:step, 2:64:step]) * m_sub
            v = np.sin(theta[2:64:step, 2:64:step]) * m_sub
            ax.quiver(xx[m_sub], yy[m_sub], u[m_sub], v[m_sub], color="white", alpha=0.65,
                      headlength=0, headaxislength=0, pivot="middle", scale=22, width=0.006)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("Zero-Shot OOD Flagship: CFRP NACA Airfoil Reconstruction & Uncertainty", fontsize=12, fontweight="bold", y=1.03)
    _save(fig, out_dir, "fig1_flagship_naca")


def make_fig2_ood_grid(quals: dict, out_dir: Path) -> None:
    cmap = plt.cm.inferno.copy()
    cmap.set_bad("#f1f5f9")
    cols = ["Obs $T_t$", "Ground Truth $T_0$", "B0: Tikhonov", "D0: Isotropic", "D1: Anisotropic", "D2: PIAD (Ours)"]
    fig, axes = plt.subplots(len(OOD_GEOMS), len(cols), figsize=(14.5, 9.6))

    for r, (gkey, glbl) in enumerate(OOD_GEOMS):
        q0 = quals["B0"]
        mask = q0[f"{gkey}/mask"]
        T0 = q0[f"{gkey}/T0"]
        T_t = q0[f"{gkey}/T_t"]
        vmax = max(float(T0.max()), 0.8)
        row_arrs = [
            (T_t, max(float(T_t.max()), 0.35)),
            (T0, vmax),
            (quals["B0"][f"{gkey}/pred"], vmax),
            (quals["D0"][f"{gkey}/pred"], vmax),
            (quals["D1"][f"{gkey}/pred"], vmax),
            (quals["D2"][f"{gkey}/pred"], vmax),
        ]
        for c, (arr, vm) in enumerate(row_arrs):
            ax = axes[r, c]
            ax.imshow(_masked_arr(arr, mask), origin="lower", cmap=cmap, vmin=0.0, vmax=vm, interpolation="nearest")
            if r == 0:
                ax.set_title(cols[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(glbl, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Zero-Shot Out-of-Distribution Generalization Across Unseen Engineering Cross-Sections", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    _save(fig, out_dir, "fig2_ood_grid")


def make_fig3_ablation_bars(res: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.0))
    specs = [
        ("RMSE ↓ (lower is better)", ("all", "rmse"), 1.0, False, None),
        ("SSIM ↑ (higher is better)", ("all", "ssim"), 1.0, False, None),
        ("Energy Drift ΔE_rel ↓ (%)", ("all", "energy_drift"), 100.0, False, None),
        ("UQ 90% Coverage (%)", ("uq", "cov90"), 100.0, True, (85.0, 95.0)),
    ]
    x = np.arange(2)
    width = 0.19

    for ax, (title, path, scale, skip_b0, band) in zip(axes, specs, strict=True):
        ms = MODELS[1:] if skip_b0 else MODELS
        offs = np.linspace(-width * (len(ms) - 1) / 2, width * (len(ms) - 1) / 2, len(ms))
        if band is not None:
            ax.axhspan(band[0], band[1], color="#dcfce7", alpha=0.8, zorder=0, label="Target [85%, 95%]")
            ax.axhline(90.0, color="#16a34a", linestyle="--", linewidth=1.2, zorder=1)
        for off, (mid, mlbl, col) in zip(offs, ms, strict=True):
            means, stds = [], []
            for sp in ("test_id", "test_ood"):
                v = _seed_vals(res[mid], sp, path) * scale
                means.append(v.mean())
                stds.append(v.std(ddof=0) if len(v) > 1 else 0.0)
            ax.bar(x + off, means, width=width * 0.92, yerr=stds, capsize=3, color=col, label=mlbl, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["In-Distribution", "Zero-Shot OOD"], fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, zorder=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=9.5)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_ablation_bars")


def make_fig4_radial_psd(psds: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, (sp, title) in zip(axes, [("test_id", "In-Distribution (test_id)"), ("test_ood", "Zero-Shot OOD (test_ood)")], strict=True):
        tgt = psds["B0"][f"{sp}/target"]
        k = np.arange(len(tgt))
        ax.semilogy(k[1:], tgt[1:] + 1e-12, "k--", linewidth=2.0, label="Ground Truth $T_0$")
        for mid, mlbl, col in MODELS:
            p = psds[mid][f"{sp}/pred"]
            ax.semilogy(k[1:], p[1:] + 1e-12, color=col, linewidth=1.8, label=mlbl)
        ax.axvline(8, color="#94a3b8", linestyle=":", linewidth=1.2)
        ax.text(8.5, float(tgt[1]) * 0.3, "High-Freq\n($k \\geq k_{\\mathrm{Nyq}}/4$)", fontsize=8.5, color="#475569")
        ax.set_xlabel("Radial Wavenumber $k$", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Azimuthally Averaged 2D PSD", fontsize=10)
    axes[1].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("High-Frequency Spectral Recovery (2D Radial Fourier PSD)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_radial_psd")


def make_fig5_uq_reliability(res: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    lvls = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    for ax, (sp, title) in zip(axes, [("test_id", "In-Distribution (test_id)"), ("test_ood", "Zero-Shot OOD (test_ood)")], strict=True):
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Ideal Calibration")
        for mid, mlbl, col in MODELS[1:]:
            curves = []
            for s in SEEDS:
                c = res[mid]["splits"][sp][s]["uq_reliability"]
                curves.append([c[f"{lv:.1f}"] for lv in lvls])
            arr = np.array(curves)
            mu, sd = arr.mean(0), arr.std(0)
            ax.plot(lvls, mu, marker="o", color=col, linewidth=2.0, label=mlbl)
            ax.fill_between(lvls, mu - sd, mu + sd, color=col, alpha=0.15)
        ax.set_xlabel("Nominal Credible Interval Level", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.05, 1.0)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Empirical Coverage (Solid Pixels $M=1$)", fontsize=10)
    axes[1].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Uncertainty Quantification Reliability Curves ($K=32$, 5-Seed Mean $\\pm$ Std)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_uq_reliability")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/final_eval")
    ap.add_argument("--out-dir", default="paper/figures")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {mid: json.loads((in_dir / f"results_{mid}.json").read_text()) for mid, _, _ in MODELS}
    psds = {mid: np.load(in_dir / f"psd_{mid}.npz") for mid, _, _ in MODELS}
    quals = {mid: np.load(in_dir / f"qual_{mid}.npz") for mid, _, _ in MODELS}

    make_fig1_flagship_naca(quals, out_dir)
    make_fig2_ood_grid(quals, out_dir)
    make_fig3_ablation_bars(res, out_dir)
    make_fig4_radial_psd(psds, out_dir)
    make_fig5_uq_reliability(res, out_dir)


if __name__ == "__main__":
    main()
