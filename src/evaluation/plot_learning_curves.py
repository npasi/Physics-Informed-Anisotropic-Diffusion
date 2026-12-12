"""Plot 5-seed learning curves (mean ± std across seeds 101..505) for D0, D1, D2
using the standardized UC Berkeley Golden Bear LaTeX style (plot_style.py).

Reads training CSVs from:
  - D0: outputs/b2_isotropic_ddpm/seed*/metrics.csv
  - D1: outputs/a1_aniso_no_pde/masked_l1/seed*/train_log.csv
  - D2: outputs/ours_piad/masked_l1/seed*/train_log.csv

Saves 300 DPI PNG + vector PDF to ``paper/figures/<stem>.{png,pdf}``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.plot_style import (
    BERKELEY_BLUE,
    FOUNDERS_BLUE,
    MEDALIST_GOLD,
    SEED_INTS,
    SKY_BLUE,
    SLATE_MUTED,
    apply_berkeley_style,
    save_figure,
    style_axis,
)

apply_berkeley_style()

MODEL_SPECS = [
    ("D0", "D0: Isotropic", SKY_BLUE, "b2_isotropic_ddpm/seed{seed}/metrics.csv"),
    ("D1", "D1: Anisotropic", FOUNDERS_BLUE, "a1_aniso_no_pde/masked_l1/seed{seed}/train_log.csv"),
    ("D2", "D2: PIAD (Ours)", BERKELEY_BLUE, "ours_piad/masked_l1/seed{seed}/train_log.csv"),
]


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


def _smooth(y: np.ndarray, window: int = 15) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    k = np.ones(window, dtype=np.float64) / window
    pad = window // 2
    yp = np.pad(y, (pad, window - 1 - pad), mode="edge")
    return np.convolve(yp, k, mode="valid")


def _aggregate(
    csv_list: list[dict[str, np.ndarray]], col: str, smooth_w: int = 1, max_steps: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align across seeds on common non-NaN steps and return (steps, mean, std)."""
    valid_series = []
    common_steps = None
    for d in csv_list:
        if col not in d:
            continue
        s = d["step"]
        y = d[col]
        m = np.isfinite(s) & np.isfinite(y)
        if max_steps is not None:
            m &= (s <= max_steps)
        s_v, y_v = s[m], y[m]
        if len(s_v) == 0:
            continue
        if smooth_w > 1:
            y_v = _smooth(y_v, smooth_w)
        common_steps = s_v if common_steps is None else np.intersect1d(common_steps, s_v)
        valid_series.append((s_v, y_v))
    if common_steps is None or len(common_steps) == 0:
        return np.array([]), np.array([]), np.array([])
    mat = [y_v[np.searchsorted(s_v, common_steps)] for s_v, y_v in valid_series]
    arr = np.stack(mat, axis=0)
    return common_steps, arr.mean(axis=0), arr.std(axis=0, ddof=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stem", default="fig6_learning_curves")
    args = ap.parse_args()

    out_root = Path(args.outputs_dir)
    out_dir = Path(args.out_dir)
    ms = args.max_steps
    sw = 7 if (ms is not None and ms <= 35000) else 21

    data: dict[str, list[dict[str, np.ndarray]]] = {}
    for mid, _, _, pat in MODEL_SPECS:
        data[mid] = [_load_csv(out_root / pat.format(seed=s)) for s in SEED_INTS]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))

    # (a) Training Loss
    ax = axes[0, 0]
    for mid, lbl, col, _ in MODEL_SPECS:
        key = "loss" if mid == "D0" else "rec"
        steps, mu, sd = _aggregate(data[mid], key, smooth_w=sw, max_steps=ms)
        ax.plot(steps / 1000.0, mu, color=col, linewidth=2.0, label=lbl)
        ax.fill_between(steps / 1000.0, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.set_title("(a) Training Loss (Masked $L_1$)", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Steps ($\\times 10^3$)", fontsize=9.5)
    ax.set_ylabel("Masked $L_1$", fontsize=9.5)
    ax.set_yscale("log")
    style_axis(ax, grid_axis="both")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True, framealpha=0.94)

    # (b) Validation RMSE
    ax = axes[0, 1]
    for mid, lbl, col, _ in MODEL_SPECS:
        steps, mu, sd = _aggregate(data[mid], "val_rmse", smooth_w=1, max_steps=ms)
        ax.plot(steps / 1000.0, mu, color=col, linewidth=2.0, marker="o", markersize=3.4 if ms else 2.4, label=lbl)
        ax.fill_between(steps / 1000.0, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.set_title("(b) Validation RMSE", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Steps ($\\times 10^3$)", fontsize=9.5)
    ax.set_ylabel("RMSE $\\downarrow$", fontsize=9.5)
    style_axis(ax, grid_axis="both")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True, framealpha=0.94)

    # (c) Sharp vs Smooth
    ax = axes[1, 0]
    for mid, _, col, _ in MODEL_SPECS:
        s_sh, mu_sh, sd_sh = _aggregate(data[mid], "val_rmse_sharp", smooth_w=1, max_steps=ms)
        s_sm, mu_sm, sd_sm = _aggregate(data[mid], "val_rmse_smooth", smooth_w=1, max_steps=ms)
        ax.plot(s_sh / 1000.0, mu_sh, color=col, linewidth=2.0, linestyle="-", marker="o", markersize=2.4 if ms else 0, label=f"{mid} Sharp")
        ax.fill_between(s_sh / 1000.0, mu_sh - sd_sh, mu_sh + sd_sh, color=col, alpha=0.12)
        ax.plot(s_sm / 1000.0, mu_sm, color=col, linewidth=1.7, linestyle="--", marker="s", markersize=2.1 if ms else 0, label=f"{mid} Smooth")
        ax.fill_between(s_sm / 1000.0, mu_sm - sd_sm, mu_sm + sd_sm, color=col, alpha=0.10)
    ax.set_title("(c) Sharp (solid) vs. Smooth (dashed)", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Steps ($\\times 10^3$)", fontsize=9.5)
    ax.set_ylabel("RMSE $\\downarrow$", fontsize=9.5)
    style_axis(ax, grid_axis="both")
    ax.legend(fontsize=7.9, ncol=2, loc="upper right", frameon=True, framealpha=0.94)

    # (d) D2 PDE Residual & LR Schedule (Berkeley Blue + Medalist Gold)
    ax = axes[1, 1]
    s_pde, mu_pde, sd_pde = _aggregate(data["D2"], "pde", smooth_w=sw, max_steps=ms)
    l1 = ax.plot(s_pde / 1000.0, mu_pde * 1e4, color=BERKELEY_BLUE, linewidth=2.1, label="D2 $\\mathcal{L}_{\\mathrm{PDE}}$ ($\\times 10^{-4}$)")
    ax.fill_between(s_pde / 1000.0, (mu_pde - sd_pde) * 1e4, (mu_pde + sd_pde) * 1e4, color=BERKELEY_BLUE, alpha=0.16)
    ax.axvline(5.0, color=SLATE_MUTED, linestyle=":", linewidth=1.2)
    ax.text(5.4, float(mu_pde.max() * 1e4) * 0.88, "Warmup (5k)", fontsize=8.4, color=SLATE_MUTED)
    ax.set_xlabel("Steps ($\\times 10^3$)", fontsize=9.5)
    ax.set_ylabel("PDE Residual ($\\times 10^{-4}$)", fontsize=9.5, color=BERKELEY_BLUE)
    ax.tick_params(axis="y", labelcolor=BERKELEY_BLUE)
    style_axis(ax, grid_axis="both")

    ax2 = ax.twinx()
    s_lr, mu_lr, _ = _aggregate(data["D2"], "lr", smooth_w=1, max_steps=ms)
    l2 = ax2.plot(s_lr / 1000.0, mu_lr * 1e4, color=MEDALIST_GOLD, linewidth=1.7, linestyle="--", label="LR ($\\times 10^{-4}$)")
    ax2.set_ylabel("Learning Rate ($\\times 10^{-4}$)", fontsize=9.5, color=MEDALIST_GOLD)
    ax2.tick_params(axis="y", labelcolor=MEDALIST_GOLD)
    ax2.spines["top"].set_visible(False)

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.4, loc="center right", frameon=True, framealpha=0.94)
    ax.set_title("(d) D2 PDE Residual & Learning Rate", fontsize=10.5, fontweight="bold", pad=6)

    fig.tight_layout()
    save_figure(fig, out_dir, args.stem)


if __name__ == "__main__":
    main()
