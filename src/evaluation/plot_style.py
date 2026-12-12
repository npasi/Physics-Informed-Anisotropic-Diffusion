"""Shared UC Berkeley "Golden Bear" publication style for all PIAD paper figures.

Color system (categorical models only; data colormaps remain inferno / viridis):
  - B0 (Tikhonov)    : California Gold      (#FDB515)
  - D0 (Isotropic)   : Light Sky Blue       (#8DBCE8)
  - D1 (Anisotropic) : Founder's Rock Blue  (#3B7EA1)
  - D2 (PIAD, Ours)  : Deep Berkeley Blue   (#003262)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Official UC Berkeley Golden Bear palette
CAL_GOLD = "#FDB515"
MEDALIST_GOLD = "#C4820E"
GOLD_TINT = "#FEF3C7"
GOLD_TEXT = "#8A5A00"

SKY_BLUE = "#8DBCE8"
FOUNDERS_BLUE = "#3B7EA1"
BERKELEY_BLUE = "#003262"
BLUE_TINT = "#EDF4FA"

SLATE_DARK = "#1E293B"
SLATE_MUTED = "#64748B"
PANEL_BAD = "#F8FAFC"

MODELS = [
    ("B0", "B0: Tikhonov", CAL_GOLD),
    ("D0", "D0: Isotropic", SKY_BLUE),
    ("D1", "D1: Anisotropic", FOUNDERS_BLUE),
    ("D2", "D2: PIAD (Ours)", BERKELEY_BLUE),
]

MODEL_COLORS = {mid: col for mid, _, col in MODELS}
MODEL_LABELS = {mid: lbl for mid, lbl, _ in MODELS}
MODEL_EDGES = {
    "B0": "#B88200",
    "D0": "#5A93C6",
    "D1": "#265A76",
    "D2": "#001E3C",
}

SEEDS = ("seed101", "seed202", "seed303", "seed404", "seed505")
SEED_INTS = (101, 202, 303, 404, 505)


def apply_berkeley_style() -> None:
    """Configure Matplotlib rcParams for crisp LaTeX-native serif + Computer Modern figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "axes.edgecolor": SLATE_DARK,
        "axes.linewidth": 0.85,
        "xtick.color": "#0F172A",
        "ytick.color": "#0F172A",
        "text.color": "#0F172A",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply clean publication spines (hide top/right) and subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, alpha=0.25, linestyle="-", zorder=0)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> None:
    """Save synchronized 300 DPI PNG + vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {out_dir / stem}.{{png,pdf}}", flush=True)
