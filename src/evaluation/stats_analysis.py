"""Per-sample statistical analysis: paired Wilcoxon + Holm-Bonferroni & 10,000-resample Bootstrap 95% CIs.

Reads ``outputs/final_eval/per_sample_{B0,D0,D1,D2}.npz`` (shape ``(n_seeds, N)`` per metric),
averages each sample across the 5 seeds to form exact paired sample vectors of length
N=1000 (test_id) and N=800 (test_ood), and computes:
  1. Per-model 95% percentile bootstrap CIs (B = 10,000 resamples, seed = 42).
  2. Paired model comparisons (D0 vs B0, D1 vs D0, D2 vs D1, D2 vs B0, D2 vs D0):
     - Mean paired difference Delta = A - B & relative % change
     - 95% Bootstrap CI on Delta (paired resampling of sample indices)
     - Win rate (% of test samples where model A beats model B)
     - Two-sided paired Wilcoxon signed-rank p-value (p_raw)
     - Holm-Bonferroni step-down adjusted p-value (p_holm) per (split, metric) family.

Outputs:
  - ``paper/tables/statistical_tests.md``
  - ``paper/tables/table_stats.tex``
  - ``outputs/final_eval/statistical_tests.json``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

MODELS = ("B0", "D0", "D1", "D2")
# Core ladder + key comparisons: (Model_A, Model_B) where we test A vs B
PAIRS = [
    ("D0", "B0"),
    ("D1", "D0"),
    ("D2", "D1"),
    ("D2", "B0"),
    ("D2", "D0"),
]
# (metric_key, display_name, lower_is_better, scale, dec, suffix)
METRICS = [
    ("rmse", "RMSE", True, 1.0, 4, ""),
    ("ssim", "SSIM", False, 1.0, 4, ""),
    ("sobolev_h1", "Sobolev H¹ Rel.", True, 1.0, 4, ""),
    ("energy_drift", "Errore Energia ΔE_rel", True, 100.0, 2, "%"),
]


def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = 10000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via vectorized percentile bootstrap over N samples."""
    n = len(x)
    # Chunked to keep memory tiny
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        means[start:start + m] = x[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(x.mean()), lo, hi


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def fmt_p(p: float) -> str:
    if p < 1e-16:
        return "< 1e-16"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/final_eval")
    ap.add_argument("--out-dir", default="paper/tables")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    raw = {m: np.load(in_dir / f"per_sample_{m}.npz") for m in MODELS}

    # Seed-averaged per-sample vectors: data[split][metric][model] -> (N,)
    data: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for split in ("test_id", "test_ood"):
        data[split] = {}
        for mkey, *_ in METRICS:
            data[split][mkey] = {m: raw[m][f"{split}/{mkey}"].mean(axis=0) for m in MODELS}

    results = {"n_boot": args.n_boot, "model_cis": {}, "paired_tests": {}}

    md = [
        "# Analisi Statistica sui Campioni — Wilcoxon + Holm-Bonferroni & Bootstrap 95% CI",
        "",
        f"- **Campioni accoppiati:** `test_id` ($N = 1000$) e `test_ood` ($N = 800$); per `D0/D1/D2` ogni campione è mediato sui 5 seed.",
        f"- **Test di ipotesi:** Wilcoxon signed-rank accoppiato (two-sided) + correzione **Holm-Bonferroni** su tutti i {len(PAIRS)} confronti per ciascuna famiglia `(split, metrica)`.",
        f"- **Intervalli di confidenza:** Bootstrap percentilico al **95%** ($B = {args.n_boot:,}$ ricampionamenti con reinserimento).",
        "",
        "## 1. Intervalli di Confidenza Bootstrap al 95% per Modello",
        "",
        "| Split | Modello | RMSE ↓ (95% CI) | SSIM ↑ (95% CI) | Sobolev H¹ Rel. ↓ (95% CI) | Errore Energia ΔE_rel ↓ (95% CI) |",
        "|---|---|:---:|:---:|:---:|:---:|",
    ]

    for split, slbl in [("test_id", "ID (N=1000)"), ("test_ood", "OOD (N=800)")]:
        results["model_cis"][split] = {}
        for m in MODELS:
            results["model_cis"][split][m] = {}
            cells = []
            for mkey, _, _, scale, dec, suf in METRICS:
                mu, lo, hi = bootstrap_ci(data[split][mkey][m], rng, args.n_boot)
                results["model_cis"][split][m][mkey] = {"mean": mu, "ci95_lo": lo, "ci95_hi": hi}
                cells.append(f"{mu*scale:.{dec}f}{suf} [{lo*scale:.{dec}f}, {hi*scale:.{dec}f}]{suf}")
            md.append(f"| **{slbl}** | **{m}** | " + " | ".join(cells) + " |")

    md += [
        "",
        "## 2. Confronti Accoppiati: Δ Bootstrap 95% CI + Wilcoxon & Holm-Bonferroni",
        "",
        "*Nota:* $\\Delta = A - B$. Per RMSE ed Errore Energia, $\\Delta < 0$ significa che **$A$ è migliore di $B$**; per SSIM, $\\Delta > 0$ significa che **$A$ è migliore di $B$**. Significatività (`p_holm`): `***` $<0.001$, `**` $<0.01$, `*` $<0.05$, `n.s.` non significativo.",
        "",
    ]

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Per-sample paired statistical tests ($N=1000$ ID, $N=800$ OOD): mean difference $\Delta = A - B$ with 95\% bootstrap CI ($B=10{,}000$), sample win rate, and Holm-Bonferroni adjusted Wilcoxon $p$-values.}",
        r"\label{tab:stats}",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Split & Metric & Comparison ($A$ vs $B$) & $\Delta$ (95\% Bootstrap CI) & Win Rate & $p_{\text{Holm}}$ & Sig. \\",
        r"\midrule",
    ]

    for split, slbl in [("test_id", "ID"), ("test_ood", "OOD")]:
        results["paired_tests"][split] = {}
        md.append(f"### Split `{split}` ($N = {len(data[split]['rmse']['B0'])}$)")
        md.append("")
        md.append("| Metrica | Confronto ($A$ vs $B$) | $\\Delta = A - B$ (95% Bootstrap CI) | Win Rate ($A$ batte $B$) | $p_{\\text{raw}}$ | $p_{\\text{Holm}}$ | Sig. |")
        md.append("|---|---|:---:|:---:|:---:|:---:|:---:|")

        for mkey, mlbl, lower_better, scale, dec, suf in METRICS:
            p_raws = []
            entries = []
            for ma, mb in PAIRS:
                xa = data[split][mkey][ma]
                xb = data[split][mkey][mb]
                diff = xa - xb
                mu, lo, hi = bootstrap_ci(diff, rng, args.n_boot)
                win_rate = float((diff < 0).mean() if lower_better else (diff > 0).mean()) * 100.0
                if np.allclose(diff, 0.0):
                    p_raw = 1.0
                else:
                    p_raw = float(wilcoxon(xa, xb, alternative="two-sided").pvalue)
                p_raws.append(p_raw)
                entries.append({
                    "pair": f"{ma} vs {mb}", "A": ma, "B": mb,
                    "delta_mean": mu, "delta_ci95_lo": lo, "delta_ci95_hi": hi,
                    "win_rate_pct": win_rate, "p_raw": p_raw,
                })
            p_holms = holm_bonferroni(p_raws)
            for e, ph in zip(entries, p_holms, strict=True):
                e["p_holm"] = ph
                e["sig"] = sig_stars(ph)
                ci_str = f"{e['delta_mean']*scale:+.{dec}f}{suf} [{e['delta_ci95_lo']*scale:+.{dec}f}, {e['delta_ci95_hi']*scale:+.{dec}f}]{suf}"
                md.append(
                    f"| {mlbl} | **{e['pair']}** | {ci_str} | {e['win_rate_pct']:.1f}% | {fmt_p(e['p_raw'])} | **{fmt_p(ph)}** | **{e['sig']}** |"
                )
                # Keep core 3 ladder pairs in compact LaTeX table (D1 vs D0, D2 vs D1, D2 vs B0)
                if (e["A"], e["B"]) in {("D1", "D0"), ("D2", "D1"), ("D2", "B0")}:
                    tex_ci = f"${e['delta_mean']*scale:+.{dec}f}\\;[{e['delta_ci95_lo']*scale:+.{dec}f},\\;{e['delta_ci95_hi']*scale:+.{dec}f}]$"
                    if suf == "%":
                        tex_ci += r"\%"
                    tex.append(
                        f"{slbl} & {mlbl.replace('ΔE_rel', r'$\\Delta E_{\\text{rel}}$').replace('H¹', r'$H^1$')} & {e['pair']} & {tex_ci} & {e['win_rate_pct']:.1f}\\% & {fmt_p(ph)} & {e['sig']} \\\\"
                    )
            results["paired_tests"][split][mkey] = entries
        md.append("")
        if split == "test_id":
            tex.append(r"\midrule")

    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out_dir / "statistical_tests.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "table_stats.tex").write_text("\n".join(tex), encoding="utf-8")
    (in_dir / "statistical_tests.json").write_text(json.dumps(results, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
