"""Export Markdown & LaTeX tables and Phase 3/4 gate report from outputs/final_eval/.

Uses the clean model nomenclature:
  B0 : Tikhonov Deterministico
  D0 : Isotropic Diffusion
  D1 : Anisotropic Diffusion
  D2 : Physics-Informed Anisotropic Diffusion

Usage:
    python -m src.evaluation.export_tables --in-dir outputs/final_eval --out-dir paper/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

MODELS = [
    ("B0", "Tikhonov Deterministico"),
    ("D0", "Isotropic Diffusion"),
    ("D1", "Anisotropic Diffusion"),
    ("D2", "Physics-Informed Anisotropic Diffusion"),
]
SEEDS = ("seed101", "seed202", "seed303", "seed404", "seed505")
OOD_GEOMS = [
    ("naca_4digit_airfoil", "NACA Airfoil"),
    ("involute_spur_gear", "Spur Gear"),
    ("multi_bolt_flange", "Multi-Bolt Flange"),
    ("slotted_brake_rotor", "Brake Rotor"),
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


def _fmt(vals: np.ndarray, scale: float = 1.0, dec: int = 4, pct: bool = False) -> str:
    v = vals * scale
    suf = "%" if pct else ""
    if len(v) == 1:
        return f"{v[0]:.{dec}f}{suf}"
    return f"{v.mean():.{dec}f} ± {v.std(ddof=0):.{dec}f}{suf}"


def _fmt_tex(vals: np.ndarray, scale: float = 1.0, dec: int = 4, pct: bool = False) -> str:
    v = vals * scale
    suf = r"\%" if pct else ""
    if len(v) == 1:
        return f"${v[0]:.{dec}f}{suf}$"
    return f"${v.mean():.{dec}f} \\pm {v.std(ddof=0):.{dec}f}{suf}$"


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) != len(b) or len(a) < 5:
        return None
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/final_eval")
    ap.add_argument("--out-dir", default="paper/tables")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {}
    for mid, _ in MODELS:
        p = in_dir / f"results_{mid}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        res[mid] = json.loads(p.read_text())

    # ------------------------------------------------------------------
    # Table 1: Main 4-metric table (RMSE, SSIM, Energy Drift %, UQ Cov90)
    # ------------------------------------------------------------------
    md = ["# Risultati Finali — Confronto B0 / D0 / D1 / D2 (5 seed, media ± std)", "",
          "## Tabella 1 — Le 4 Metriche Principe (In-Distribution vs Zero-Shot OOD)", "",
          "| Split | Modello | RMSE ↓ | SSIM ↑ | Errore Energia ΔE_rel ↓ | Copertura UQ 90% (target ~90%) |",
          "|---|---|:---:|:---:|:---:|:---:|"]

    tex1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main benchmark on In-Distribution (\texttt{test\_id}, $n=1000$) and Zero-Shot OOD (\texttt{test\_ood}, $n=800$). Mean $\pm$ std across 5 seeds.}",
        r"\label{tab:main}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Split & Model & RMSE $\downarrow$ & SSIM $\uparrow$ & Energy Drift $\Delta E_{\text{rel}}$ $\downarrow$ & UQ Cov 90\% \\",
        r"\midrule",
    ]

    for split_key, split_lbl in [("test_id", "ID"), ("test_ood", "OOD")]:
        for mid, mname in MODELS:
            rmse = _seed_vals(res[mid], split_key, ("all", "rmse"))
            ssim = _seed_vals(res[mid], split_key, ("all", "ssim"))
            de = _seed_vals(res[mid], split_key, ("all", "energy_drift"))
            if mid == "B0":
                cov_md, cov_tex = "— *(det.)*", "---"
            else:
                cov = _seed_vals(res[mid], split_key, ("uq", "cov90"))
                cov_md = _fmt(cov, scale=100.0, dec=1, pct=True)
                cov_tex = _fmt_tex(cov, scale=100.0, dec=1, pct=True)
            md.append(f"| **{split_lbl}** | **{mid}** — {mname} | {_fmt(rmse)} | {_fmt(ssim)} | {_fmt(de, 100.0, 2, True)} | {cov_md} |")
            tex1.append(f"{split_lbl} & \\textbf{{{mid}}} ({mname}) & {_fmt_tex(rmse)} & {_fmt_tex(ssim)} & {_fmt_tex(de, 100.0, 2, True)} & {cov_tex} \\\\")
        if split_key == "test_id":
            tex1.append(r"\midrule")

    tex1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out_dir / "table1_main.tex").write_text("\n".join(tex1))

    # ------------------------------------------------------------------
    # Table 2: OOD per-geometry breakdown (RMSE & SSIM) + Bi-material pocket
    # ------------------------------------------------------------------
    md += ["", "## Tabella 2 — Breakdown Zero-Shot OOD per Geometria (RMSE ↓ / SSIM ↑)", "",
           "| Modello | NACA Airfoil | Spur Gear | Multi-Bolt Flange | Brake Rotor | Tasche Bi-Materiale |",
           "|---|:---:|:---:|:---:|:---:|:---:|"]
    tex2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-shot OOD per-geometry breakdown on \texttt{test\_ood} (RMSE $\downarrow$ / SSIM $\uparrow$, 5-seed mean).}",
        r"\label{tab:ood_geoms}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & NACA Airfoil & Spur Gear & Multi-Bolt Flange & Brake Rotor & Bi-Material Pockets \\",
        r"\midrule",
    ]
    for mid, mname in MODELS:
        cells_md, cells_tex = [], []
        for gkey, _ in OOD_GEOMS:
            r = _seed_vals(res[mid], "test_ood", ("by_geometry", gkey, "rmse")).mean()
            s = _seed_vals(res[mid], "test_ood", ("by_geometry", gkey, "ssim")).mean()
            cells_md.append(f"{r:.4f} / {s:.4f}")
            cells_tex.append(f"{r:.4f} / {s:.4f}")
        rp = _seed_vals(res[mid], "test_ood", ("bimaterial_pocket", "rmse")).mean()
        sp = _seed_vals(res[mid], "test_ood", ("bimaterial_pocket", "ssim")).mean()
        cells_md.append(f"{rp:.4f} / {sp:.4f}")
        cells_tex.append(f"{rp:.4f} / {sp:.4f}")
        md.append(f"| **{mid}** — {mname} | " + " | ".join(cells_md) + " |")
        tex2.append(f"\\textbf{{{mid}}} ({mname}) & " + " & ".join(cells_tex) + r" \\")
    tex2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out_dir / "table2_ood_geoms.tex").write_text("\n".join(tex2))

    # ------------------------------------------------------------------
    # Table 3: UQ Calibration (K=32)
    # ------------------------------------------------------------------
    md += ["", "## Tabella 3 — Calibrazione UQ ($K=32$, D0 / D1 / D2)", "",
           "| Split | Modello | Pearson r ↑ | Spearman ρ ↑ | ECE ↓ | Cov 90% | Cov 95% | Ensemble RMSE ↓ |",
           "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|"]
    tex3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Uncertainty Quantification calibration ($K=32$ stochastic reverse samples, 5-seed mean $\pm$ std).}",
        r"\label{tab:uq}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Split & Model & Pearson $r$ $\uparrow$ & Spearman $\rho_s$ $\uparrow$ & ECE $\downarrow$ & Cov 90\% & Cov 95\% & Ens. RMSE $\downarrow$ \\",
        r"\midrule",
    ]
    for split_key, split_lbl in [("test_id", "ID"), ("test_ood", "OOD")]:
        for mid, mname in MODELS[1:]:
            pr = _seed_vals(res[mid], split_key, ("uq", "pearson_r"))
            sr = _seed_vals(res[mid], split_key, ("uq", "spearman_rho"))
            ece = _seed_vals(res[mid], split_key, ("uq", "ece"))
            c90 = _seed_vals(res[mid], split_key, ("uq", "cov90"))
            c95 = _seed_vals(res[mid], split_key, ("uq", "cov95"))
            erm = _seed_vals(res[mid], split_key, ("uq", "mean_rmse"))
            md.append(
                f"| **{split_lbl}** | **{mid}** | {_fmt(pr, 1, 3)} | {_fmt(sr, 1, 3)} | {_fmt(ece, 1, 4)} | "
                f"{_fmt(c90, 100, 1, True)} | {_fmt(c95, 100, 1, True)} | {_fmt(erm, 1, 4)} |"
            )
            tex3.append(
                f"{split_lbl} & \\textbf{{{mid}}} & {_fmt_tex(pr, 1, 3)} & {_fmt_tex(sr, 1, 3)} & {_fmt_tex(ece, 1, 4)} & "
                f"{_fmt_tex(c90, 100, 1, True)} & {_fmt_tex(c95, 100, 1, True)} & {_fmt_tex(erm, 1, 4)} \\\\"
            )
        if split_key == "test_id":
            tex3.append(r"\midrule")
    tex3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out_dir / "table3_uq.tex").write_text("\n".join(tex3))

    # ------------------------------------------------------------------
    # Table S1: Full technical appendix metrics (PSNR, Sharp, HF-LSD, E_pde)
    # ------------------------------------------------------------------
    md += ["", "## Tabella S1 — Appendice Tecnica Completa (Smooth/Sharp, PSNR, HF-LSD, E_pde)", "",
           "| Split | Modello | RMSE Smooth ↓ | RMSE Sharp ↓ | SSIM Sharp ↑ | PSNR ↑ | HF-LSD (dB) ↓ | E_pde ↓ |",
           "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|"]
    for split_key, split_lbl in [("test_id", "ID"), ("test_ood", "OOD")]:
        for mid, _ in MODELS:
            rsm = _seed_vals(res[mid], split_key, ("smooth", "rmse"))
            rsh = _seed_vals(res[mid], split_key, ("sharp", "rmse"))
            ssh = _seed_vals(res[mid], split_key, ("sharp", "ssim"))
            psnr = _seed_vals(res[mid], split_key, ("all", "psnr"))
            lsd = _seed_vals(res[mid], split_key, ("all", "hf_lsd"))
            epde = _seed_vals(res[mid], split_key, ("all", "e_pde"))
            md.append(
                f"| **{split_lbl}** | **{mid}** | {_fmt(rsm)} | {_fmt(rsh)} | {_fmt(ssh)} | "
                f"{_fmt(psnr, 1, 2)} | {_fmt(lsd, 1, 2)} | {_fmt(epde, 1e4, 2)}×10⁻⁴ |"
            )

    # ------------------------------------------------------------------
    # Phase 3 Gate Verification (G3.2 - G3.5)
    # ------------------------------------------------------------------
    gates = {}
    for s in ("test_id", "test_ood"):
        d0_r = _seed_vals(res["D0"], s, ("all", "rmse"))
        d1_r = _seed_vals(res["D1"], s, ("all", "rmse"))
        d2_r = _seed_vals(res["D2"], s, ("all", "rmse"))
        d0_s = _seed_vals(res["D0"], s, ("all", "ssim"))
        d1_s = _seed_vals(res["D1"], s, ("all", "ssim"))
        d2_s = _seed_vals(res["D2"], s, ("all", "ssim"))
        d1_de = _seed_vals(res["D1"], s, ("all", "energy_drift"))
        d2_de = _seed_vals(res["D2"], s, ("all", "energy_drift"))
        d1_pde = _seed_vals(res["D1"], s, ("all", "e_pde"))
        d2_pde = _seed_vals(res["D2"], s, ("all", "e_pde"))
        b0_r = _seed_vals(res["B0"], s, ("all", "rmse"))[0]
        b0_sh_s = _seed_vals(res["B0"], s, ("sharp", "ssim"))[0]
        d2_sh_s = _seed_vals(res["D2"], s, ("sharp", "ssim"))
        d2_pr = _seed_vals(res["D2"], s, ("uq", "pearson_r"))
        d2_sr = _seed_vals(res["D2"], s, ("uq", "spearman_rho"))
        d2_c90 = _seed_vals(res["D2"], s, ("uq", "cov90"))

        gates[s] = {
            "G3.2_D1_beats_D0_rmse": bool(d1_r.mean() < d0_r.mean()),
            "G3.2_D1_beats_D0_ssim": bool(d1_s.mean() > d0_s.mean()),
            "G3.2_wilcoxon_p_rmse": _wilcoxon_p(d1_r, d0_r),
            "G3.3_D2_energy_drift_drop_pct": float((1.0 - d2_de.mean() / d1_de.mean()) * 100.0),
            "G3.3_D2_epde_drop_pct": float((1.0 - d2_pde.mean() / d1_pde.mean()) * 100.0),
            "G3.3_D2_vs_D1_rmse": [float(d2_r.mean()), float(d1_r.mean())],
            "G3.4_D2_beats_B0_rmse": bool(d2_r.max() < b0_r),
            "G3.4_D2_beats_B0_sharp_ssim": bool(d2_sh_s.min() > b0_sh_s),
            "G3.5_D2_uq_pearson_r": float(d2_pr.mean()),
            "G3.5_D2_uq_spearman_rho": float(d2_sr.mean()),
            "G3.5_D2_uq_cov90": float(d2_c90.mean()),
            "G3.5_passed": bool(d2_pr.mean() > 0.50 and d2_sr.mean() > 0.50 and 0.85 <= d2_c90.mean() <= 0.95),
        }

    md += ["", "## Verifica Gate Phase 3 (`G3.2–G3.5`)", "", "```json", json.dumps(gates, indent=2), "```", ""]
    (out_dir / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "phase3_gates.json").write_text(json.dumps(gates, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
