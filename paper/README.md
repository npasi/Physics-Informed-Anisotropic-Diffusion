# Manuscript Structure (Planned LaTeX Layout)

This directory holds the LaTeX manuscript (`main.tex` to be drafted in Phase 4) and its automatically generated tables and figures. Every table and figure maps 1-to-1 to the traceability matrix in [`../BLUEPRINT.md`](../BLUEPRINT.md#92-paper-to-code-traceability-matrix--manuscript-style-guardrails).

## Editorial & Notation Guidelines (Author-Locked)
- **Light Mathematical Notation:** Keep the main paper clean and readable. Only core equations (the training loss $\mathcal{L}_{\text{tot}}$, high-level continuum PDE/SPDE, and primary metrics) should appear formally; describe discretization details intuitively in prose rather than carrying over the dense symbol-heavy notation of `BLUEPRINT.md`.
- **Intuitive Materials Framing:** Avoid deep theoretical materials-physics derivations. Present materials concisely by intuitive engineering names and directional anisotropy ratios, keeping the main narrative focused on the generative SciML methodology, ablations, UQ, and OOD engineering results.

## Planned Subdirectories
- `figures/` — Vector PDF & 300 DPI PNG figures generated exclusively by `src/evaluation/make_figures.py`.
- `tables/` — Auto-generated LaTeX `.tex` tables exported by `src/evaluation/export_tables.py`.
- `notes/` — Controlled pilot summaries (e.g., Phase 2 L1 vs. L2 decision memo).
