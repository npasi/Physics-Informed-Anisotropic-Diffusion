# Manuscript (`paper/`)

LaTeX manuscript (`main.tex`, Phase 4) linked directly to auto-generated artifacts from `src/evaluation/`.

## Editorial Rules
- **Light Notation:** Keep equations in the main text minimal and readable (loss $\mathcal{L}_{\text{tot}}$, compact continuum PDE/SPDE, primary metrics). Summarize FVM discretization and adjoint mechanics concisely in prose rather than mirroring `BLUEPRINT.md` notation.
- **Intuitive Materials:** Present materials by recognizable engineering classes and directional anisotropy ratios; avoid deep materials-physics derivations and keep focus on inverse reconstruction, ablations, UQ, and OOD results.

## Subdirectories
- `figures/` — Vector PDF & 300 DPI PNG plots (`make_figures.py`).
- `tables/` — Auto-generated LaTeX tables (`export_tables.py`).
- `notes/` — Controlled pilot logs (e.g., L1 vs. L2 selection).
