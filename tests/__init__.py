"""Automated pytest verification suite (see ROADMAP.md Phase 0 & Phase 1 Go/No-Go gates).

Planned test modules:
- test_fvm_solver.py: O(h^2) convergence, exact energy conservation (<1e-6), zero boundary
  & diagonal corner leak, CFL stability, non-negativity audit, exact-adjoint gradcheck.
- test_stochastic_spde.py: Closed-form K^{1/2}, directional flux scaling, discrete FDT balance.
- test_materials_geometries.py: SPD validity, single connected component, minimum thickness.
- test_data.py: Strict ID vs. OOD disjointness (shapes, fiber topologies, bi-material pockets).
- test_models.py: Tensor shape contracts and bit-exact B2 vs. OURS parameter parity.
"""
