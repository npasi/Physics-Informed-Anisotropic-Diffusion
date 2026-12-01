"""Differentiable 2D anisotropic heat physics engine (Phase 0).

Planned modules (see BLUEPRINT.md Sections 2-4 & 6):
- fvm_solver.py: Conservative symmetric quadrant 9-point FVM, harmonic-mean adiabatic masking,
  automatic CFL checker, and exact self-adjoint O(1)-VRAM autograd.Function.
- stochastic_spde.py: Variant B conservative fluctuating anisotropic fluxes with closed-form
  2x2 PSD matrix square root and optional masked readout noise.
- materials.py: Real-world intuitive material library & fiber orientation field generators.
- geometries.py: Analytical SDF / parametric 2D engineering geometries (ID primitives & OOD
  cross-sections: NACA airfoil, spur gear, multi-bolt flange, slotted brake rotor) and initial
  thermal sources (Gaussian hot-spots & sharp-edged defects).
"""
