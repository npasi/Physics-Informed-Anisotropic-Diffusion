"""Fair, rigorously tuned baselines for the 4-configuration ablation study (Phases 1 & 3).

Planned modules (see BLUEPRINT.md Section 7.2):
- tikhonov.py: B1 Classical Tikhonov inversion via matrix-free CG / projected L-BFGS-B
  with H1 & L2 regularizers tuned via Hansen L-curve and validation oracle alpha*(t).
- isotropic_ddpm.py: B2 Conditional Isotropic Diffusion (DDPM) with bit-exact 5-channel
  U-Net parameter parity (~14.8M params, conductivity channels zero-masked).
"""
