"""Conditional U-Net reverse diffusion backbone and stochastic UQ sampler (Phases 1-2).

Planned modules (see BLUEPRINT.md Section 5):
- unet.py: 5-channel Conditional U-Net (~14.8M params) with log-warped sinusoidal time
  embeddings, AdaGN FiLM modulation, and residual T_0 prediction.
- sampler.py: Cold-Diffusion / IHDM-style iterative stochastic reverse sampling loop with
  Variant B anisotropic noise injection for calibrated pixel-wise UQ (K=16-32 samples).
"""
