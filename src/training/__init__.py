"""Unified multi-seed training harness with mixed precision and structured logging (Phase 2).

Planned modules (see BLUEPRINT.md Sections 5.2 & 7.1):
- trainer.py: AdamW + cosine schedule + EMA (0.999) + bf16 U-Net / fp32 FVM precision split,
  strictly 2-term masked loss (L_rec + lambda_pde * L_pde), W&B/TensorBoard + CSV logging.
"""
