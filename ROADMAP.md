# Phased Execution Roadmap: Physics-Informed Anisotropic Diffusion Models: 2D Inverse Heat Conduction Problem

> **Execution Rule:** No phase may advance to the next until every **Go / No-Go Quantitative Acceptance Gate** in the current phase passes and is logged with reproducible artifacts. Implementation begins only after human sign-off on [BLUEPRINT.md](./BLUEPRINT.md).

---

## Roadmap Overview

```mermaid
flowchart LR
    P0["Phase 0\nPhysics Verification\n& Unit Tests"] --> P1["Phase 1\nDataset Pipeline\n& Sanity Check Base 0"]
    P1 --> P2["Phase 2\nFull Conditional Model\n& L1/L2 Pilot"]
    P2 --> P3["Phase 3\nPhysics Residual\n& 4-Model Ablations"]
    P3 --> P4["Phase 4\nOOD Case Studies,\nUQ, Figures & Paper"]
```

---

## Phase 0: Differentiable Physics Engine Verification & Unit Tests

**Goal:** Implement and mathematically certify the conservative 9-point symmetric FVM solver, harmonic-mean masking, automatic CFL calculator, Variant B anisotropic stochastic flux module, exact-adjoint `autograd.Function`, and procedural material/geometry generators before generating any datasets or training any neural networks.

### Deliverables
- `src/physics/fvm_solver.py`: Conservative symmetric quadrant 9-point FVM operator $\mathcal{L}$, harmonic-mean face conductivities, automatic CFL sub-stepper, exact self-adjoint `FVMForwardFunction` (`float32`), and chunked checkpointing cross-check.
- `src/physics/stochastic_spde.py`: Variant B conservative stochastic flux module $\sigma\sqrt{\Delta t}\,\mathcal{D}^T\mathbf{K}_{\text{block}}^{1/2}\mathbf{Z}$ with closed-form $2\times 2$ PSD square root + optional masked readout noise $\sigma_{\text{obs}}$.
- `src/physics/materials.py`: Real-world engineering material library (Aluminum/Copper, Hardwood/Pine, GFRP, CFRP, Pyrolytic Graphite, Bi-Material Insulating Pockets) + fiber field generators (straight, sinusoidal, SDF-tangent contour, radial, concentric/vortex).
- `src/physics/geometries.py`: Analytical SDF / parametric generators for ID primitives (rectangles, disks, L/T-brackets, perforated plates) and OOD cross-sections (NACA 4-digit airfoil, spur gear, multi-bolt flange, slotted brake rotor) + initial thermal source generators (Gaussian hot-spots, rectangles, cracks/slits, rings).
- `tests/test_fvm_solver.py`, `tests/test_stochastic_spde.py`, `tests/test_materials_geometries.py`: Full automated `pytest` verification suite.

### Go / No-Go Quantitative Acceptance Gates (Phase 0)
| # | Gate | Quantitative Pass Criterion |
|---|---|---|
| **G0.1** | **Spatial Convergence Order** | Manufactured smooth anisotropic solution ($\theta = 30^\circ, r = 10$) across $N \in \{32, 64, 128\}$ achieves observed convergence order $p \ge 1.90$ ($\mathcal{O}(h^2)$). |
| **G0.2** | **Exact First-Law Energy Conservation** | Deterministic 500-step rollout on NACA airfoil & perforated plate yields relative thermal energy drift $\Delta E_{\text{rel}} < 10^{-6}$ (`float32`) and $< 10^{-13}$ (`float64`). |
| **G0.3** | **Zero Boundary & Diagonal Corner Leak** | Checkerboard void barrier test yields bit-exact `0.0` temperature in disconnected solid region and bit-exact `0.0` in all void pixels ($M=0$) after 500 steps (both deterministic and Variant B stochastic). |
| **G0.4** | **Self-Adjointness & Exact Gradient Flow** | Symmetry check $|\langle u, \mathcal{L}v\rangle - \langle \mathcal{L}u, v\rangle| / (\|u\|\|v\|\|\mathcal{L}\|) < 10^{-6}$; custom exact-adjoint backward matches native PyTorch autograd + finite differences to relative error $< 10^{-5}$. |
| **G0.5** | **Stability & Non-Negativity Audit** | Automatic CFL $\eta_{\text{CFL}} = 0.5$ guarantees strictly non-increasing $L^2$ norm $\|T^{n+1}\|_2 \le \|T^n\|_2$ across all 5 materials including $30:1$ graphite; strict non-negativity ($T \ge -10^{-7}$) in M-matrix regime ($r \le 5.83$ or grid-aligned); bounded undershoot audited and logged for extreme oblique step edges. |
| **G0.6** | **Discrete FDT Variance Scaling** | Empirical Variant B ensemble variance ($M_{\text{ens}} = 512$) at $t = t_{\max}$ remains bounded within $\pm 15\%$ of $\frac{\sigma^2}{2}(1 - e^{-2\lambda_m t})$ across modes and exhibits zero drift in total thermal energy ($|\Delta E_{\text{rel}}| < 10^{-6}$). |
| **G0.7** | **Geometry & SPD Integrity** | 100% of 500 sampled ID & OOD shapes have single connected solid component, wall thickness $\ge 4$ px, and strictly SPD tensors ($\lambda_{\min}(\mathbf{K}) > 0$ on all $M=1$ pixels). |

---

## Phase 1: Dataset Pipeline & Sanity Check ("Base 0")

**Goal:** Generate reproducible, frozen HDF5 datasets with strict ID/OOD separation, validate Classical Tikhonov (B1) as a strong tuned baseline, and pass a rapid single-batch / small-subset U-Net overfitting sanity check before scaling up compute.

### Deliverables
- `configs/data_generation.yaml`, `configs/b1_tikhonov.yaml`.
- `src/data/generate_dataset.py`, `src/data/dataset.py`: Deterministic HDF5 generation (`train.h5` 12k, `val.h5` 1k, `test_id.h5` 1k, `test_ood.h5` 800, optional `test_ood_128.h5` 200) and PyTorch `DataLoader` with GPU-batched online Variant B forward corruption for training.
- `src/models/unet.py`: Conditional 5-channel U-Net (~14.8M params) with log-warped sinusoidal time embeddings + AdaGN FiLM modulation.
- `src/baselines/tikhonov.py`: Matrix-free CG & projected L-BFGS-B Tikhonov solver ($H^1$ and $L^2$ regularizers, Hansen L-curve + validation oracle $\alpha^*(t)$ sweep).
- `tests/test_data.py`, `tests/test_models.py`: Strict OOD disjointness check, tensor shape verification, and bit-exact B2 vs. OURS parameter-parity test.

### Go / No-Go Quantitative Acceptance Gates (Phase 1)
| # | Gate | Quantitative Pass Criterion |
|---|---|---|
| **G1.1** | **Dataset Integrity & OOD Disjointness** | Automated `pytest` confirms zero NaN/Inf, exact 50/50 smooth vs. sharp defect balance, 200 samples per OOD shape class, and zero shape/fiber-topology/bi-material overlap between `train.h5` and `test_ood.h5`. |
| **G1.2** | **Horizon Ill-Posedness Check** | Empirical radial PSD on `val.h5` confirms high-frequency band ($k \ge k_{\text{Nyq}}/4$) is attenuated by $> 95\%$ at $t_{\max}$ while low-frequency mode $m=1$ retains $> 75\%$ energy. |
| **G1.3** | **Base 0 Overfit Sanity Check** | Conditional U-Net overfits a fixed batch of 32 anisotropic training samples to Masked RMSE $< 0.005$ (PSNR $> 46$ dB) within 1,500 steps with clean monotonic loss decay and zero NaN gradients. |
| **G1.4** | **B1 Tikhonov Baseline Readiness** | Matrix-free Tikhonov solver converges to $\|\nabla\|_2 < 10^{-7}$ in $< 150$ CG iterations, produces a clean L-curve corner, and achieves lower Masked RMSE than the raw observation $T_t$ on `val.h5` across all horizons $t$. |

---

## Phase 2: Full Conditional Model & Controlled L1 vs. L2 Loss Pilot

**Goal:** Build the unified training harness, empirically determine the optimal reconstruction loss $\mathcal{L}_{\text{rec}}$ (L1 vs. L2) under anisotropic blurring, and verify that iterative stochastic reverse sampling outperforms single-step prediction and produces meaningful variance.

### Deliverables
- `src/training/trainer.py`: Unified training loop with `bf16` U-Net / `float32` FVM precision split, EMA ($\beta = 0.999$), gradient clipping, W&B / TensorBoard + CSV structured logging, and best/latest checkpointing.
- `src/models/sampler.py`: Iterative Cold-Diffusion + Variant B stochastic reverse sampling loop ($S = 40$ macro steps, $K = 32$ ensemble members for UQ).
- `configs/pilot_l1_vs_l2.yaml`: Controlled 3-seed pilot (15k steps each, $\lambda_{\text{pde}} = 0$) comparing Masked L1 vs. Masked L2 (and Smooth-L1 $\beta = 0.05$ if trade-off exceeds 5%).
- Pilot decision memo logged in `paper/notes/pilot_l1_l2_summary.md`.

### Go / No-Go Quantitative Acceptance Gates (Phase 2)
| # | Gate | Quantitative Pass Criterion |
|---|---|---|
| **G2.1** | **Controlled L1 vs. L2 Selection** | Both L1 and L2 pilots completed over 3 seeds with full stratified metrics (smooth Gaussian vs. sharp defect RMSE, PSNR, SSIM, high-freq LSD). Winning $\mathcal{L}_{\text{rec}}$ locked based on pre-registered criteria (best sharp-defect SSIM & radial PSD recovery without $> 5\%$ smooth-RMSE degradation). |
| **G2.2** | **Iterative Reverse Sampling Advantage** | Multi-step reverse sampling ($S=40$) improves sharp-defect SSIM and high-frequency radial PSD over single-step direct prediction $\hat{T}_0(T_t)$ on `val.h5`, with zero numerical divergence across all 1,000 validation samples. |
| **G2.3** | **Initial B1 Beat Check** | Even before adding $\mathcal{L}_{\text{pde}}$, the 15k-step pilot anisotropic model outperforms tuned Tikhonov (B1) on Masked RMSE and sharp-defect SSIM on `val.h5`. |

---

## Phase 3: Physics Residual Integration ($\mathcal{L}_{\text{pde}}$) & Full 4-Model Multi-Seed Ablations

**Goal:** Integrate the exact-adjoint forward physics residual $\mathcal{L}_{\text{pde}}$, tune $\lambda_{\text{pde}}$ and reverse UQ temperature $\gamma_{\text{rev}}$ on validation data, and execute the full **5-seed benchmark suite** across all 4 mandatory configurations (B1, B2, A1, OURS).

### Deliverables
- `src/baselines/isotropic_ddpm.py`: Standard Conditional Isotropic DDPM baseline (B2) with exact 5-channel parameter parity (~14.8M params) and $K=32$ DDIM/DDPM UQ sampling.
- `configs/b2_isotropic_ddpm.yaml`, `configs/a1_aniso_no_pde.yaml`, `configs/ours_piad.yaml`.
- Validation sweep logs for $\lambda_{\text{pde}} \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$ and reverse noise scale $\gamma_{\text{rev}} \in [0.5, 1.5]$.
- Complete 5-seed trained checkpoints (`seeds: 101, 202, 303, 404, 505`) for B2, A1, and OURS (15 full training runs at 100k steps each) + full B1 evaluations.

### Go / No-Go Quantitative Acceptance Gates (Phase 3)
| # | Gate | Quantitative Pass Criterion |
|---|---|---|
| **G3.1** | **Training Stability & Parity** | All 15 runs (B2, A1, OURS $\times$ 5 seeds) finish 100k steps cleanly with zero NaN/Inf collapses and verified identical parameter counts (`B2 == A1 == OURS`). |
| **G3.2** | **Clear Anisotropic Dominance (A1 > B2)** | A1 beats B2 (Isotropic DDPM) on both ID and OOD Masked RMSE and SSIM with statistical significance ($p < 0.01$, paired Wilcoxon test across 5 seeds). |
| **G3.3** | **Physics Residual Gain (OURS > A1)** | OURS reduces Forward PDE Consistency Error $\mathcal{E}_{\text{pde}}$ by $\ge 25\%$ relative to A1 AND reduces unoptimized Energy Conservation Drift $\Delta E_{\text{rel}}$ (without energy loss in training!), while matching or improving OOD Masked RMSE and SSIM. |
| **G3.4** | **Classical Baseline Supremacy (OURS > B1)** | OURS beats oracle-tuned Tikhonov (B1) across sharp-edged defects (SSIM & high-freq radial PSD) and OOD geometries with clear margin ($p < 0.01$). |
| **G3.5** | **Calibrated Uncertainty Quantification** | On `val.h5`, calibrated $\gamma_{\text{rev}}$ yields positive Error–Std correlation ($r > 0.50$, $\rho_s > 0.50$) and nominal 90% predictive interval coverage within $[85\%, 95\%]$. |

---

## Phase 4: Compositional OOD Case Studies, Publication Figures & Manuscript Drafting

**Goal:** Run the complete statistical evaluation across all ID, OOD, and optional high-resolution ($128\times 128$) test suites, auto-generate all publication-ready LaTeX tables and 300 DPI vector figures, and assemble the complete MECENG 249 / publication-grade manuscript.

### Deliverables
- `src/evaluation/metrics.py`: Masked RMSE/PSNR/SSIM (stratified smooth vs. sharp), $\mathcal{E}_{\text{pde}}$, First-Law linear energy drift $\Delta E_{\text{rel}}$, radial 2D Fourier PSD & high-freq LSD, UQ Pearson/Spearman/ECE/coverage.
- `src/evaluation/export_tables.py`: Automated multi-seed mean $\pm$ std aggregation and LaTeX `.tex` table export (`Tables 1, 2, 3, S1, S2`).
- `src/evaluation/make_figures.py`: Vector-quality (PDF + 300 DPI PNG) publication figures:
  - `fig2_flagship_airfoil_grid.pdf` (CFRP NACA Airfoil with fiber quiver overlay + Gear, Flange, Rotor + error maps)
  - `fig3_ablation_id_vs_ood.pdf` (ID vs. OOD grouped bar & radar charts across B1, B2, A1, OURS)
  - `fig4_radial_fourier_psd.pdf` (Azimuthally averaged 2D power spectrum curves $T_0, T_t, \text{B1}, \text{B2}, \text{A1}, \text{OURS}$)
  - `fig5_uq_calibration.pdf` (Posterior mean, std, absolute error maps + reliability curve)
  - `fig6_physics_audit.pdf` (Unoptimized energy conservation drift $\Delta E_{\text{rel}}$ & forward residual $\mathcal{E}_{\text{pde}}$ distributions)
- Optional $128 \times 128$ high-resolution OOD stress-test evaluation (`test_ood_128.h5`).
- `paper/main.tex`: Complete LaTeX manuscript importing auto-generated tables and figures, written strictly under the **Light-Notation & Intuitive-Materials Editorial Policy** (concise core equations only—loss, continuum PDE, key metrics; no heavy FVM/materials-physics derivations in the main body), plus updated `README.md` populated with final verified numbers and hero figures.

### Go / No-Go Quantitative Acceptance Gates (Phase 4)
| # | Gate | Quantitative Pass Criterion |
|---|---|---|
| **G4.1** | **Full Zero-Shot OOD Verification** | All 4 OOD engineering shapes (NACA Airfoil, Spur Gear, Multi-Bolt Flange, Slotted Brake Rotor) and bi-material insulating pockets evaluated across all 4 models & 5 seeds with zero missing entries. |
| **G4.2** | **End-to-End Reproducibility Audit** | Single command reproduces all LaTeX tables and all 300 DPI PDF/PNG figures directly from saved evaluation JSON/CSV logs with zero hand-edited numbers. |
| **G4.3** | **Publication Polish & Editorial Check** | `paper/main.tex` compiles cleanly with zero LaTeX errors/undefined references; all figure fonts are legible at column width; main text adheres strictly to light mathematical notation and high-level intuitive materials framing (no heavy blueprint-style FVM/material derivations); `README.md` placeholder table updated with final verified results. |
