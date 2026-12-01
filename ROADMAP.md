# Execution Roadmap — Physics-Informed Anisotropic Diffusion Models: 2D IHCP

Advancing from Phase $k$ to Phase $k+1$ requires all **Go / No-Go Gates** in Phase $k$ to pass. Implementation starts after sign-off on [BLUEPRINT.md](BLUEPRINT.md).

---

## Phase 0 — Differentiable Physics Engine & Unit Tests

**Scope:** `src/physics/{fvm_solver,stochastic_spde,materials,geometries}.py` and `tests/test_{fvm_solver,stochastic_spde,materials_geometries}.py`.

| Gate | Pass Criterion |
|---|---|
| **G0.1 Convergence** | Manufactured anisotropic test ($\theta=30^\circ, r=10$) over $N \in \{32,64,128\}$ achieves order $p \ge 1.90$. |
| **G0.2 Conservation** | 500-step deterministic rollout on NACA airfoil & perforated plate: $\Delta E_{\text{rel}} < 10^{-6}$ (`fp32`), $< 10^{-13}$ (`fp64`). |
| **G0.3 Zero Leakage** | Checkerboard void barrier transmits bit-exact `0.0` heat across corners and into $M=0$ (deterministic & Variant B). |
| **G0.4 Adjoint Flow** | Symmetry error $< 10^{-6}$; $O(1)$-VRAM exact-adjoint backward matches native autograd & finite diff to $< 10^{-5}$. |
| **G0.5 Stability** | $\eta_{\text{CFL}}=0.5$ yields $\|T^{n+1}\|_2 \le \|T^n\|_2$ up to $30:1$ graphite; strict $T \ge -10^{-7}$ in M-matrix regime; bounded undershoot logged for oblique steps. |
| **G0.6 Discrete FDT** | Variant B ensemble ($M_{\text{ens}}=512$) modal variance within $\pm 15\%$ of $\frac{\sigma^2}{2}(1-e^{-2\lambda_m t})$ with $|\Delta E_{\text{rel}}| < 10^{-6}$. |
| **G0.7 Geometry/SPD** | 100% of 500 ID & OOD samples are single-component, wall thickness $\ge 4\text{ px}$, and strictly SPD on $M=1$. |

---

## Phase 1 — Dataset Pipeline & Base 0 Sanity Check

**Scope:** `src/data/{generate_dataset,dataset}.py`, `src/models/unet.py`, `src/baselines/tikhonov.py`, `tests/test_{data,models}.py`.

| Gate | Pass Criterion |
|---|---|
| **G1.1 Data Integrity** | Frozen `.h5` splits (`12k/1k/1k/800`) have zero NaN/Inf, 50/50 smooth/sharp balance, and zero ID/OOD shape/fiber/bi-material overlap. |
| **G1.2 Ill-Posedness** | On `val.h5` at $t_{\max}$, radial PSD band $k \ge k_{\text{Nyq}}/4$ is attenuated $> 95\%$ while mode $m=1$ retains $> 75\%$ energy. |
| **G1.3 Base 0 Overfit** | U-Net overfits 32 anisotropic samples to Masked RMSE $< 0.005$ (PSNR $> 46\text{ dB}$) within 1,500 steps with zero NaNs. |
| **G1.4 B1 Readiness** | Matrix-free Tikhonov converges ($\|\nabla\|_2 < 10^{-7}$ in $< 150$ iters), shows clean L-curve corner, and beats raw $T_t$ across all $t$. |

---

## Phase 2 — Unified Trainer, Reverse Sampler & L1 vs. L2 Pilot

**Scope:** `src/training/trainer.py`, `src/models/sampler.py`, `configs/pilot_l1_vs_l2.yaml`, `paper/notes/pilot_l1_l2_summary.md`.

| Gate | Pass Criterion |
|---|---|
| **G2.1 Loss Selection** | 3-seed, 15k-step pilot ($\lambda_{\text{pde}}=0$) locks winning $\mathcal{L}_{\text{rec}}$ (best sharp-defect SSIM & high-freq LSD without $> 5\%$ smooth-RMSE loss). |
| **G2.2 Sampling Gain** | Iterative reverse sampling ($S=40$) improves sharp-defect SSIM & radial PSD over 1-step prediction on `val.h5` with zero divergence. |
| **G2.3 Early B1 Beat** | 15k-step anisotropic pilot beats tuned B1 on Masked RMSE and sharp-defect SSIM on `val.h5`. |

---

## Phase 3 — Physics Residual Integration & 5-Seed Ablations

**Scope:** `src/baselines/isotropic_ddpm.py`, `configs/{b2_isotropic_ddpm,a1_aniso_no_pde,ours_piad}.yaml`, full 15-run (B2, A1, OURS $\times$ 5 seeds, 100k steps) training & $\lambda_{\text{pde}} / \gamma_{\text{rev}}$ tuning.

| Gate | Pass Criterion |
|---|---|
| **G3.1 Parity & Stability** | All 15 runs complete 100k steps without collapse; verified bit-exact parameter parity (`B2 == A1 == OURS`). |
| **G3.2 A1 > B2** | A1 beats isotropic B2 on ID & OOD Masked RMSE and SSIM ($p < 0.01$, paired Wilcoxon across 5 seeds). |
| **G3.3 OURS > A1** | OURS cuts $\mathcal{E}_{\text{pde}}$ by $\ge 25\%$ and lowers unoptimized $\Delta E_{\text{rel}}$ vs. A1 while matching/improving OOD RMSE & SSIM. |
| **G3.4 OURS > B1** | OURS outperforms oracle-tuned Tikhonov on sharp defects and OOD cross-sections ($p < 0.01$). |
| **G3.5 UQ Calibration** | Calibrated $\gamma_{\text{rev}}$ on `val.h5` achieves Error–Std $r > 0.50$, $\rho_s > 0.50$, and 90% interval coverage in $[85\%, 95\%]$. |

---

## Phase 4 — OOD Evaluation, Figures & Manuscript Drafting

**Scope:** `src/evaluation/{metrics,export_tables,make_figures}.py`, optional $128\times 128$ OOD evaluation, `paper/main.tex`, final `README.md` update.

| Gate | Pass Criterion |
|---|---|
| **G4.1 OOD Coverage** | Complete 5-seed metrics across all 4 OOD engineering geometries and bi-material pockets for B1, B2, A1, OURS. |
| **G4.2 Reproducibility** | Single-command export of all LaTeX tables and 300 DPI PDF/PNG figures directly from logged JSON/CSV outputs. |
| **G4.3 Paper Editorial** | `paper/main.tex` compiles cleanly; adheres strictly to **light mathematical notation** (core equations only: loss, continuum PDE, key metrics) and **intuitive high-level materials framing** without heavy blueprint-style FVM/material derivations. |
