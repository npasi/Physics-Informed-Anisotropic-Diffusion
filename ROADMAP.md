# Execution Roadmap — Physics-Informed Anisotropic Diffusion Models: 2D IHCP

> **Current Status:** Phase 0 **DONE** · Phase 1 **DONE** · Phase 2 **DONE** · **Phase 3 NEXT (START HERE)** · Phase 4 PENDING  
> **Rule:** Never advance to Phase $k+1$ until every **Go / No-Go Gate** in Phase $k$ passes. Specifications and invariants are locked in [BLUEPRINT.md](BLUEPRINT.md).

## GPU Handoff Quick-Start (Starting from Phase 2)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,logging]"
pytest tests/ -v                                                                       # Expect: 17 passed
python -m src.data.generate_dataset --config configs/data_generation.yaml --device cuda # Regenerates frozen data/*.h5 (seed 42)
```

*(Binary HDF5 splits under `/data/` are gitignored; `generate_dataset.py` reproduces the exact frozen `12k / 1k / 1k / 800` splits deterministically on CUDA in < 1 minute. Add `--include-highres` when needed for Phase 4's optional $128\times 128$ stress test.)*

---

## Phase 0 — Differentiable Physics Engine & Unit Tests `[DONE]`

**Implemented & Verified:**
- `src/physics/fvm_solver.py` — Symmetric quadrant 9-pt FVM, bit-exact harmonic masking, automatic CFL ($\eta=0.5$), $O(1)$-VRAM exact self-adjoint `autograd.Function` (`fp32`).
- `src/physics/stochastic_spde.py` — Variant B conservative stochastic fluxes, closed-form $2\times 2$ PSD square root, quadratic macro schedule.
- `src/physics/materials.py` & `src/physics/geometries.py` — 5 engineering materials + OOD bi-material pockets, disjoint ID/OOD fiber topologies and 2D geometries, smooth/sharp thermal sources.
- `tests/test_{fvm_solver,stochastic_spde,materials_geometries}.py` — 14 unit tests passing.

| Gate | Status | Verified Result |
|---|:---:|---|
| **G0.1 Convergence** | PASS | Order $p \ge 1.90$ ($\mathcal{O}(h^2)$) on $N \in \{32,64,128\}$, $\theta=30^\circ, r=10$. |
| **G0.2 Conservation** | PASS | 500-step NACA airfoil & perforated plate: $\Delta E_{\text{rel}} < 10^{-6}$ (`fp32`), $< 10^{-13}$ (`fp64`). |
| **G0.3 Zero Leakage** | PASS | Bit-exact `0.0` across diagonal checkerboard void corners & $M=0$ (deterministic & Variant B). |
| **G0.4 Adjoint Flow** | PASS | Symmetry $< 10^{-13}$; exact-adjoint matches chunked checkpoint ($< 10^{-5}$) & `gradcheck`. |
| **G0.5 Stability** | PASS | Monotonic $L^2$ decay up to $30:1$ graphite; strict non-negativity in M-matrix regime; bounded oblique undershoot. |
| **G0.6 Discrete FDT** | PASS | 512-trajectory modal variance within $\pm 15\%$ of theory; stochastic $|\Delta E_{\text{rel}}| < 10^{-12}$. |
| **G0.7 Geometry/SPD** | PASS | 500/500 ID & OOD shapes (+ $128\times 128$) single 4-connected, wall $\ge 4\text{ px}$, strictly SPD on $M=1$. |

---

## Phase 1 — Dataset Pipeline & Base 0 Sanity Check `[DONE]`

**Implemented & Verified:**
- `src/data/generate_dataset.py` & `src/data/dataset.py` — Seeded HDF5 generator (`12k / 1k / 1k / 800`), `IHCPDataset`, online batched Variant B helper `sample_online_variant_b_batch`.
- `src/models/unet.py` — 5-channel `ConditionalUNet` (`27,020,481` params, ADM AdaGN zero-init, log-warped time embedding, $64\times 64$ & $128\times 128$ compatible, bit-exact B2/OURS parameter parity).
- `src/baselines/tikhonov.py` — Matrix-free `fp64` CG & non-negative L-BFGS-B using exact 9-color CSR stencil extraction, warm-started $\alpha$ continuation, and Hansen L-curve.
- `tests/test_{data,models}.py` & `src/evaluation/verify_phase1_gates.py` — 17 total pytest passing.

| Gate | Status | Verified Result |
|---|:---:|---|
| **G1.1 Data Integrity** | PASS | `12000/1000/1000/800` exact 50/50 smooth/sharp, 200/OOD shape, zero NaN/Inf, zero ID/OOD overlap. |
| **G1.2 Ill-Posedness** | PASS | `val.h5` at $t_{\max}$: HF power attenuation ($k \ge 8$) = `95.71%` (`> 95%`), mode-1 amp retention = `79.19%` (`> 75%`). |
| **G1.3 Base 0 Overfit** | PASS | 32 anisotropic samples overfit to Masked RMSE `0.00499` (`PSNR = 46.04 dB`) in 241 steps, zero NaNs. |
| **G1.4 B1 Readiness** | PASS | 100% CG convergence (`< 1e-7`) in $\le 67$ iters; beats raw $T_t$ on `t=0.002/0.006/0.012` (`0.113→0.083`, `0.094→0.047`, `0.165→0.123`). |

---

## Phase 2 — Unified Trainer, Reverse Sampler & L1 vs. L2 Pilot `[DONE]`

**Implemented & Verified:**
- `src/physics/fast_rollout.py` — CUDA-Graph FVM/Variant-B rollouts with per-sample `dt` and exact self-adjoint backward (`0.138 s/step` on H100 NVL).
- `src/training/trainer.py` — Unified PyTorch trainer (`bf16` U-Net + `fp32` FVM, AdamW + warmup + cosine LR + grad clip `1.0` + EMA `0.999`, strictly 2-term masked loss with `energy_loss_weight == 0.0`, atomic checkpoint/resume, multi-seed runner).
- `src/models/sampler.py` — Iterative Cold-Diffusion + Variant B stochastic reverse sampler (`S=40` quadratic steps, batched $B \times K$ UQ).
- `src/evaluation/{metrics,eval_b1_val,eval_pilot}.py` & `tests/test_training_sampler.py` — 32/32 pytest passing on CUDA.
- Ran `configs/pilot_l1_vs_l2.yaml` (3 seeds × 15k steps on H100 NVL) + B1 sweep on `val.h5`, logged results in `paper/notes/pilot_l1_l2_summary.md`, and locked `loss.rec_type: masked_l1` in `configs/{b2,a1,ours}*.yaml`.

| Gate | Status | Verified Result |
|---|:---:|---|
| **G2.1 Loss Selection** | PASS | Winner: **`masked_l1`** (`iter_det`: RMSE `0.0456 ± 0.0003`, smooth RMSE `0.0200` vs L2 `0.0243` [-17.9%], sharp SSIM `0.9510` vs `0.9324`, HF-LSD `0.9455 dB` vs `1.1043 dB`). No tie-breaker needed. |
| **G2.2 Sampling Gain** | PASS | `masked_l1` iterative (`S=40`, `iter_det`) improves over 1-step on all metrics with 0 NaNs: RMSE `0.0481→0.0456`, sharp SSIM `0.9477→0.9510`, HF-LSD `1.1634→0.9455 dB`, $\Delta E_{\text{rel}}$ `0.0218→0.0059`. |
| **G2.3 Early B1 Beat** | PASS | Every seed (`RMSE 0.0471–0.0483`, `SSIM_sharp 0.9459–0.9487`) beats tuned B1 across all protocols: L-curve (`0.0929 / 0.6253`), oracle $\alpha^*(t)$ (`0.0867 / 0.4936`), and per-sample oracle (`0.0842 / 0.4273`). |

---

## Phase 3 — Physics Residual Integration & 5-Seed Ablations `[NEXT — START HERE]`

**Files to Implement & Runs to Execute:**
1. `src/baselines/isotropic_ddpm.py` — Standard Conditional Isotropic DDPM (B2) reusing `ConditionalUNet(in_channels=5, log_warp_time=False, residual_t0_prediction=False)` with input `[M*x_tau, M*T_t, M*t_tilde, 0, M]` (bit-exact `27,020,481` parameter parity) and cosine schedule ($1000 \to 40$ sampling steps, $K=32$ UQ).
2. Validation sweeps on `data/val.h5`: tune $\lambda_{\text{pde}} \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$ (5k linear warmup) for OURS, reverse noise scale $\gamma_{\text{rev}} \in [0.5, 1.5]$ for UQ ECE, and oracle $\alpha^*(t)$ for B1 across $H^1 / L^2$.
3. Execute full **5-seed training (`101, 202, 303, 404, 505`, 100k steps, batch 64)** for `configs/b2_isotropic_ddpm.yaml`, `configs/a1_aniso_no_pde.yaml`, and `configs/ours_piad.yaml` (15 runs) + full B1 evaluation on `test_id.h5` and `test_ood.h5`.

| Gate | Pass Criterion |
|---|---|
| **G3.1 Parity & Stability** | All 15 runs finish 100k steps without collapse; verified bit-exact parameter parity (`B2 == A1 == OURS == 27,020,481`). |
| **G3.2 A1 > B2** | A1 beats isotropic B2 on ID & OOD Masked RMSE and SSIM ($p < 0.01$, paired Wilcoxon across 5 seeds). |
| **G3.3 OURS > A1** | OURS cuts $\mathcal{E}_{\text{pde}}$ by $\ge 25\%$ and lowers unoptimized $\Delta E_{\text{rel}}$ vs. A1 while matching/improving OOD RMSE & SSIM. |
| **G3.4 OURS > B1** | OURS outperforms oracle-tuned Tikhonov on sharp defects and OOD cross-sections ($p < 0.01$). |
| **G3.5 UQ Calibration** | Calibrated $\gamma_{\text{rev}}$ on `val.h5` achieves Error–Std $r > 0.50$, $\rho_s > 0.50$, and 90% interval coverage in $[85\%, 95\%]$. |

---

## Phase 4 — OOD Evaluation, Figures & Manuscript Drafting `[PENDING]`

**Files to Implement:**
- `src/evaluation/metrics.py` — Masked RMSE/PSNR/SSIM (global + smooth vs. sharp), $\mathcal{E}_{\text{pde}}$, unoptimized First-Law $\Delta E_{\text{rel}}$, mean-centered 2D radial Fourier PSD & high-freq LSD, UQ Pearson/Spearman/ECE/coverage.
- `src/evaluation/export_tables.py` — 5-seed mean $\pm$ std + Wilcoxon $p$-values $\to$ `paper/tables/*.tex` (Tables 1, 2, 3, S1, S2).
- `src/evaluation/make_figures.py` — 300 DPI vector PDF/PNG figures $\to$ `paper/figures/` (flagship CFRP NACA airfoil with fiber quiver + Gear/Flange/Rotor grid, ID vs. OOD ablation, radial PSD, UQ maps & reliability curve, energy drift & residual audit).
- Optional $128\times 128$ zero-shot OOD stress test (`--include-highres`).
- `paper/main.tex` + final `README.md` update.

| Gate | Pass Criterion |
|---|---|
| **G4.1 OOD Coverage** | Complete 5-seed metrics across all 4 OOD engineering geometries and bi-material pockets for B1, B2, A1, OURS. |
| **G4.2 Reproducibility** | Single-command export of all LaTeX tables and 300 DPI PDF/PNG figures directly from logged JSON/CSV outputs. |
| **G4.3 Paper Editorial** | `paper/main.tex` compiles cleanly; adheres strictly to **light mathematical notation** (core equations only: loss, compact continuum PDE, primary metrics) and **intuitive high-level materials framing** without heavy blueprint-style FVM/material derivations. |
