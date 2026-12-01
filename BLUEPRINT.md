# Technical Blueprint — Physics-Informed Anisotropic Diffusion Models: 2D Inverse Heat Conduction Problem

**Repository:** `npasi/Physics-Informed-Anisotropic-Diffusion` (`piad-ihcp`)  
**Hard Constraints:** Strictly 2D Cartesian domain $\Omega = [0,1]^2$; Conditional U-Net backbone (no 3D, no FNO/Operator Learning); strictly 2-term masked training loss (no explicit thermal energy conservation penalty).

> **Blueprint vs. Paper Policy:** This document locks exact numerical and engineering specifications for implementation and verification. The final manuscript (`paper/main.tex`) must remain much lighter in notation—retaining formal equations only for the core continuum dynamics, 2-term loss, and primary metrics—and keep material physics intuitive and high-level rather than deeply theoretical.

---

## 1. Literature Grounding

- **IHCP & Regularization:** Backward heat conduction is exponentially ill-posed ($\exp(-t\,\mathbf{k}^T\mathbf{K}\mathbf{k})$ attenuation; Beck, Blackwell & St. Clair, 1985). Classical Tikhonov inversion (Tikhonov & Arsenin, 1977; Hansen L-curve, 1992) trades edge sharpness against noise blow-up.
- **PDE-Based & Cold Diffusion:** Inverse Heat Dissipation Models (Rissanen et al., *ICLR* 2023), Blurring Diffusion (Hoogeboom & Salimans, *ICLR* 2023), and Cold Diffusion (Bansal et al., *NeurIPS* 2023) establish $x_0$-prediction and residual-corrected reverse sampling for non-Gaussian degradations, but address only isotropic blurs on unmasked images.
- **Physics-Informed Diffusion:** Bastek, Sun & Kochmann (*ICLR* 2025, `arXiv:2403.14404`) enforce PDE residuals directly during diffusion training without inference-time overhead (contrasting with inference guidance such as DPS; Chung et al., *ICLR* 2023).
- **Anisotropic FVM & Fluctuating Hydrodynamics:** Symmetric 9-point / MPFA schemes (Aavatsmark, 2002; Günter et al., 2005; Sharma & Hammett, 2007) control cross-derivative error on heterogeneous tensors; conservative FV fluctuating hydrodynamics (Donev et al., *CAMCoS*, 2010) specifies discrete fluctuation–dissipation balance $\mathcal{S}\mathcal{S}^T = -2\mathcal{L}$.

---

## 2. Governing Problem & Shape–Material Decoupling

- **Domain & Grid:** $\Omega = [0,1]^2$, uniform $N \times N$ cell-centered grid ($N=64$, $h=1/64$; optional $N=128$ validation). Dimensionless excess temperature $T \ge 0$ with $\max_{M=1} T_0 \in [0.8, 1.0]$.
- **Adiabatic BCs:** Homogeneous Neumann ($\mathbf{n}\cdot\mathbf{K}_{\text{eff}}\nabla T = 0$) on all exterior borders and interior holes, preserving total linear thermal energy $\int_{\Omega_{\text{solid}}} T\,dA$ under deterministic transport.
- **Tensor & Masking:** Given local fiber angle $\theta(x,y) \in [0,\pi)$ and conductivities $k_\parallel \ge k_\perp > 0$:
  $$\mathbf{K}_{\text{mat}} = \mathbf{R}(\theta)\operatorname{diag}(k_\parallel, k_\perp)\mathbf{R}(\theta)^T, \qquad \mathbf{K}_{\text{eff}}(x,y) = M(x,y)\,\mathbf{K}_{\text{mat}}(x,y), \quad M \in \{0,1\}.$$
- **Goal:** Sample from $p(T_0 \mid T_t, \mathbf{K}_{\text{eff}}, M, t)$ strictly inside $M=1$.

---

## 3. Conservative 9-Point Symmetric FVM Engine (`src/physics/fvm_solver.py`)

### 3.1 Symmetric Quadrant Discretization

Each cell $(i,j)$ is split into four equal quadrants $q \in \{\text{NE}, \text{NW}, \text{SE}, \text{SW}\}$ anchored at $(i,j)$, each pairing one horizontal face $e_x$ and one vertical face $e_y$ with one-sided differences $\mathbf{g}_{i,j}^q = (g_x^q, g_y^q)^T$.

- **Bit-Exact Masked Harmonic Face Conductivities** (identically `0.0` on exterior edges and solid–void interfaces):
  $$k_{xx, i+1/2, j}^{\text{harm}} = M_{i,j}M_{i+1,j}\frac{2\,k_{xx,i,j}\,k_{xx,i+1,j}}{k_{xx,i,j}+k_{xx,i+1,j}}, \qquad k_{yy, i, j+1/2}^{\text{harm}} = M_{i,j}M_{i,j+1}\frac{2\,k_{yy,i,j}\,k_{yy,i,j+1}}{k_{yy,i,j}+k_{yy,i,j+1}}.$$
- **Guaranteed-PSD Quadrant Tensor:** With $\rho_{i,j} = k_{xy,i,j}/\sqrt{k_{xx,i,j}k_{yy,i,j}} \in (-1,1)$ on $M_{i,j}=1$:
  $$\mathbf{K}_{i,j}^q = \begin{pmatrix} k_{xx,e_x}^{\text{harm}} & \rho_{i,j}\sqrt{k_{xx,e_x}^{\text{harm}}k_{yy,e_y}^{\text{harm}}} \\ \rho_{i,j}\sqrt{k_{xx,e_x}^{\text{harm}}k_{yy,e_y}^{\text{harm}}} & k_{yy,e_y}^{\text{harm}} \end{pmatrix}, \qquad \det(\mathbf{K}_{i,j}^q) = k_{xx,e_x}^{\text{harm}}k_{yy,e_y}^{\text{harm}}(1-\rho_{i,j}^2) \ge 0.$$
- **Flux Divergence:** Quadrant flux $\mathbf{q}_{i,j}^q = -\mathbf{K}_{i,j}^q \mathbf{g}_{i,j}^q$; net face flux $F^x_{i+1/2,j} = \frac{1}{4}(q_{x,i,j}^{\text{NE}} + q_{x,i,j}^{\text{SE}} + q_{x,i+1,j}^{\text{NW}} + q_{x,i+1,j}^{\text{SW}})$ (analogously $F^y_{i,j+1/2}$); update:
  $$(\mathcal{L}T)_{i,j} = -\frac{F^x_{i+1/2,j}-F^x_{i-1/2,j}}{h} - \frac{F^y_{i,j+1/2}-F^y_{i,j-1/2}}{h}.$$

**Properties:**
1. **$\mathcal{O}(h^2)$ consistent** with the standard symmetric 9-point stencil on smooth interiors.
2. **Exact self-adjointness & dissipation:** $\mathcal{L} = -\mathcal{D}^T\mathbf{K}_{\text{block}}\mathcal{D} = \mathcal{L}^T \preceq 0$.
3. **Zero boundary & diagonal corner leak:** Solid–void faces yield $F \equiv 0$; diagonal cells couple only through cardinal neighbors, so checkerboard void corners transmit `0.0` heat; 1-cell-wide struts retain axial conduction.
4. **Conservation & monotonicity:** $\sum M\mathcal{L}T = 0$ to machine precision ($<10^{-6}$ in `fp32`). Strict M-matrix non-negativity holds for $|k_{xy}| \le \min(k_{xx}, k_{yy})$ ($r \le 5.83$ or grid-aligned fibers); for oblique $r \in [10, 30]$, linear stencils allow minor bounded undershoots near step edges (Sharma & Hammett, 2007), which are audited in `pytest` rather than introducing non-smooth limiters that break $\mathcal{L}=\mathcal{L}^T$.

### 3.2 Automatic CFL & $O(1)$-Memory Exact Adjoint

Since $\lambda_{\max}(-\mathcal{L}) \le \frac{8 k_{\max}}{h^2}$ ($k_{\max} = \max_{M=1} k_\parallel$), we set $\Delta t = \eta_{\text{CFL}}\frac{h^2}{4 k_{\max}}$ with $\eta_{\text{CFL}} = 0.5$ ($\Delta t = \frac{h^2}{8 k_{\max}}$). All eigenvalues of $\mathbf{A} = \mathbf{I} + \Delta t\mathcal{L}$ lie in $[0,1]$, ensuring oscillation-free decay and $\|\partial\mathcal{F}^t/\partial\hat{T}_0\|_2 \le 1$ (exploding gradients impossible).

Because $\mathcal{F}^t = \mathbf{A}^{N_{\text{steps}}}$ is linear and self-adjoint, `FVMForwardFunction(torch.autograd.Function)` executes both forward and backward passes in `float32` under `torch.no_grad()` using the exact same operator $\mathbf{A}^{N_{\text{steps}}}$, requiring **$O(1)$ VRAM** even at $N=128$ (verified against chunked `torch.utils.checkpoint` to $<10^{-5}$ relative error).

---

## 4. Variant B Forward Process (`src/physics/stochastic_spde.py`)

$$dT = \nabla\cdot(\mathbf{K}_{\text{eff}}\nabla T)\,dt + \sigma\,\nabla\cdot(M\,\mathbf{K}_{\text{eff}}^{1/2}\,d\mathbf{W}_t)$$

Using the factorization $\mathcal{L} = -\mathcal{D}^T\mathbf{K}_{\text{block}}\mathcal{D}$, each micro-step draws $\mathbf{Z}_{i,j}^q \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ and applies:
$$T^{n+1} = T^n + \Delta t\,\mathcal{L}T^n + \sigma\sqrt{\Delta t}\,\mathcal{D}^T\mathbf{K}_{\text{block}}^{1/2}\mathbf{Z}^n, \qquad T_t^{\text{obs}} = M\odot(T(t) + \epsilon_{\text{obs}}), \quad \epsilon_{\text{obs}} \sim \mathcal{N}(0, \sigma_{\text{obs}}^2\mathbf{I}).$$

For each quadrant tensor $\mathbf{K}^q = \begin{pmatrix}a & c \\ c & b\end{pmatrix}$, the symmetric PSD square root is evaluated branchlessly in closed form ($s = \sqrt{\max(ab-c^2,0)}$, $\tau = \sqrt{a+b+2s}$):
$$(\mathbf{K}^q)^{1/2} = \frac{1}{\tau}\begin{pmatrix}a+s & c \\ c & b+s\end{pmatrix} \quad (a+b>0,\; \text{else }\mathbf{0}).$$

- **Exact Properties:** Stochastic fluxes scale with $\sqrt{k_{ij}}$, vanish identically across $M=0$, conserve $\sum M T$ at every step, and satisfy bounded modal variance $\operatorname{Var}_m(t) = \frac{\sigma^2}{2}(1 - e^{-2\lambda_m t}) \le \frac{\sigma^2}{2}$.
- **Calibrated Horizon & Noise:** $t_{\max} = 0.012$ ($S = 40$ quadratic macro-steps $t_s = t_{\max}(s/S)^2$, $\sim 394$ micro-steps at $N=64, k_{\max}=1.0$), $\sigma = 0.02$ (equilibrium RMS $\approx 0.014$), $\sigma_{\text{obs}} = 0.01$. At $t_{\max}$ for CFRP ($20:1$), $\ell_\parallel \approx 10\text{ px}$ vs. $\ell_\perp \approx 2.2\text{ px}$; mode $m=1$ retains $89\%$ energy while mode $m=8$ decays by $99.95\%$.

---

## 5. Reverse Architecture, Loss & UQ Sampling (`src/models/`)

- **Conditional U-Net (`27,020,481` params):** Input $(B, 5, H, W) = [M T_t, M k_{xx}, M k_{xy}, M k_{yy}, M]$; log-warped continuous time $\tilde{t} = \frac{\ln(1+t/10^{-4})}{\ln(1+t_{\max}/10^{-4})} \to \text{SinEmb}(128) \to \text{MLP}(256)$ injected via ADM zero-initialized AdaGN FiLM into every ResBlock (`conv2` scaled by `0.1`, zero-initialized output conv). Four levels: $C \in \{64, 128, 256, 512\}$ (2 ResBlocks/level; 4-head self-attention at $16\times 16$ and $8\times 8$; `Nearest+Conv` upsampling). Residual prediction: $\hat{T}_0 = M\odot(T_t + f_\theta)$, avoiding unstable division by attenuated singular values.
- **Strictly 2-Term Masked Loss** (normalized by active pixels $N_M = \sum M$; zero energy penalty):
  $$\mathcal{L}_{\text{tot}} = \mathcal{L}_{\text{rec}}(M\odot\hat{T}_0,\, M\odot T_0) + \frac{\lambda_{\text{pde}}}{N_M}\left\Vert M\odot\left(\mathcal{F}^t(\hat{T}_0; \mathbf{K}_{\text{eff}}, M) - T_t\right)\right\Vert_2^2.$$
  Phase 2 runs a 3-seed, 15k-step pilot ($\lambda_{\text{pde}}=0$) comparing masked L1 vs. L2 (Smooth-L1 $\beta=0.05$ tie-breaker only if trade-off $>5\%$), locking the winner on sharp-defect SSIM + high-frequency radial PSD without $>5\%$ smooth-RMSE loss.
- **Stochastic Reverse UQ Sampler ($K=32$):** From $T^{(s)} = T_{t_s}$, iterate $j = s, \dots, 1$:
  $$T^{(j-1)} = T^{(j)} - \mathcal{F}^{t_j}(\hat{T}_0^{(j)}) + \mathcal{F}^{t_{j-1}}(\hat{T}_0^{(j)}) + \gamma_{\text{rev}}\,\sigma\sqrt{t_j - t_{j-1}}\,\mathcal{D}^T\mathbf{K}_{\text{block}}^{1/2}\mathbf{Z}_j \quad (j>1), \qquad \hat{T}_0 = \hat{T}_0^{(1)}.$$
  Reverse noise scale $\gamma_{\text{rev}} \in [0.5, 1.5]$ is calibrated once on `val.h5` for Expected Calibration Error (ECE).

---

## 6. Materials, Geometries & Zero-Shot OOD Split (`src/physics/`)

| Material | Physical Ref ($\text{W/(m}\cdot\text{K)}$) | Ratio $k_\parallel/k_\perp$ | Dim. $(k_\parallel, k_\perp)$ | Split |
|---|---|---|---|---|
| Aluminum / Copper | Al 6061: $167/167$ | $1:1$ | $(0.80, 0.80)$ | Train, ID, OOD |
| Hardwood / Pine | Oak/Pine: $0.35/0.14$ | $2.5:1$ | $(0.45, 0.18)$ | Train, ID, OOD |
| Fiberglass / GFRP | E-glass/epoxy: $1.2/0.25$ | $4\text{--}6:1$ | $(0.65, k_\parallel/r)$ | Train, ID, OOD |
| Carbon Fiber / CFRP *(Flagship)* | T300–T1000: $10/0.65$ | $10\text{--}20:1$ | $(1.00, k_\parallel/r)$ | Train, ID, OOD |
| Pyrolytic Graphite | PGS composite: $300/10$ | $25\text{--}30:1$ | $(1.00, k_\parallel/r)$ | Train, ID, OOD |
| Bi-Material Hybrid | CFRP/Al + Ceramic/Epoxy pocket | Host $r$ + $k_{\text{p}} \in [0.025,0.06]$ | Host / $k_{\text{p}}$ | **OOD Only** |

All masks use exact SDF/parametric definitions with wall thickness $\ge 4\text{ px}$ and single connected component:
- **Train / Val / ID-Test:** Shapes = `{rectangular plate, circular disk, L/T-bracket, plate/disk with 1–3 lightening holes}`. Fibers = `{straight unidirectional, smooth sinusoidal}` (single-material only).
- **Zero-Shot OOD-Test:** Shapes = `{NACA 4-digit airfoil (closed TE -0.1036x^4, optional spar cavity), involute spur gear (8–12 teeth + bore), multi-bolt circular flange (6–8 holes), slotted brake rotor (6–8 angled slots)}`. Fibers = `{SDF-tangent contour-following, radial, concentric/vortex}` + unseen bi-material insulating pockets.
- **Initial Sources ($T_0$, strictly in $M=1$):** 50% smooth Gaussian hot-spots (1–4 peaks, $\sigma_k \in [0.035, 0.085]$); 50% sharp-edged defects (rotated rectangles, $2\text{--}3\text{ px}$ cracks/slits, annular rings).

---

## 7. Experimental Protocol, Baselines & Evaluation

- **HDF5 Splits (Seed `42`):** `train.h5` (12,000, GPU-batched online Variant B noise), `val.h5` (1,000 frozen), `test_id.h5` (1,000 frozen, stratified horizons $t \in \{0.002, 0.006, 0.012\}$ + uniform), `test_ood.h5` (800 frozen, 200/shape), optional `test_ood_128.h5` (200 at $128\times 128$).
- **Training (Identical across B2, A1, OURS):** 5 seeds (`101–505`), 100k steps, batch 64, AdamW ($\text{lr}=2\times 10^{-4}$, wd $10^{-4}$, 2k warmup + cosine decay, clip $1.0$, EMA $0.999$), `bf16` U-Net / `fp32` FVM. $\lambda_{\text{pde}}$ swept on `val.h5` over $\{0.1, 0.5, 1.0, 2.0, 5.0\}$ with 5k linear warmup.
- **Fair Baselines:**
  - **B1 (Tikhonov):** Exact 9-color CSR sparse FVM extraction in `fp64` with matrix-free CG / projected L-BFGS-B ($T\ge 0$, $\|\nabla\|_2 < 10^{-7}$), $H^1$ vs. $L^2$ regularizer, warm-started continuation over $\alpha \in [10^{-7}, 10^{-1}]$ (25 log-grid points) tuned via both Hansen L-curve and validation oracle $\alpha^*(t)$.
  - **B2 (Isotropic DDPM):** Bit-exact identical 5-channel U-Net (`27,020,481` params, input $[M x_\tau, M T_t, M\tilde{t}, 0, M]$), cosine schedule, 40 reverse steps, $K=32$ UQ samples.
- **Metrics (Masked $M=1$, 5-seed mean $\pm$ std + paired Wilcoxon $p$):** RMSE, PSNR, SSIM (global + smooth vs. sharp); forward residual $\mathcal{E}_{\text{pde}}$; unoptimized First-Law energy drift $\Delta E_{\text{rel}} = |\sum M\hat{T}_0 - \sum M T_t| / \sum M T_t$; azimuthally averaged 2D radial Fourier PSD (computed on solid-mean-centered $(T-\bar{T}_M)\odot M$) & high-freq LSD ($k \ge k_{\text{Nyq}}/4$); UQ Error–Std Pearson $r$, Spearman $\rho_s$, ECE, and 90%/95% coverage.

---

## 8. Self-Audit Verification Matrix

| Check | Risk Audited | Mitigation & Test Gate |
|---|---|---|
| **Physical Leak** | Cross-derivative leakage across void holes/corners | Masked harmonic quadrant FVM $\implies$ bit-exact `0.0` flux across holes & checkerboard corners (`test_no_diagonal_corner_leak`). |
| **Fair Baselines** | Weak B1 tuning or smaller B2 network | B1 oracle-tuned $\alpha^*(t)$ to $\|\nabla\|_2<10^{-7}$; B2 bit-exact identical U-Net & 100k/5-seed budget (`test_b2_ours_param_parity`). |
| **OOD Disjointness** | Shape, fiber, or bi-material leakage into Train | Disjoint shape/fiber/heterogeneity sets verified by `test_strict_ood_disjointness`. |
| **Gradients & VRAM** | Exploding gradients or OOM over 400–1600 FVM steps | $\eta_{\text{CFL}}=0.5 \implies \|\mathbf{A}\|_2\le 1$; self-adjoint `fp32` `autograd.Function` ($O(1)$ VRAM; `test_exact_adjoint_gradcheck`). |
| **Scope Discipline** | 3D, FNO, or energy loss creep | Strictly 2D, U-Net, 2-term loss (`energy_loss_weight: 0.0` enforced in configs). |

---

## 9. Paper-to-Code Traceability

| Paper Artifact | Content | Script & Configs |
|---|---|---|
| **Table 1** | 4-model ID vs. OOD ablation (5 seeds) | `src/evaluation/export_tables.py --table main` (`b1, b2, a1, ours`) |
| **Table 2** | Per-geometry OOD breakdown + bi-material pockets | `src/evaluation/export_tables.py --table ood` |
| **Table 3** | $K=32$ UQ calibration (Pearson/Spearman/ECE/coverage) | `src/evaluation/export_tables.py --table uq` |
| **Table S1–S2** | FVM verification & L1/L2 + $\lambda_{\text{pde}}$ pilots | `pytest tests/` + `export_tables.py --table ablations` |
| **Fig. 1–2** | Method schematic + Flagship CFRP NACA Airfoil (with fiber quiver) & OOD grid | `make_figures.py --fig flagship` |
| **Fig. 3–6** | ID vs. OOD ablation, Radial Fourier PSD, UQ maps/reliability, Physics audit ($\Delta E_{\text{rel}}, \mathcal{E}_{\text{pde}}$) | `make_figures.py --fig {ablation,spectrum,uq,physics_audit}` |
