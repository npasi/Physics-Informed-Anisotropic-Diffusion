# Physics-Informed Anisotropic Diffusion Models: 2D Inverse Heat Conduction Problem

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*UC Berkeley — MECENG 249 Research Repository* · [Technical Blueprint](BLUEPRINT.md) · [Execution Roadmap](ROADMAP.md)

---

## Overview

We study the 2D **Inverse Heat Conduction Problem (IHCP)**: recovering an unknown initial temperature field $T_0(x,y)$ from a diffused, noisy thermal observation $T_t(x,y)$ inside arbitrarily shaped, thermally insulated anisotropic components ($\Omega = [0,1]^2$). Because heat dissipation exponentially damps high-frequency modes along directional fiber axes while halting at interior holes and cutouts, classical variational inversion (Tikhonov) over-smooths sharp defects and standard isotropic diffusion models ignore directional transport.

Our framework aligns generative diffusion directly with the underlying anisotropic transport dynamics:

- **Shape–Material Decoupling:** Binary geometry mask $M(x,y) \in \{0,1\}$ decouples macroscopic shape from the symmetric positive-definite conductivity tensor $\mathbf{K}_{\text{mat}}(x,y)$ via $\mathbf{K}_{\text{eff}} = M \cdot \mathbf{K}_{\text{mat}}$, discretized with a conservative, self-adjoint 9-point FVM stencil and harmonic-mean adiabatic boundaries.
- **Fluctuating Anisotropic Forward Process:** Corrupts $T_0$ along the conservative anisotropic SPDE $dT = \nabla\cdot(\mathbf{K}_{\text{eff}}\nabla T)\,dt + \sigma\nabla\cdot(M\mathbf{K}_{\text{eff}}^{1/2}\,d\mathbf{W}_t)$ rather than isotropic Gaussian noise.
- **Physics-Informed Reverse U-Net & UQ:** A 5-channel Conditional U-Net predicts $\hat{T}_0$ from $[T_t, k_{xx}, k_{xy}, k_{yy}, M]$ and $t$ using a strictly 2-term masked loss ($\mathcal{L}_{\text{rec}} + \lambda_{\text{pde}}\mathcal{L}_{\text{pde}}$), leaving First-Law thermal energy conservation as an unoptimized evaluation audit. Iterative stochastic reverse sampling ($K=32$) provides calibrated pixel-wise uncertainty.
- **Zero-Shot OOD Benchmark:** Trained exclusively on geometric primitives and straight/wavy single-material layups; tested zero-shot on complex 2D engineering cross-sections (CFRP NACA airfoil, spur gear, multi-bolt flange, slotted brake rotor), curved/radial/vortex fibers, and unseen bi-material insulating pockets.

```mermaid
flowchart LR
    A["Mask M & Tensor K_mat"] --> B["K_eff = M * K_mat"]
    T0["Initial T_0"] --> F["Conservative 9-pt FVM\n+ Anisotropic Noise"]
    B --> F
    F --> Tt["Observed T_t"]
    Tt --> U["Conditional U-Net\n[T_t, K_eff, M, t]"]
    B --> U
    U --> Hat["Predicted T_0_hat\n(K=32 UQ Samples)"]
    Hat --> L1["L_rec(M*T_0_hat, M*T_0)"]
    Hat --> F2["Adjoint FVM F^t"]
    F2 --> L2["lambda_pde ||M*(F^t(T_0_hat) - T_t)||_2^2"]
```

---

## Experimental Matrix

All models share identical ID/OOD test splits and 5-seed evaluation (masked strictly to $M=1$). Quantitative results will populate below upon completing Phases 3–4.

| ID | Method | Inputs | Forward Process | $\lambda_{\text{pde}}$ | ID / OOD RMSE | OOD Sharp SSIM | $\Delta E_{\text{rel}}$ *(unopt.)* |
|---|---|---|---|---:|:---:|:---:|:---:|
| **B1** | Classical Tikhonov (CG / L-BFGS-B) | $\mathbf{K}_{\text{eff}}, M$ | Deterministic FVM | N/A | — | — | — |
| **B2** | Conditional Isotropic DDPM | $T_t, M, t$ | Isotropic Gaussian | $0$ | — | — | — |
| **A1** | Anisotropic Diffusion *(no physics loss)* | $T_t, \mathbf{K}_{\text{eff}}, M, t$ | Anisotropic SPDE | $0$ | — | — | — |
| **OURS** | **Physics-Informed Anisotropic Diffusion** | $T_t, \mathbf{K}_{\text{eff}}, M, t$ | Anisotropic SPDE | $>0$ | — | — | — |

---

## Repository Layout

```text
├── BLUEPRINT.md      # Numerical discretization, architecture, protocols & audit
├── ROADMAP.md        # Phased milestones and Go/No-Go verification gates
├── configs/          # Experiment YAML configs (data, L1/L2 pilot, B1, B2, A1, OURS)
├── src/
│   ├── physics/      # 9-pt FVM solver, Variant B SPDE, materials & 2D geometries
│   ├── data/         # Seeded HDF5 dataset generator & PyTorch DataLoaders
│   ├── models/       # 5-channel Conditional U-Net & stochastic UQ reverse sampler
│   ├── baselines/    # Tuned Tikhonov (B1) & parameter-matched Isotropic DDPM (B2)
│   ├── training/     # Mixed-precision (bf16/fp32) trainer, EMA & logging
│   └── evaluation/   # Masked metrics, radial PSD, UQ calibration, LaTeX tables & figures
├── tests/            # Pytest physics, conservation, CFL & adjoint gradient suite
└── paper/            # LaTeX manuscript, auto-generated tables/ and figures/
```

---

## Setup & Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,logging]"
```

Pipeline commands (activated sequentially across [ROADMAP.md](ROADMAP.md)):

```bash
pytest tests/ -v                                                     # Phase 0: Physics verification
python -m src.data.generate_dataset --config configs/data_generation.yaml  # Phase 1: HDF5 splits
python -m src.training.trainer --config configs/pilot_l1_vs_l2.yaml  # Phase 2: L1 vs L2 pilot
python -m src.baselines.tikhonov --config configs/b1_tikhonov.yaml   # Phase 3: B1 baseline
python -m src.training.trainer --config configs/ours_piad.yaml       # Phase 3: Full training (B2/A1/OURS)
python -m src.evaluation.make_figures --output paper/figures/        # Phase 4: Paper tables & figures
```
