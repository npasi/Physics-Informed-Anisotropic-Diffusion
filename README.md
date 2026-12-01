# Physics-Informed Anisotropic Diffusion Models: 2D Inverse Heat Conduction Problem

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.2+"/>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"/>
  <img src="https://img.shields.io/badge/UC%20Berkeley-MECENG%20249-003262?logo=berkeley&logoColor=FDB515" alt="UC Berkeley MECENG 249"/>
  <img src="https://img.shields.io/badge/Status-Active%20Research%20(Blueprint%20Ready)-blue" alt="Status: Active Research"/>
</p>

> **Living Research Repository** — Read the complete mathematical & software specification in [**`BLUEPRINT.md`**](./BLUEPRINT.md) and the phased Go/No-Go execution plan in [**`ROADMAP.md`**](./ROADMAP.md).

---

## Executive Abstract

Recovering an unknown initial thermal state $T_0(x,y)$ from a diffused, noisy thermal snapshot $T_t(x,y)$—the **2D Inverse Heat Conduction Problem (IHCP)**—is exponentially ill-posed, especially in modern **anisotropic composite engineering structures** (e.g., unidirectional carbon fiber laminates, pyrolytic graphite spreaders, and bi-material insulated assemblies) where heat smears preferentially along curved fiber axes and halts across adiabatic holes and cutouts. Classical variational inversion (Tikhonov regularization) suffers from severe oversmoothing of sharp thermal defects versus noise amplification, while standard isotropic diffusion generative models (DDPM) ignore directional thermal transport physics.

We introduce a **Physics-Informed Anisotropic Diffusion** framework that aligns generative diffusion directly with the governing continuum transport SPDE:
1. **Shape–Material Decoupling & Conservative 9-Point FVM:** Decouples arbitrary 2D component geometry $M(x,y) \in \{0,1\}$ from the symmetric positive-definite conductivity tensor $\mathbf{K}_{\text{mat}}(x,y)$ via a self-adjoint, zero-leakage symmetric quadrant 9-point finite-volume engine with harmonic-mean adiabatic boundaries and $O(1)$-memory exact-adjoint differentiation.
2. **Fluctuating Anisotropic Forward Process (Variant B):** Replaces isotropic Gaussian corruption with conservative, fluctuation-dissipation-consistent anisotropic stochastic fluxes $dT = \nabla\cdot(\mathbf{K}_{\text{eff}}\nabla T)\,dt + \sigma\nabla\cdot(M\mathbf{K}_{\text{eff}}^{1/2}\,d\mathbf{W}_t)$.
3. **Physics-Informed Conditional U-Net & Calibrated UQ:** Trains a 5-channel Conditional U-Net on a strictly 2-term masked objective ($\mathcal{L}_{\text{rec}} + \lambda_{\text{pde}}\mathcal{L}_{\text{pde}}$—reserving First-Law thermal energy conservation as an unoptimized physical audit metric) and performs iterative anisotropic reverse sampling for calibrated pixel-wise Uncertainty Quantification (UQ).
4. **Compositional Zero-Shot OOD Generalization:** Trained strictly on simple primitives and straight/wavy single-material layups, then evaluated zero-shot on complex 2D engineering cross-sections (**CFRP NACA Airfoil**, **Spur Gear**, **Multi-Bolt Flange**, **Slotted Brake Rotor**), unseen curved/radial/vortex fiber topologies, and unseen bi-material insulating pockets.

---

## Method Overview

```mermaid
flowchart LR
    subgraph Input["1. Shape–Material Decoupling"]
        M["Binary Mask M(x,y)\n(Arbitrary 2D Geometry & Holes)"]
        K["SPD Tensor K_mat(x,y)\n(k_parallel, k_perp, theta)"]
        Keff["K_eff = M * K_mat\n(Adiabatic Harmonic Faces)"]
        M --> Keff
        K --> Keff
    end

    subgraph Forward["2. Variant B Anisotropic Forward SPDE"]
        T0["Initial Field T_0\n(Hot-Spots & Sharp Defects)"]
        SPDE["Conservative 9-pt FVM\ndT = div(K_eff grad T)dt\n+ sigma div(M K_eff^1/2 dW_t)"]
        Tt["Noisy Observation T_t\n(Diffused + Readout Noise)"]
        T0 --> SPDE
        Keff --> SPDE
        SPDE --> Tt
    end

    subgraph Reverse["3. Conditional U-Net & Reverse UQ Sampling"]
        UNet["5-Ch Conditional U-Net\nInput: [T_t, k_xx, k_xy, k_yy, M] + t\n(Residual T_0 Prediction)"]
        T0hat["Predicted T_0_hat\n(K=32 Reverse UQ Samples)"]
        Tt --> UNet
        Keff --> UNet
        M --> UNet
        UNet --> T0hat
    end

    subgraph Loss["4. Strictly 2-Term Masked Loss"]
        Lrec["L_rec(M * T_0_hat, M * T_0)\n(L1 vs. L2 Pilot Winner)"]
        FVM["Exact-Adjoint FVM F^t\n(O(1) VRAM, Self-Adjoint)"]
        Lpde["lambda_pde ||M*(F^t(T_0_hat) - T_t)||_2^2\n(Forward Physics Residual)"]
        T0hat --> Lrec
        T0 --> Lrec
        T0hat --> FVM
        Keff --> FVM
        FVM --> Lpde
        Tt --> Lpde
    end

    Audit["Held-Out Physical Audit\n(Unoptimized First-Law Energy Drift,\nRadial Fourier PSD, UQ ECE)"]
    T0hat -.-> Audit
```

---

## Planned Ablation Study & Results Summary

All configurations are evaluated on identical **In-Distribution (ID)** and **Compositional Zero-Shot Out-of-Distribution (OOD)** test splits across **5 random seeds** (mean $\pm$ std, masked strictly to $M = 1$). *Entries below are placeholders to be populated upon completion of Phases 3–4.*

| ID | Method | Conditioning | Forward Process | $\lambda_{\text{pde}}$ | ID RMSE $\downarrow$ | ID Sharp SSIM $\uparrow$ | OOD RMSE $\downarrow$ | OOD Sharp SSIM $\uparrow$ | OOD $\mathcal{E}_{\text{pde}}$ $\downarrow$ | Unopt. Energy Drift $\Delta E_{\text{rel}}$ $\downarrow$ | UQ Error–Std $r$ $\uparrow$ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1** | Classical Tikhonov (Tuned CG/L-BFGS) | $\mathbf{K}_{\text{eff}}, M$ | Deterministic FVM | N/A | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | — |
| **B2** | Conditional Isotropic Diffusion (DDPM) | $T_t, M, t$ *(no $\mathbf{K}$)* | Isotropic Gaussian | $0$ | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **A1** | Anisotropic Diffusion (No Physics Loss) | $T_t, \mathbf{K}_{\text{eff}}, M, t$ | Variant B SPDE | $0$ | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **OURS** | **Physics-Informed Anisotropic Diffusion** | $T_t, \mathbf{K}_{\text{eff}}, M, t$ | Variant B SPDE | $> 0$ | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

---

## Repository Structure

```text
.
├── BLUEPRINT.md              # Full mathematical derivations, architecture & audit record
├── ROADMAP.md                # Phased execution milestones & Go/No-Go quantitative gates
├── README.md                 # Living project overview & quickstart
├── pyproject.toml            # Packaging metadata, pytest & ruff configuration
├── requirements.txt          # Reproducible dependency specification
├── CITATION.cff              # Machine-readable academic citation metadata
├── LICENSE                   # MIT License
├── configs/                  # YAML experiment configs (data, pilot, B1, B2, A1, OURS)
├── src/
│   ├── physics/              # 9-pt FVM solver, Variant B SPDE, materials & 2D CAD shapes
│   ├── data/                 # Seeded HDF5 dataset generation & PyTorch DataLoaders
│   ├── models/               # Conditional 5-ch U-Net, sinusoidal FiLM & UQ sampler
│   ├── baselines/            # Tuned Tikhonov (B1) & Conditional Isotropic DDPM (B2)
│   ├── training/             # Unified bf16/fp32 trainer, EMA, checkpointing & logging
│   └── evaluation/           # Metrics, 5-seed stats, LaTeX tables & make_figures.py
├── tests/                    # Automated pytest verification (conservation, CFL, adjoint)
└── paper/                    # LaTeX manuscript mapped 1-to-1 to generated tables/figures
```

---

## Installation & Environment Setup

```bash
# 1. Create and activate an isolated Python 3.10+ environment
python -m venv .venv
source .venv/bin/activate

# 2. Install package in editable mode with dev & logging extras
pip install --upgrade pip
pip install -e ".[dev,logging]"
```

---

## Planned Reproducibility Pipeline

*(Commands become active sequentially as Phases 0–4 of [ROADMAP.md](./ROADMAP.md) are implemented.)*

```bash
# Phase 0: Verify FVM conservation (<1e-6), zero corner leaks, CFL & exact-adjoint gradients
pytest tests/ -v

# Phase 1: Generate seeded ID & Compositional OOD HDF5 datasets
python -m src.data.generate_dataset --config configs/data_generation.yaml

# Phase 2: Run controlled L1 vs. L2 reconstruction loss pilot (3 seeds)
python -m src.training.trainer --config configs/pilot_l1_vs_l2.yaml

# Phase 3: Run 4-configuration ablation suite across 5 seeds (B1, B2, A1, OURS)
python -m src.baselines.tikhonov --config configs/b1_tikhonov.yaml
python -m src.training.trainer --config configs/b2_isotropic_ddpm.yaml
python -m src.training.trainer --config configs/a1_aniso_no_pde.yaml
python -m src.training.trainer --config configs/ours_piad.yaml

# Phase 4: Compute multi-seed metrics, LaTeX tables & 300 DPI vector paper figures
python -m src.evaluation.export_tables --output paper/tables/
python -m src.evaluation.make_figures --output paper/figures/ --dpi 300
```

---

## Documentation & Governance

- [**`BLUEPRINT.md`**](./BLUEPRINT.md): Exact conservative 9-point symmetric FVM equations, Variant B discrete FDT derivation, U-Net tensor interfaces, material & geometry taxonomy, self-audit checklist, and paper-to-code traceability matrix.
- [**`ROADMAP.md`**](./ROADMAP.md): Phase 0 through Phase 4 deliverables and explicit quantitative Go/No-Go gates.
- [**`LICENSE`**](./LICENSE): Released under the MIT License.
- [**`CITATION.cff`**](./CITATION.cff): BibTeX / CFF metadata for academic citation.
