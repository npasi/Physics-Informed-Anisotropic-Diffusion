# Physics-Informed Anisotropic Diffusion Models: 2D Inverse Heat Conduction Problem

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*UC Berkeley — MECENG 249* · [Technical Blueprint](BLUEPRINT.md) · [Execution Roadmap](ROADMAP.md)  
**Progress:** Phases 0–1 verified (`17/17 pytest`, gates `G0.1`–`G1.4` passed) · **Next:** Phase 2 (`src/training/trainer.py`, `src/models/sampler.py`, L1 vs. L2 pilot)

---

## Abstract

Recovering an initial temperature distribution $T_0(x,y)$ from a diffused, noisy observation $T_t(x,y)$—the 2D Inverse Heat Conduction Problem (IHCP)—is severely ill-posed in anisotropic engineering components, where directional thermal conductivities smear spatial features along fiber axes while adiabatic boundaries and interior holes halt heat flow. Classical Tikhonov regularization trades sharp-feature recovery for noise amplification, whereas standard isotropic diffusion models ignore directional transport physics. This project aligns generative diffusion directly with the governing anisotropic heat transport PDE, pairing a conservative differentiable finite-volume solver with a physics-informed Conditional U-Net to achieve sharp reconstruction, calibrated uncertainty quantification, and zero-shot generalization to unseen 2D engineering cross-sections.

- **Shape–Material Decoupling:** Binary geometry mask $M \in \{0,1\}$ and conductivity tensor $\mathbf{K}_{\text{mat}}$ combine via $\mathbf{K}_{\text{eff}} = M \cdot \mathbf{K}_{\text{mat}}$ inside a conservative 9-point FVM solver with zero-flux boundaries.
- **Physics-Aligned Forward Process:** Forward corruption follows conservative fluctuating anisotropic transport rather than isotropic Gaussian noise.
- **Physics-Informed Reverse U-Net:** 5-channel Conditional U-Net trained with masked reconstruction + forward PDE residual loss (First-Law energy conservation kept unoptimized as a held-out audit) and stochastic reverse sampling for UQ.
- **Zero-Shot OOD Generalization:** Trained on simple primitives and straight/wavy layups; evaluated zero-shot on complex cross-sections (CFRP NACA airfoil, spur gear, multi-bolt flange, slotted brake rotor), curved/vortex fibers, and bi-material pockets.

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
pytest tests/ -v                                                                       # Phase 0-1: Physics, data & model tests
python -m src.data.generate_dataset --config configs/data_generation.yaml --device auto # Phase 1: Frozen HDF5 splits
python -m src.evaluation.verify_phase1_gates --data-dir data --device auto             # Phase 1: Gate check G1.1-G1.4
python -m src.training.trainer --config configs/pilot_l1_vs_l2.yaml                    # Phase 2: L1 vs L2 pilot
python -m src.baselines.tikhonov --config configs/b1_tikhonov.yaml                     # Phase 3: B1 baseline
python -m src.training.trainer --config configs/ours_piad.yaml                         # Phase 3: Full training (B2/A1/OURS)
python -m src.evaluation.make_figures --output paper/figures/                          # Phase 4: Paper tables & figures
```
