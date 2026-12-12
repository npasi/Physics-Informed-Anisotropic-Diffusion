# Physics-Informed Anisotropic Diffusion for the 2D Inverse Heat Conduction Problem

**Zero-Shot Generalization of Thermal Field Reconstruction to Unseen Fiber-Reinforced Geometries**  
Niccolò Pasi, Gregorio Ceria — *Bocconi University & University of California, Berkeley*

<p align="center">
  <img src="paper/figures/berkeley_seal.png" width="105" alt="University of California, Berkeley" />
</p>

> **Paper:** [**`main.pdf`**](paper/main.pdf) (10 pages, main text in 5 pages) · **LaTeX source:** [`paper/main.tex`](paper/main.tex)

<p align="center">
  <img src="paper/figures/paper_fig0_hero.png" width="95%" alt="Zero-shot thermal inversion on an unseen spur gear comparing Tikhonov (B0), isotropic DDPM (D0), and PIAD (D2)" />
  <br />
  <em>Zero-shot reconstruction of a sharp thermal crack on an unseen spur gear with radial fibers (r = 10.4:1, t = 0.012): Tikhonov (B0) and isotropic DDPM (D0) blur the defect, while PIAD (D2) recovers the crack geometry.</em>
</p>

---

## Overview

Recovering an initial 2D temperature field $T_0(x,y)$ from a later, noisy thermal observation $T_t(x,y)$ is severely ill-posed: forward conduction acts as an exponential low-pass filter, attenuating spatial Fourier modes as $\exp(-t\,\mathbf{k}^\top\mathbf{K}\mathbf{k})$ and erasing over 95% of high-frequency edge energy before observation. In fiber-reinforced composites, spatially varying conductivity tensors redirect heat along local fibers while halting flux at adiabatic walls and cavities, causing classical Tikhonov regularization to oversmooth sharp defects and standard isotropic diffusion models (DDPMs) to degrade out-of-distribution.

This repository accompanies our report [`paper/main.pdf`](paper/main.pdf), which introduces **Physics-Informed Anisotropic Diffusion (PIAD)**. PIAD pairs a conservative, zero-leakage 9-point finite-volume (FVM) solver with a fluctuating anisotropic heat SPDE, a differentiable PDE forward residual loss, and directional stochastic reverse sampling for uncertainty quantification. Trained solely on elementary single-material primitives with simple fibers and tested zero-shot on unseen, non-convex, perforated engineering geometries (up to 30:1 anisotropy), PIAD outperforms Tikhonov and parameter-matched isotropic DDPMs, converges roughly $6\times$ faster, and conserves total thermal energy within 1.27% without energy supervision.

---

## Repository Structure

```text
Physics-Informed-Anisotropic-Diffusion/
├── configs/                       # Experiment and dataset YAML configurations
├── paper/
│   ├── main.tex                   # LaTeX source of the report (NeurIPS 1-column, 5-page main body)
│   ├── main.pdf                   # Compiled report PDF
│   ├── references.bib             # BibTeX bibliography
│   ├── figures/                   # Vector PDFs (for LaTeX), README PNGs, and Berkeley seal
│   └── tables/                    # LaTeX benchmark and statistical test tables
├── src/
│   ├── physics/                   # 9-pt conservative FVM, fluctuating SPDE, materials, 2D geometries
│   ├── data/                      # Disjoint ID/OOD HDF5 dataset generator and PyTorch loader
│   ├── models/                    # 5-channel Conditional U-Net and reverse diffusion sampler
│   ├── baselines/                 # Matrix-free Tikhonov (B0) and isotropic DDPM (D0)
│   ├── training/                  # Unified trainer for anisotropic diffusion (D1) and PIAD (D2)
│   └── evaluation/                # Metrics, final evaluation, paired stats, and paper figure scripts
├── tests/                         # Unit and physics verification test suite
├── requirements.txt               # Python dependencies
└── pyproject.toml                 # Package and linter configuration
```

---

## Reproducing the Results

Install dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the physics and model verification suite:

```bash
pytest
```

Generate the disjoint ID/OOD HDF5 splits, train models, evaluate, and build figures from the repository root:

```bash
python3 -m src.data.generate_dataset --config configs/data_generation.yaml --out-dir data
python3 -m src.training.trainer --config configs/ours_piad.yaml --seed 101 --out outputs/d2/seed101
python3 -m src.evaluation.eval_final_test --model D2
python3 -m src.evaluation.make_paper5_figures --in-dir outputs/final_eval --out-dir paper/figures
```

Rebuild the report PDF (requires `pdflatex` and `bibtex`):

```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Zero-Shot OOD Reconstructions & Uncertainty (Figure 3)

Trained only on four simple primitives, PIAD transfers zero-shot to unseen non-convex, perforated cross-sections with curved fiber fields and bi-material pockets while producing localized uncertainty maps around diffused defects.

<p align="center">
  <img src="paper/figures/paper_fig2_ood_3shapes.png" width="92%" alt="Zero-shot OOD reconstructions and uncertainty maps across NACA airfoil, multi-bolt flange, and slotted brake rotor" />
</p>

---

## Key References

- J. V. Beck, B. Blackwell, and C. R. St. Clair, *Inverse Heat Conduction: Ill-Posed Problems*, Wiley-Interscience (1985).
- L. D. Landau and E. M. Lifshitz, *Fluid Mechanics (Course of Theoretical Physics, Vol. 6)*, Pergamon Press (1959).
- A. Donev, E. Vanden-Eijnden, A. Garcia, and J. Bell, *On the accuracy of finite-volume schemes for fluctuating hydrodynamics*, Commun. Appl. Math. Comput. Sci. **5**(2), 149–197 (2010).
- A. Bansal *et al.*, *Cold Diffusion: Inverting Arbitrary Image Transforms Without Noise*, NeurIPS (2023).
- J.-H. Bastek, W. Sun, and D. M. Kochmann, *Physics-Informed Diffusion Models*, ICLR (2025).
