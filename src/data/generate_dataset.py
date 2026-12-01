"""Deterministic HDF5 dataset generator for ID and Compositional Zero-Shot OOD splits.

Generates frozen HDF5 files under the output directory (default: data/):
  - train.h5        (12,000 ID triplets: mask, K_eff, T0; Variant B applied online during training)
  - val.h5          (1,000 ID samples with frozen Variant B observations T_t and horizon t)
  - test_id.h5      (1,000 ID samples with frozen stratified-horizon Variant B observations)
  - test_ood.h5     (800 OOD samples: 200 per engineering shape, unseen fibers & bi-material)
  - test_ood_128.h5 (optional 200 OOD samples at 128x128)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.physics.geometries import (
    OOD_GEOMETRIES,
    SHARP_SOURCE_TYPES,
    TRAIN_GEOMETRIES,
    generate_geometry_mask,
    generate_initial_temperature,
)
from src.physics.materials import (
    OOD_FIBER_TOPOLOGIES,
    TRAIN_FIBER_TOPOLOGIES,
    TRAIN_MATERIALS,
    generate_conductivity_field,
)
from src.physics.stochastic_spde import forward_variant_b_spde, make_quadratic_time_schedule


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sample_eval_horizons(
    n_samples: int,
    eval_horizons: list[float],
    t_max: float,
    macro_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stratify evaluation horizons: 75% anchor times + 25% macro schedule in [0.001, t_max]."""
    horizons = np.empty(n_samples, dtype=np.float32)
    n_anchors = len(eval_horizons)
    n_per_anchor = int(0.75 * n_samples) // max(1, n_anchors)
    cursor = 0
    for h_val in eval_horizons:
        end = min(n_samples, cursor + n_per_anchor)
        horizons[cursor:end] = float(h_val)
        cursor = end
    if cursor < n_samples:
        sched = make_quadratic_time_schedule(t_max=t_max, macro_steps=macro_steps).numpy()
        valid_sched = sched[sched >= 0.001]
        horizons[cursor:] = rng.choice(valid_sched, size=n_samples - cursor).astype(np.float32)
    rng.shuffle(horizons)
    return horizons


def _generate_split_arrays(
    split_name: str,
    n_samples: int,
    resolution: int,
    is_ood: bool,
    freeze_observations: bool,
    cfg: dict,
    seed: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Generate all tensors and metadata arrays for a single dataset split."""
    rng = np.random.default_rng(seed)

    geometries = list(OOD_GEOMETRIES if is_ood else TRAIN_GEOMETRIES)
    topologies = list(OOD_FIBER_TOPOLOGIES if is_ood else TRAIN_FIBER_TOPOLOGIES)
    materials = list(TRAIN_MATERIALS)

    masks = np.empty((n_samples, resolution, resolution), dtype=np.float32)
    k_xx = np.empty((n_samples, resolution, resolution), dtype=np.float32)
    k_xy = np.empty((n_samples, resolution, resolution), dtype=np.float32)
    k_yy = np.empty((n_samples, resolution, resolution), dtype=np.float32)
    T0 = np.empty((n_samples, resolution, resolution), dtype=np.float32)
    pocket_masks = np.empty((n_samples, resolution, resolution), dtype=np.float32)

    geom_names: list[str] = []
    mat_names: list[str] = []
    topo_names: list[str] = []
    source_cats: list[str] = []
    source_labels: list[str] = []
    aniso_ratios = np.empty((n_samples,), dtype=np.float32)

    # Exact stratified ordering, then deterministic permutation
    geom_schedule = [geometries[i % len(geometries)] for i in range(n_samples)]
    src_schedule = ["smooth_gaussian" if i % 2 == 0 else "sharp_defect" for i in range(n_samples)]
    topo_schedule = [topologies[i % len(topologies)] for i in range(n_samples)]
    mat_schedule = [materials[i % len(materials)] for i in range(n_samples)]

    perm = rng.permutation(n_samples)
    for out_i, sched_i in enumerate(
        tqdm(perm, desc=f"Generating {split_name} ({resolution}x{resolution})", leave=False)
    ):
        g_name = geom_schedule[sched_i]
        t_name = topo_schedule[sched_i]
        m_name = mat_schedule[sched_i]
        s_cat = src_schedule[sched_i]

        if t_name == "bimaterial_pocket":
            m_name = str(rng.choice(["carbon_fiber_cfrp", "aluminum_copper"]))

        mask_np = generate_geometry_mask(g_name, resolution=resolution, rng=rng)
        cond = generate_conductivity_field(
            mask_np, m_name, t_name, rng=rng, dtype=torch.float32
        )
        sharp_sub = (
            SHARP_SOURCE_TYPES[int(sched_i // 2) % len(SHARP_SOURCE_TYPES)]
            if s_cat == "sharp_defect"
            else None
        )
        t0_t, s_label = generate_initial_temperature(
            mask_np, s_cat, rng=rng, sharp_subtype=sharp_sub, dtype=torch.float32
        )

        masks[out_i] = mask_np
        k_xx[out_i] = cond["k_xx"][0].numpy()
        k_xy[out_i] = cond["k_xy"][0].numpy()
        k_yy[out_i] = cond["k_yy"][0].numpy()
        pocket_masks[out_i] = cond["pocket_mask"][0].numpy()
        T0[out_i] = t0_t[0].numpy()

        geom_names.append(g_name)
        mat_names.append(m_name)
        topo_names.append(t_name)
        source_cats.append(s_cat)
        source_labels.append(s_label)
        aniso_ratios[out_i] = float(cond["anisotropy_ratio"])

    data: dict[str, np.ndarray] = {
        "mask": masks,
        "k_xx": k_xx,
        "k_xy": k_xy,
        "k_yy": k_yy,
        "T0": T0,
        "pocket_mask": pocket_masks,
        "anisotropy_ratio": aniso_ratios,
        "geometry": np.asarray(geom_names, dtype="S32"),
        "material": np.asarray(mat_names, dtype="S32"),
        "topology": np.asarray(topo_names, dtype="S32"),
        "source_category": np.asarray(source_cats, dtype="S24"),
        "source_label": np.asarray(source_labels, dtype="S24"),
    }

    if freeze_observations:
        phys = cfg["physics"]
        t_max = float(phys["t_max"])
        sigma = float(phys["variant_b_sigma"])
        readout_sigma = float(phys["readout_noise_sigma"])
        cfl = float(phys["cfl_safety_factor"])
        eval_horizons = [float(x) for x in cfg["eval_horizons"]]

        t_arr = _sample_eval_horizons(
            n_samples,
            eval_horizons,
            t_max=t_max,
            macro_steps=int(phys.get("macro_steps", 40)),
            rng=rng,
        )
        T_t = np.empty_like(T0)

        # Group by unique horizon t for fast batched forward SPDE simulation
        unique_ts = np.unique(t_arr)
        torch_gen = torch.Generator(device=device).manual_seed(seed + 1000)

        # Anchor horizons have large batches; continuous horizons are batched by rounding
        # or processed per-sample/group cleanly
        for t_val in tqdm(unique_ts, desc=f"Simulating Variant B ({split_name})", leave=False):
            idxs = np.where(t_arr == t_val)[0]
            for start in range(0, len(idxs), batch_size):
                sl = idxs[start : start + batch_size]
                t0_b = torch.from_numpy(T0[sl]).unsqueeze(1).to(device)
                kxx_b = torch.from_numpy(k_xx[sl]).unsqueeze(1).to(device)
                kxy_b = torch.from_numpy(k_xy[sl]).unsqueeze(1).to(device)
                kyy_b = torch.from_numpy(k_yy[sl]).unsqueeze(1).to(device)
                m_b = torch.from_numpy(masks[sl]).unsqueeze(1).to(device)

                tt_b, _, _ = forward_variant_b_spde(
                    t0_b,
                    kxx_b,
                    kxy_b,
                    kyy_b,
                    m_b,
                    t=float(t_val),
                    sigma=sigma,
                    readout_sigma=readout_sigma,
                    cfl_safety=cfl,
                    generator=torch_gen,
                )
                T_t[sl] = tt_b.squeeze(1).cpu().numpy()

        data["T_t"] = T_t
        data["t"] = t_arr

    return data


def _write_h5(path: Path, arrays: dict[str, np.ndarray], attrs: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        for name, arr in arrays.items():
            compression = "gzip" if arr.ndim >= 2 else None
            compression_opts = 2 if compression else None
            f.create_dataset(
                name,
                data=arr,
                compression=compression,
                compression_opts=compression_opts,
            )


def generate_all_splits(
    config_path: str | Path,
    output_dir: str | Path = "data",
    device_str: str = "auto",
    include_highres: bool = False,
    split_overrides: dict[str, int] | None = None,
) -> dict[str, Path]:
    """Generate and persist all dataset splits according to YAML config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    res = int(cfg["domain"]["resolution"])
    res_hi = int(cfg["domain"]["high_res_ood_resolution"])
    splits_cfg = dict(cfg["splits"])
    if split_overrides:
        splits_cfg.update(split_overrides)

    out_root = Path(output_dir)
    device = _select_device(device_str)
    written: dict[str, Path] = {}

    split_specs = [
        ("train", int(splits_cfg["train"]), res, False, False, seed),
        ("val", int(splits_cfg["val"]), res, False, True, seed + 100),
        ("test_id", int(splits_cfg["test_id"]), res, False, True, seed + 200),
        ("test_ood", int(splits_cfg["test_ood"]), res, True, True, seed + 300),
    ]
    if include_highres and int(splits_cfg.get("test_ood_128", 0)) > 0:
        split_specs.append(
            ("test_ood_128", int(splits_cfg["test_ood_128"]), res_hi, True, True, seed + 400)
        )

    for name, count, r_dim, is_ood, freeze_obs, s_seed in split_specs:
        if count <= 0:
            continue
        arrays = _generate_split_arrays(
            split_name=name,
            n_samples=count,
            resolution=r_dim,
            is_ood=is_ood,
            freeze_observations=freeze_obs,
            cfg=cfg,
            seed=s_seed,
            device=device,
        )
        out_path = out_root / f"{name}.h5"
        _write_h5(
            out_path,
            arrays,
            attrs={
                "split": name,
                "is_ood": is_ood,
                "resolution": r_dim,
                "seed": s_seed,
                "t_max": float(cfg["physics"]["t_max"]),
                "variant_b_sigma": float(cfg["physics"]["variant_b_sigma"]),
                "readout_noise_sigma": float(cfg["physics"]["readout_noise_sigma"]),
            },
        )
        written[name] = out_path
        print(f"Saved {name}: {count} samples -> {out_path}")

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen HDF5 ID/OOD datasets.")
    parser.add_argument("--config", type=str, default="configs/data_generation.yaml")
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--include-highres", action="store_true")
    args = parser.parse_args()
    generate_all_splits(
        config_path=args.config,
        output_dir=args.output_dir,
        device_str=args.device,
        include_highres=args.include_highres,
    )


if __name__ == "__main__":
    main()
