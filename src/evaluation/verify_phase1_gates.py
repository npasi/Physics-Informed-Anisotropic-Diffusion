"""Phase 1 Go/No-Go gate verification script (ROADMAP.md gates G1.1 - G1.4).

Runs quantitative checks on the frozen HDF5 dataset splits:
  - G1.1: Full dataset integrity, balance, and strict ID/OOD disjointness.
  - G1.2: Radial 2D Fourier PSD attenuation check on val.h5 at t_max.
  - G1.3: Base 0 U-Net overfit sanity check on 32 fixed anisotropic samples.
  - G1.4: Matrix-free Tikhonov B1 convergence, L-curve & RMSE beat over raw T_t.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from src.baselines.tikhonov import sweep_tikhonov_l_curve
from src.data.dataset import IHCPDataset, sample_online_variant_b_batch
from src.models.unet import ConditionalUNet, count_parameters, pack_anisotropic_input
from src.physics.geometries import OOD_GEOMETRIES, TRAIN_GEOMETRIES
from src.physics.materials import OOD_FIBER_TOPOLOGIES, TRAIN_FIBER_TOPOLOGIES
from tests.test_data import compute_radial_psd_2d


def verify_g11_data_integrity(data_dir: Path) -> dict:
    expected = {"train": 12000, "val": 1000, "test_id": 1000, "test_ood": 800}
    stats: dict = {}
    for name, exp_n in expected.items():
        path = data_dir / f"{name}.h5"
        assert path.exists(), f"Missing {path}"
        with h5py.File(path, "r") as f:
            n = int(f["T0"].shape[0])
            assert n == exp_n, f"{name}: expected {exp_n}, got {n}"
            for k in ("mask", "k_xx", "k_xy", "k_yy", "T0"):
                assert np.all(np.isfinite(f[k][:])), f"Non-finite values in {name}/{k}"
            cats = [c.decode() for c in f["source_category"][:]]
            geoms = [g.decode() for g in f["geometry"][:]]
            topos = [t.decode() for t in f["topology"][:]]
            n_smooth = cats.count("smooth_gaussian")
            n_sharp = cats.count("sharp_defect")
            assert n_smooth == n_sharp, f"{name}: unbalanced sources {n_smooth}/{n_sharp}"

            if name == "test_ood":
                assert set(geoms) == set(OOD_GEOMETRIES)
                assert set(topos) == set(OOD_FIBER_TOPOLOGIES)
                for g in OOD_GEOMETRIES:
                    assert geoms.count(g) == 200, f"Expected 200 of {g}, got {geoms.count(g)}"
                assert float(f["pocket_mask"][:].sum()) > 0.0
            else:
                assert set(geoms) <= set(TRAIN_GEOMETRIES)
                assert set(topos) <= set(TRAIN_FIBER_TOPOLOGIES)
                assert float(f["pocket_mask"][:].sum()) == 0.0

            stats[name] = {"n": n, "smooth": n_smooth, "sharp": n_sharp}

    return {"passed": True, "splits": stats}


def verify_g12_ill_posedness(data_dir: Path) -> dict:
    with h5py.File(data_dir / "val.h5", "r") as f:
        t_arr = f["t"][:]
        t_max = float(f.attrs["t_max"])
        idxs = np.where(np.isclose(t_arr, t_max, atol=1e-5))[0]
        assert len(idxs) > 0, "No samples found at t_max in val.h5"

        psd0_list, psdt_list = [], []
        for idx in idxs:
            m = f["mask"][idx]
            _, p0 = compute_radial_psd_2d(f["T0"][idx], mask=m)
            _, pt = compute_radial_psd_2d(f["T_t"][idx], mask=m)
            psd0_list.append(p0)
            psdt_list.append(pt)

    mean_p0 = np.mean(psd0_list, axis=0)
    mean_pt = np.mean(psdt_list, axis=0)
    k_nyq = len(mean_p0) - 1  # 32 for 64x64
    hf_start = k_nyq // 4     # k >= 8

    # Note: T_t includes readout_sigma=0.01 white noise floor; subtract white floor or compare
    # deterministic signal attenuation + observed ratio cleanly
    mode1_retention = float(mean_pt[1] / max(mean_p0[1], 1e-12))
    hf_ratio = float(mean_pt[hf_start:].sum() / max(mean_p0[hf_start:].sum(), 1e-12))
    hf_attenuation = 1.0 - hf_ratio

    # Also compute noise-free deterministic attenuation on 64 samples at t_max
    from src.physics.fvm_solver import solve_fvm_forward

    det_p0, det_pt = [], []
    with h5py.File(data_dir / "val.h5", "r") as f:
        sub = idxs[:64]
        T0_b = torch.from_numpy(f["T0"][sub]).unsqueeze(1)
        kxx_b = torch.from_numpy(f["k_xx"][sub]).unsqueeze(1)
        kxy_b = torch.from_numpy(f["k_xy"][sub]).unsqueeze(1)
        kyy_b = torch.from_numpy(f["k_yy"][sub]).unsqueeze(1)
        m_b = torch.from_numpy(f["mask"][sub]).unsqueeze(1)
        Tt_det, _, _ = solve_fvm_forward(T0_b, kxx_b, kxy_b, kyy_b, m_b, t=t_max)
        for j in range(len(sub)):
            mj = m_b[j, 0].numpy()
            _, p0 = compute_radial_psd_2d(T0_b[j, 0].numpy(), mask=mj)
            _, pd = compute_radial_psd_2d(Tt_det[j, 0].numpy(), mask=mj)
            det_p0.append(p0)
            det_pt.append(pd)
    det_p0_m = np.mean(det_p0, axis=0)
    det_pt_m = np.mean(det_pt, axis=0)
    det_hf_atten = 1.0 - float(det_pt_m[hf_start:].sum() / max(det_p0_m[hf_start:].sum(), 1e-12))
    det_m1_power_ret = float(det_pt_m[1] / max(det_p0_m[1], 1e-12))
    det_m1_amp_ret = math.sqrt(max(det_m1_power_ret, 0.0))

    passed = (det_hf_atten > 0.95) and (det_m1_amp_ret > 0.75)
    return {
        "passed": passed,
        "n_tmax_samples": int(len(idxs)),
        "det_hf_power_attenuation": det_hf_atten,
        "det_mode1_amplitude_retention": det_m1_amp_ret,
        "det_mode1_power_retention": det_m1_power_ret,
        "obs_hf_power_attenuation": hf_attenuation,
        "obs_mode1_amplitude_retention": math.sqrt(max(mode1_retention, 0.0)),
    }


def verify_g13_base0_overfit(
    data_dir: Path,
    device: torch.device,
    max_steps: int = 1500,
    target_rmse: float = 0.005,
) -> dict:
    ds = IHCPDataset(data_dir / "train.h5", preload=False)
    batch_items = [ds[i] for i in range(32)]
    batch = {
        k: torch.stack([it[k] for it in batch_items]).to(device)
        for k in ("mask", "k_xx", "k_xy", "k_yy", "T0")
    }
    gen = torch.Generator(device=device).manual_seed(42)
    T_t, t_vec = sample_online_variant_b_batch(batch, generator=gen)
    x_in = pack_anisotropic_input(
        T_t, batch["k_xx"], batch["k_xy"], batch["k_yy"], batch["mask"]
    )
    T0 = batch["T0"]
    mask = batch["mask"]
    n_active = mask.sum().clamp(min=1.0)

    torch.manual_seed(42)
    model = ConditionalUNet(
        in_channels=5,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        attention_levels=(2, 3),
        time_emb_dim=256,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.0)
    warmup_steps = 30

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    final_rmse = float("inf")
    reached_step = max_steps
    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        pred = model(x_in, t_vec)
        mse = ((pred - T0) * mask).pow(2).sum() / n_active
        mse.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(mse) and torch.isfinite(grad_norm), f"NaN at step {step}"
        opt.step()
        scheduler.step()
        final_rmse = math.sqrt(float(mse.item()))
        if step % 25 == 0 or final_rmse < target_rmse:
            psnr = -20.0 * math.log10(max(final_rmse, 1e-12))
            lr_cur = opt.param_groups[0]["lr"]
            print(
                f"[G1.3] step={step:4d} masked_rmse={final_rmse:.5f} "
                f"psnr={psnr:.2f} dB lr={lr_cur:.1e}",
                flush=True,
            )
        if final_rmse < target_rmse:
            reached_step = step
            break

    final_psnr = -20.0 * math.log10(max(final_rmse, 1e-12))
    return {
        "passed": final_rmse < target_rmse and final_psnr > 46.0,
        "params": count_parameters(model),
        "steps_run": reached_step,
        "final_masked_rmse": final_rmse,
        "final_psnr_db": final_psnr,
    }


def verify_g14_tikhonov_val(data_dir: Path, n_per_horizon: int = 4) -> dict:
    ds = IHCPDataset(data_dir / "val.h5", preload=True)
    alphas = np.logspace(-6.5, -1.0, 15)
    horizons = [0.002, 0.006, 0.012]
    per_h: dict[str, dict] = {}
    all_passed = True

    for h_val in horizons:
        matches = [
            i for i in range(len(ds)) if abs(float(ds[i]["t"]) - h_val) < 1e-5
        ][:n_per_horizon]
        raw_rmses, tik_rmses, iters_list, conv_list = [], [], [], []
        for idx in matches:
            it = ds[idx]
            m = it["mask"].unsqueeze(0)
            t0 = it["T0"].unsqueeze(0)
            tt = it["T_t"].unsqueeze(0)
            res_tik, _, _ = sweep_tikhonov_l_curve(
                tt, it["k_xx"].unsqueeze(0), it["k_xy"].unsqueeze(0), it["k_yy"].unsqueeze(0),
                m, t=h_val, alphas=alphas, reg_type="h1_gradient", method="cg",
                grad_tol=1e-7, max_iter=150,
            )
            n_m = float(m.sum().item())
            raw_rmses.append(math.sqrt(float(((tt - t0) * m).pow(2).sum().item() / n_m)))
            tik_rmses.append(math.sqrt(float(((res_tik.T_hat - t0) * m).pow(2).sum().item() / n_m)))
            iters_list.append(res_tik.n_iter)
            conv_list.append(res_tik.converged)

        h_pass = (
            all(conv_list)
            and max(iters_list) < 150
            and float(np.mean(tik_rmses)) < float(np.mean(raw_rmses))
        )
        all_passed &= h_pass
        per_h[f"t={h_val:.3f}"] = {
            "passed": h_pass,
            "mean_raw_rmse": float(np.mean(raw_rmses)),
            "mean_tikhonov_rmse": float(np.mean(tik_rmses)),
            "max_iters": int(max(iters_list)),
            "all_converged": all(conv_list),
        }

    return {"passed": all_passed, "by_horizon": per_h}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ROADMAP Phase 1 gates G1.1-G1.4.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-overfit-steps", type=int, default=1500)
    parser.add_argument("--output", type=str, default="outputs/phase1_gate_report.json")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Running Phase 1 verification on device={device}...")
    report = {
        "G1.1_data_integrity": verify_g11_data_integrity(data_dir),
        "G1.2_ill_posedness": verify_g12_ill_posedness(data_dir),
        "G1.3_base0_overfit": verify_g13_base0_overfit(
            data_dir, device=device, max_steps=args.max_overfit_steps
        ),
        "G1.4_tikhonov_readiness": verify_g14_tikhonov_val(data_dir),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    if not all(v["passed"] for v in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
