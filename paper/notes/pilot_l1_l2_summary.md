# Phase 2 Pilot — Masked L1 vs. L2 (auto-generated tables)

3 seeds (101, 202, 303) × 15k steps, λ_pde = 0, EMA weights, full `val.h5` (1000 samples).
Mean ± std across seeds of per-seed means.

### Mode `one_step`

| Loss | RMSE | RMSE smooth | RMSE sharp | SSIM | SSIM sharp | HF-LSD (dB) | E_pde | ΔE_rel |
|---|---|---|---|---|---|---|---|---|
| `masked_l1` | 0.0481 ± 0.0011 | 0.0221 ± 0.0005 | 0.0740 ± 0.0017 | 0.9615 ± 0.0015 | 0.9477 ± 0.0022 | 1.1634 ± 0.0661 | 0.0003 ± 0.0000 | 0.0218 ± 0.0021 |
| `masked_l2` | 0.0451 ± 0.0007 | 0.0242 ± 0.0006 | 0.0660 ± 0.0008 | 0.9505 ± 0.0023 | 0.9389 ± 0.0035 | 1.9559 ± 0.1275 | 0.0003 ± 0.0000 | 0.0136 ± 0.0007 |

### Mode `iter_det`

| Loss | RMSE | RMSE smooth | RMSE sharp | SSIM | SSIM sharp | HF-LSD (dB) | E_pde | ΔE_rel |
|---|---|---|---|---|---|---|---|---|
| `masked_l1` | 0.0456 ± 0.0003 | 0.0200 ± 0.0003 | 0.0713 ± 0.0003 | 0.9641 ± 0.0005 | 0.9510 ± 0.0005 | 0.9455 ± 0.0199 | 0.0003 ± 0.0000 | 0.0059 ± 0.0004 |
| `masked_l2` | 0.0472 ± 0.0003 | 0.0243 ± 0.0004 | 0.0700 ± 0.0004 | 0.9443 ± 0.0017 | 0.9324 ± 0.0021 | 1.1043 ± 0.0397 | 0.0003 ± 0.0000 | 0.0066 ± 0.0011 |

### Mode `iter_stoch_s0`

| Loss | RMSE | RMSE smooth | RMSE sharp | SSIM | SSIM sharp | HF-LSD (dB) | E_pde | ΔE_rel |
|---|---|---|---|---|---|---|---|---|
| `masked_l1` | 0.1086 ± 0.0059 | 0.0802 ± 0.0034 | 0.1370 ± 0.0089 | 0.5402 ± 0.0619 | 0.4539 ± 0.0974 | 5.7612 ± 0.5177 | 0.0003 ± 0.0000 | 0.0327 ± 0.0116 |
| `masked_l2` | 0.1270 ± 0.0159 | 0.1036 ± 0.0140 | 0.1505 ± 0.0182 | 0.4363 ± 0.0643 | 0.3733 ± 0.0669 | 7.1712 ± 0.8635 | 0.0003 ± 0.0000 | 0.0283 ± 0.0085 |

### Mode `iter_stoch_mean`

| Loss | RMSE | RMSE smooth | RMSE sharp | SSIM | SSIM sharp | HF-LSD (dB) | E_pde | ΔE_rel |
|---|---|---|---|---|---|---|---|---|
| `masked_l1` | 0.0585 ± 0.0015 | 0.0365 ± 0.0013 | 0.0806 ± 0.0021 | 0.6882 ± 0.0546 | 0.6127 ± 0.0843 | 2.9002 ± 0.0512 | 0.0003 ± 0.0000 | 0.0325 ± 0.0120 |
| `masked_l2` | 0.0649 ± 0.0049 | 0.0454 ± 0.0049 | 0.0843 ± 0.0050 | 0.6467 ± 0.0625 | 0.5742 ± 0.0775 | 3.4672 ± 0.3272 | 0.0003 ± 0.0000 | 0.0283 ± 0.0085 |

## Gates

```json
{
  "G2.1": {
    "primary_mode": "iter_det",
    "winner": "masked_l1",
    "sharp_ssim_and_lsd_agree": true,
    "smooth_rmse_penalty": -0.17931351485508495,
    "tie_breaker_needed": false,
    "passed": true
  },
  "G2.2": {
    "masked_l1": {
      "ssim_sharp_one_step": 0.9476788441340128,
      "ssim_sharp_iter": 0.9510158896446228,
      "hf_lsd_one_step": 1.1633936564127605,
      "hf_lsd_iter": 0.9454554120699564,
      "rmse_one_step": 0.048052200426658,
      "rmse_iter": 0.04562867929538091,
      "n_nonfinite": 0,
      "passed": true
    },
    "masked_l2": {
      "ssim_sharp_one_step": 0.9389481743176779,
      "ssim_sharp_iter": 0.9323705434799194,
      "hf_lsd_one_step": 1.9559285243352253,
      "hf_lsd_iter": 1.104259729385376,
      "rmse_one_step": 0.045095037668943405,
      "rmse_iter": 0.047173084070285164,
      "n_nonfinite": 0,
      "passed": false
    },
    "passed": true
  },
  "G2.3": {
    "available": true,
    "n_samples": 200,
    "model": {
      "rmse": [
        0.04710374027490616,
        0.04776937887072563,
        0.04833073541522026
      ],
      "ssim_sharp": [
        0.9487431049346924,
        0.9470647573471069,
        0.9459217190742493
      ]
    },
    "b1": {
      "lcurve": {
        "choice": "h1_gradient/clip",
        "rmse": 0.09288862347602844,
        "ssim_sharp": 0.6252812147140503,
        "hf_lsd": 8.117687225341797
      },
      "oracle_t": {
        "choice": "h1_gradient/clip",
        "rmse": 0.086654432117939,
        "ssim_sharp": 0.493596613407135,
        "hf_lsd": 7.452664375305176
      },
      "oracle_sample": {
        "choice": "h1_gradient/clip",
        "rmse": 0.08420392870903015,
        "ssim_sharp": 0.4272633492946625,
        "hf_lsd": 6.906487464904785
      }
    },
    "passed": true,
    "passed_vs_per_sample_oracle": true,
    "passed_strict_best_protocol_per_metric": true,
    "b1_cg_converged_frac": {
      "h1_gradient": 0.548,
      "l2_zeroth": 0.5968
    }
  }
}
```
