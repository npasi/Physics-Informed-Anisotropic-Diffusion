"""Masked evaluation metrics for 2D IHCP reconstructions (all strictly inside M = 1).

Every function takes tensors of shape (B, 1, H, W) and returns per-sample values (B,),
so callers can aggregate globally or by stratum (smooth vs. sharp, geometry, horizon).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _n_active(mask: Tensor) -> Tensor:
    return mask.sum(dim=(1, 2, 3)).clamp(min=1.0)


def masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return ((pred - target) * mask).pow(2).sum(dim=(1, 2, 3)) / _n_active(mask)


def masked_rmse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return masked_mse(pred, target, mask).sqrt()


def masked_psnr(pred: Tensor, target: Tensor, mask: Tensor, data_range: float = 1.0) -> Tensor:
    return 20.0 * torch.log10(data_range / masked_rmse(pred, target, mask).clamp(min=1e-12))


def _gaussian_window(size: int, sigma: float, device, dtype) -> Tensor:
    ax = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(ax**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def masked_ssim(
    pred: Tensor, target: Tensor, mask: Tensor, data_range: float = 1.0,
    win_size: int = 11, win_sigma: float = 1.5,
) -> Tensor:
    """Gaussian-window SSIM (Wang et al., 2004) on M-masked fields, averaged over M = 1."""
    x = (pred * mask).float()
    y = (target * mask).float()
    w = _gaussian_window(win_size, win_sigma, x.device, x.dtype)
    pad = win_size // 2
    conv = lambda z: F.conv2d(F.pad(z, (pad,) * 4, mode="reflect"), w)  # noqa: E731
    mu_x, mu_y = conv(x), conv(y)
    sxx = conv(x * x) - mu_x**2
    syy = conv(y * y) - mu_y**2
    sxy = conv(x * y) - mu_x * mu_y
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2)
    )
    return (ssim_map * mask).sum(dim=(1, 2, 3)) / _n_active(mask)


def radial_psd(x: Tensor, mask: Tensor) -> Tensor:
    """Azimuthally averaged 2D Fourier PSD of solid-mean-centered (x - mean_M(x)) * M.

    Returns (B, N//2 + 1) over integer radial wavenumbers k = 0..N/2.
    """
    xf = x.float()
    mean = (xf * mask).sum(dim=(1, 2, 3), keepdim=True) / _n_active(mask).view(-1, 1, 1, 1)
    z = ((xf - mean) * mask)[:, 0]
    N = z.shape[-1]
    P = torch.fft.fft2(z).abs().pow(2) / float(N * N)
    k = torch.fft.fftfreq(N, d=1.0 / N, device=z.device)
    kr = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2).round().long()
    n_bins = N // 2 + 1
    valid = kr < n_bins
    idx = kr[valid]
    counts = torch.bincount(idx, minlength=n_bins).clamp(min=1).to(P.dtype)
    out = torch.zeros((z.shape[0], n_bins), device=z.device, dtype=P.dtype)
    out.index_add_(1, idx, P[:, valid])
    return out / counts


def high_freq_lsd(pred: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-12) -> Tensor:
    """Log-spectral distance (dB) on radial bins k >= k_Nyq / 4."""
    Pp = radial_psd(pred, mask)
    Pt = radial_psd(target, mask)
    k_min = int(math.ceil((pred.shape[-1] // 2) / 4))
    d = 10.0 * torch.log10((Pp[:, k_min:] + eps) / (Pt[:, k_min:] + eps))
    return d.pow(2).mean(dim=1).sqrt()


def energy_drift(pred: Tensor, T_t: Tensor, mask: Tensor) -> Tensor:
    """Unoptimized First-Law drift |sum M T0_hat - sum M T_t| / sum M T_t."""
    e_p = (pred * mask).sum(dim=(1, 2, 3))
    e_t = (T_t * mask).sum(dim=(1, 2, 3))
    return (e_p - e_t).abs() / e_t.abs().clamp(min=1e-12)


def reconstruction_metrics(pred: Tensor, target: Tensor, mask: Tensor) -> dict[str, Tensor]:
    """Per-sample RMSE / PSNR / SSIM / high-frequency LSD."""
    return {
        "rmse": masked_rmse(pred, target, mask),
        "psnr": masked_psnr(pred, target, mask),
        "ssim": masked_ssim(pred, target, mask),
        "hf_lsd": high_freq_lsd(pred, target, mask),
    }
