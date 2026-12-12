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


def masked_sobolev_h1(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    domain_length: float = 1.0,
    relative: bool = True,
) -> Tensor:
    """Discrete Sobolev H^1 error strictly on solid cells M=1 and interior solid-solid faces.

    Computes ||e||_{H^1} = sqrt(||e||_{L^2}^2 + ||grad e||_{L^2}^2) with e = pred - target,
    using finite differences only across faces where both neighboring cells are solid (M=1).
    When ``relative=True`` (default), normalizes by ||target||_{H^1}.
    """
    x = pred.float()
    y = target.float()
    m = (mask > 0.5).float()
    h = domain_length / float(x.shape[-1])
    h2 = h * h

    # Interior solid-solid face masks (no void-boundary contamination)
    mx = m[:, :, :, 1:] * m[:, :, :, :-1]
    my = m[:, :, 1:, :] * m[:, :, :-1, :]

    def _h1_norm_sq(f: Tensor) -> Tensor:
        l2_sq = h2 * (f.pow(2) * m).sum(dim=(1, 2, 3))
        dx = (f[:, :, :, 1:] - f[:, :, :, :-1]) / h
        dy = (f[:, :, 1:, :] - f[:, :, :-1, :]) / h
        grad_sq = h2 * ((dx.pow(2) * mx).sum(dim=(1, 2, 3)) + (dy.pow(2) * my).sum(dim=(1, 2, 3)))
        return l2_sq + grad_sq

    err_h1 = _h1_norm_sq(x - y).clamp(min=0.0).sqrt()
    if not relative:
        return err_h1
    tgt_h1 = _h1_norm_sq(y).clamp(min=1e-12).sqrt()
    return err_h1 / tgt_h1


def reconstruction_metrics(pred: Tensor, target: Tensor, mask: Tensor) -> dict[str, Tensor]:
    """Per-sample RMSE / PSNR / SSIM / high-frequency LSD."""
    return {
        "rmse": masked_rmse(pred, target, mask),
        "psnr": masked_psnr(pred, target, mask),
        "ssim": masked_ssim(pred, target, mask),
        "hf_lsd": high_freq_lsd(pred, target, mask),
    }


# Uncertainty Quantification (UQ) calibration metrics (samples: (K, B, 1, H, W))
def _pearson_1d(x: Tensor, y: Tensor) -> float:
    if x.numel() < 2:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = (xc.pow(2).sum().sqrt() * yc.pow(2).sum().sqrt()).clamp(min=1e-12)
    return float((xc * yc).sum() / denom)


def _rank_1d(x: Tensor) -> Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(x, dtype=torch.float32)
    ranks[order] = torch.arange(x.numel(), device=x.device, dtype=torch.float32)
    return ranks


def uq_metrics(
    samples: Tensor,
    target: Tensor,
    mask: Tensor,
    ece_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict[str, float]:
    """Compute UQ calibration metrics strictly over solid pixels M = 1.

    Args:
        samples: Ensemble tensor of shape (K, B, 1, H, W) with K >= 2.
        target: Ground-truth T0 of shape (B, 1, H, W).
        mask: Binary solid mask of shape (B, 1, H, W).

    Returns:
        Dictionary with pooled Error-Std ``pearson_r``, ``spearman_rho``, ``ece``,
        ``cov90``, ``cov95``, ``mean_std``, and ensemble-mean ``mean_rmse``.
    """
    if samples.ndim != 5 or samples.shape[0] < 2:
        raise ValueError(f"Expected samples of shape (K>=2, B, 1, H, W), got {tuple(samples.shape)}")
    s = samples.float()
    tgt = target.float()
    solid = (mask > 0.5)

    mean = s.mean(dim=0)
    std = s.std(dim=0, unbiased=True)
    abs_err = (mean - tgt).abs()

    err_flat = abs_err[solid]
    std_flat = std[solid]
    pearson_r = _pearson_1d(err_flat, std_flat)
    spearman_rho = _pearson_1d(_rank_1d(err_flat), _rank_1d(std_flat))

    # Empirical quantile coverage over solid pixels
    # Reshape samples to (K, N_solid) for fast quantile computation
    s_solid = s[:, solid]  # (K, N_solid)
    t_solid = tgt[solid]   # (N_solid,)

    def _cov(level: float) -> float:
        alpha = 0.5 * (1.0 - level)
        q_lo = torch.quantile(s_solid, alpha, dim=0)
        q_hi = torch.quantile(s_solid, 1.0 - alpha, dim=0)
        return float(((t_solid >= q_lo) & (t_solid <= q_hi)).float().mean().item())

    ece_errs = [abs(_cov(lvl) - lvl) for lvl in ece_levels]
    return {
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "ece": float(sum(ece_errs) / len(ece_errs)),
        "cov90": _cov(0.90),
        "cov95": _cov(0.95),
        "mean_std": float(std_flat.mean().item()) if std_flat.numel() else 0.0,
        "mean_rmse": float(masked_rmse(mean, tgt, mask).mean().item()),
    }
