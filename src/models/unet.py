"""5-channel Conditional U-Net with log-warped sinusoidal time embeddings & AdaGN FiLM.

Designed for bit-exact parameter parity across B2 (isotropic DDPM), A1 (anisotropic
without physics loss), and OURS (physics-informed anisotropic diffusion), and full
resolution portability between 64x64 and 128x128 grids.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LogWarpedSinusoidalTimeEmbedding(nn.Module):
    """Maps continuous physical time t in [0, t_max] (or normalized [0, 1]) via
    log-warped sinusoidal encoding + 2-layer SiLU MLP.
    """

    def __init__(
        self,
        sin_dim: int = 128,
        emb_dim: int = 256,
        t_max: float = 0.012,
        t_ref: float = 1e-4,
        log_warp: bool = True,
    ) -> None:
        super().__init__()
        self.sin_dim = sin_dim
        self.t_max = float(t_max)
        self.t_ref = float(t_ref)
        self.log_warp = log_warp
        self.mlp = nn.Sequential(
            nn.Linear(sin_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim == 0:
            t = t.unsqueeze(0)
        t = t.float()
        if self.log_warp:
            denom = math.log(1.0 + self.t_max / self.t_ref)
            t_norm = torch.log1p(torch.clamp(t, min=0.0) / self.t_ref) / denom
        else:
            t_norm = t / max(self.t_max, 1e-8)

        half = self.sin_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t_norm * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.sin_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class AdaGNResBlock(nn.Module):
    """Residual block with Adaptive GroupNorm (FiLM scale & shift from time embedding)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_emb_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, 2 * out_ch))
        nn.init.zeros_(self.time_proj[1].weight)
        nn.init.zeros_(self.time_proj[1].bias)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        with torch.no_grad():
            self.conv2.weight.mul_(0.1)
            nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(t_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SpatialSelfAttention(nn.Module):
    """Multi-head 2D spatial self-attention with GroupNorm & residual projection."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).view(B, 3, self.num_heads, self.head_dim, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, N)
        q = q.transpose(-2, -1)  # (B, heads, N, head_dim)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-2, -1).contiguous().view(B, C, H, W)
        return x + self.proj(out)


class Downsample2x(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample2x(nn.Module):
    """Nearest-neighbor upsampling followed by 3x3 conv (avoids checkerboard artifacts)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class ConditionalUNet(nn.Module):
    """Conditional 5-channel U-Net for 2D anisotropic IHCP inversion.

    Input tensor X has shape (B, 5, H, W):
      - A1 / OURS: [M * T_t, M * k_xx, M * k_xy, M * k_yy, M]
      - B2 (DDPM): [M * x_tau, M * T_t, M * t_tilde, 0, M]  (identical param count)

    When residual_t0_prediction=True, returns M * (X[:, 0:1] + dT_0), masked strictly
    to the solid region M = X[:, 4:5].
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attention_levels: tuple[int, ...] = (2, 3),
        num_heads: int = 4,
        time_emb_dim: int = 256,
        t_max: float = 0.012,
        log_warp_time: bool = True,
        residual_t0_prediction: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.residual_t0_prediction = residual_t0_prediction
        self.num_levels = len(channel_mults)
        channels = [base_channels * m for m in channel_mults]

        self.time_embed = LogWarpedSinusoidalTimeEmbedding(
            sin_dim=128,
            emb_dim=time_emb_dim,
            t_max=t_max,
            log_warp=log_warp_time,
        )
        self.stem = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels: list[int] = [channels[0]]
        cur_ch = channels[0]

        for lvl, ch in enumerate(channels[:-1]):
            lvl_blocks = nn.ModuleList()
            lvl_attns = nn.ModuleList()
            for _ in range(num_res_blocks):
                lvl_blocks.append(AdaGNResBlock(cur_ch, ch, time_emb_dim, dropout=dropout))
                lvl_attns.append(
                    SpatialSelfAttention(ch, num_heads=num_heads)
                    if lvl in attention_levels
                    else nn.Identity()
                )
                cur_ch = ch
                skip_channels.append(cur_ch)
            self.enc_blocks.append(lvl_blocks)
            self.enc_attns.append(lvl_attns)
            self.downsamples.append(Downsample2x(cur_ch))
            skip_channels.append(cur_ch)

        # Bottleneck (deepest level)
        bot_ch = channels[-1]
        self.mid_block1 = AdaGNResBlock(cur_ch, bot_ch, time_emb_dim, dropout=dropout)
        self.mid_attn = (
            SpatialSelfAttention(bot_ch, num_heads=num_heads)
            if (self.num_levels - 1) in attention_levels
            else nn.Identity()
        )
        self.mid_block2 = AdaGNResBlock(bot_ch, bot_ch, time_emb_dim, dropout=dropout)
        cur_ch = bot_ch

        # Decoder
        self.upsamples = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()

        for lvl in reversed(range(self.num_levels - 1)):
            ch = channels[lvl]
            self.upsamples.append(Upsample2x(cur_ch))
            lvl_blocks = nn.ModuleList()
            lvl_attns = nn.ModuleList()
            for b_idx in range(num_res_blocks + 1):
                sk_ch = skip_channels.pop()
                lvl_blocks.append(AdaGNResBlock(cur_ch + sk_ch, ch, time_emb_dim, dropout=dropout))
                lvl_attns.append(
                    SpatialSelfAttention(ch, num_heads=num_heads)
                    if (lvl in attention_levels and b_idx == num_res_blocks)
                    else nn.Identity()
                )
                cur_ch = ch
            self.dec_blocks.append(lvl_blocks)
            self.dec_attns.append(lvl_attns)

        # Head (zero-initialized so initial residual output equals T_t)
        self.out_norm = nn.GroupNorm(min(8, cur_ch), cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, 5, H, W) where channel 0 is T_t (or x_tau) and channel 4 is M.
            t: Time tensor of shape (B,).
        """
        t_emb = self.time_embed(t)
        h = self.stem(x)
        skips = [h]

        for lvl_blocks, lvl_attns, down in zip(
            self.enc_blocks, self.enc_attns, self.downsamples, strict=True
        ):
            for blk, attn in zip(lvl_blocks, lvl_attns, strict=True):
                h = attn(blk(h, t_emb))
                skips.append(h)
            h = down(h)
            skips.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for up, lvl_blocks, lvl_attns in zip(
            self.upsamples, self.dec_blocks, self.dec_attns, strict=True
        ):
            h = up(h)
            for blk, attn in zip(lvl_blocks, lvl_attns, strict=True):
                sk = skips.pop()
                if h.shape[-2:] != sk.shape[-2:]:
                    h = F.interpolate(h, size=sk.shape[-2:], mode="nearest")
                h = attn(blk(torch.cat([h, sk], dim=1), t_emb))

        delta = self.out_conv(F.silu(self.out_norm(h)))
        mask = x[:, 4:5]
        if self.residual_t0_prediction:
            return mask * (x[:, 0:1] + delta)
        return mask * delta


def pack_anisotropic_input(
    T_t: Tensor, k_xx: Tensor, k_xy: Tensor, k_yy: Tensor, mask: Tensor
) -> Tensor:
    """Pack canonical 5-channel conditioning tensor [M*T_t, M*k_xx, M*k_xy, M*k_yy, M]."""
    return torch.cat([mask * T_t, mask * k_xx, mask * k_xy, mask * k_yy, mask], dim=1)


def count_parameters(model: nn.Module) -> int:
    """Return exact trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
