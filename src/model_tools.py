"""
Flow matching utilities + 3D backbones (encoder + velocity UNet).

Provides:
    - FlowMatching: compute_loss() for rectified flow matching and predict() via ODE integration
    - ConditionedVelocityModel: NeuralODE wrapper
    - 3D encoder/UNet components used for conditional generation.

Notes:
    - 3D ops only (Conv3d/MaxPool3d/trilinear upsample)
    - Avoid in-place latent masking; use vectorized masks
    - No device hardcoding; follow input tensor device/dtype

References:
    sidk2/cosmo-compression, and CosmoFlow paper (arXiv:2507.11842)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torchdyn.core import NeuralODE


# ============================================================
# Flow Matching
# ============================================================

class ConditionedVelocityModel(nn.Module):
    """Wrapper for NeuralODE: forward(t, x) -> dx/dt"""

    def __init__(self, velocity_model: nn.Module, h: Optional[torch.Tensor], reverse: bool = False):
        super().__init__()
        self.velocity_model = velocity_model
        self.h = h
        self.reverse = reverse

    def forward(self, t: torch.Tensor, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # NeuralODE passes t as scalar tensor; ensure shape matches velocity model expectation
        # We forward t as (B,) inside velocity model
        B = x.shape[0]
        if t.ndim == 0:
            t_in = t.expand(B)
        elif t.ndim == 1 and t.shape[0] == B:
            t_in = t
        else:
            t_in = t.reshape(-1).expand(B)

        v = self.velocity_model(x, t=t_in, z=self.h)
        return -v if self.reverse else v


class FlowMatching(nn.Module):
    """Rectified Flow Matching (straight path) with ODE sampling."""

    def __init__(self, velocity_model: nn.Module, sigma: float = 0.0, reverse: bool = False):
        super().__init__()
        self.velocity_model = velocity_model
        self.sigma = float(sigma)
        self.reverse = reverse

    def get_mu_t(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # t is broadcasted to x dims before calling
        return t * x1 + (1.0 - t) * x0

    def get_gamma_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp(2.0 * t * (1.0 - t), min=0.0))

    def sample_xt(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        eps: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # broadcast t to (B,1,1,1,1) for 3D or (B,1,1,1) for 2D
        t_b = t.view(t.shape[0], *([1] * (x0.ndim - 1)))
        mu_t = self.get_mu_t(x0, x1, t_b)
        if self.sigma != 0.0:
            sigma_t = self.get_gamma_t(t_b)
            return mu_t + sigma_t * eps
        return mu_t

    def compute_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        h: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x0: noise (B,C,D,H,W)
        x1: data  (B,C,D,H,W)
        """
        if t is None:
            t = torch.rand((x0.shape[0],), device=x0.device, dtype=x0.dtype)
        else:
            t = t.reshape(-1).to(device=x0.device, dtype=x0.dtype)

        eps = torch.randn_like(x0) if self.sigma != 0.0 else None
        xt = self.sample_xt(x0, x1, t, eps)

        # Straight path => true velocity is constant: u_t = x1 - x0
        ut = x1 - x0

        vt = self.velocity_model(xt, t=t, z=h)
        return torch.mean((vt - ut) ** 2)

    @torch.no_grad()
    def predict(
        self,
        x0: torch.Tensor,
        h: Optional[torch.Tensor] = None,
        n_sampling_steps: int = 50,
        solver: str = "dopri5",
        full_return: bool = False,
    ) -> torch.Tensor:
        """Solve probability flow ODE from t=0 to t=1 starting at x0."""
        ode_func = ConditionedVelocityModel(self.velocity_model, h=h, reverse=self.reverse)
        node = NeuralODE(ode_func, solver=solver, sensitivity="adjoint")

        t_span = torch.linspace(0.0, 1.0, n_sampling_steps, device=x0.device, dtype=x0.dtype)
        traj = node.trajectory(x0, t_span=t_span)  # shape: (T,B,C,D,H,W)
        return traj if full_return else traj[-1]


# ============================================================
# Time embedding (sinusoidal)
# ============================================================

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: (B,) in [0,1]
    returns: (B, dim)
    """
    if t.ndim != 1:
        t = t.reshape(-1)
    device = t.device
    half = dim // 2
    freq = torch.exp(
        -torch.log(torch.tensor(10000.0, device=device)) * torch.arange(0, half, device=device) / half
    )
    # (B, half)
    args = t[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((t.shape[0], 1), device=device, dtype=emb.dtype)], dim=1)
    return emb


# ============================================================
# 3D building blocks
# ============================================================

class AdaGN3D(nn.Module):
    """
    GroupNorm + (optional) adaptive scale/bias from time embedding and vector latent.
    We keep it simple and stable for 3D.
    """

    def __init__(self, num_channels: int, emb_dim: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=min(8, num_channels), num_channels=num_channels)
        self.to_scale = nn.Linear(emb_dim, num_channels)
        self.to_bias = nn.Linear(emb_dim, num_channels)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B,C,D,H,W)
        emb: (B, emb_dim)
        """
        h = self.gn(x)
        s = self.to_scale(emb).view(x.shape[0], x.shape[1], 1, 1, 1)
        b = self.to_bias(emb).view(x.shape[0], x.shape[1], 1, 1, 1)
        return (1.0 + s) * h + b


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = AdaGN3D(out_ch, emb_dim)
        self.act = nn.SiLU()

        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = AdaGN3D(out_ch, emb_dim)

        self.skip = nn.Identity()
        if in_ch != out_ch:
            self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h, emb)
        h = self.act(h)

        h = self.conv2(h)
        h = self.norm2(h, emb)
        h = self.act(h)

        return h + self.skip(x)


class Down3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


class Up3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()

    def forward(self, x: torch.Tensor, size: torch.Size) -> torch.Tensor:
        # size: (B,C,D,H,W) reference for spatial dims
        return nn.functional.interpolate(
            x, size=size[-3:], mode="trilinear", align_corners=False
        )


# ============================================================
# 3D UNet velocity model (x_t, t, z) -> v
# ============================================================

@dataclass
class UNet3DConfig:
    in_channels: int = 1          # DM channel
    base_channels: int = 40
    time_dim: int = 192
    latent_img_channels: int = 128 # z channels (from encoder)
    progressive_masking: bool = True


class UNet3D(nn.Module):
    """
    3D conditional UNet velocity model.
      - x: (B, Cx, D,H,W)
      - t: (B,) in [0,1]
      - z: (B, Cz, Dz,Hz,Wz) (encoder output). We upsample to x resolution, optionally mask channels.
    """

    def __init__(self, cfg: UNet3DConfig):
        super().__init__()
        self.cfg = cfg

        # time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.time_dim * 4),
            nn.SiLU(),
            nn.Linear(cfg.time_dim * 4, cfg.time_dim * 4),
            nn.SiLU(),
        )
        self.emb_dim = cfg.time_dim * 4

        # input: concat(x, z_up) so channels = in + latent
        self.conv_in = nn.Conv3d(cfg.in_channels + cfg.latent_img_channels, cfg.base_channels, 3, padding=1)

        # down path
        ch1 = cfg.base_channels
        ch2 = ch1 * 2
        ch3 = ch2 * 2
        ch4 = ch3 * 2

        self.rb1 = ResBlock3D(ch1, ch1, self.emb_dim)
        self.down1 = Down3D(ch1)

        self.rb2 = ResBlock3D(ch1, ch2, self.emb_dim)
        self.rb2b = ResBlock3D(ch2, ch2, self.emb_dim)
        self.down2 = Down3D(ch2)

        self.rb3 = ResBlock3D(ch2, ch3, self.emb_dim)
        self.rb3b = ResBlock3D(ch3, ch3, self.emb_dim)
        self.down3 = Down3D(ch3)

        # bottleneck
        self.mid1 = ResBlock3D(ch3, ch4, self.emb_dim)
        self.mid2 = ResBlock3D(ch4, ch4, self.emb_dim)

        # up path
        self.up3 = Up3D(ch4)
        self.urb3 = ResBlock3D(ch4 + ch3, ch3, self.emb_dim)
        self.urb3b = ResBlock3D(ch3, ch3, self.emb_dim)

        self.up2 = Up3D(ch3)
        self.urb2 = ResBlock3D(ch3 + ch2, ch2, self.emb_dim)
        self.urb2b = ResBlock3D(ch2, ch2, self.emb_dim)

        self.up1 = Up3D(ch2)
        self.urb1 = ResBlock3D(ch2 + ch1, ch1, self.emb_dim)
        self.urb1b = ResBlock3D(ch1, ch1, self.emb_dim)

        self.conv_out = nn.Conv3d(ch1, cfg.in_channels, kernel_size=1)

    def _mask_latent_channels(self, z_up: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Progressive masking (vectorized, out-of-place).
        keep = max(1, C - floor(C*t))
        """
        if not self.cfg.progressive_masking:
            return z_up

        B, C, D, H, W = z_up.shape
        t_ = t.view(B, 1).clamp(0.0, 1.0)  # (B,1)
        keep = (C - torch.floor(C * t_)).clamp(min=1).to(torch.long)  # (B,1)

        ch = torch.arange(C, device=z_up.device).view(1, C)  # (1,C)
        mask = (ch < keep).view(B, C, 1, 1, 1).to(z_up.dtype)
        return z_up * mask

    def forward(self, x: torch.Tensor, t: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, in_channels, D,H,W)
        t: (B,)
        z: (B, latent_img_channels, Dz,Hz,Wz)
        """
        B = x.shape[0]
        t = t.reshape(B)  # (B,)

        # build time embedding
        t_emb = sinusoidal_time_embedding(t, self.cfg.time_dim).to(x.dtype)  # (B, time_dim)
        emb = self.time_mlp(t_emb)  # (B, emb_dim)

        # upsample z to x spatial dims
        if z is None:
            # allow unconditional use
            z_up = torch.zeros((B, self.cfg.latent_img_channels, *x.shape[-3:]),
                               device=x.device, dtype=x.dtype)
        else:
            z_up = nn.functional.interpolate(z, size=x.shape[-3:], mode="trilinear", align_corners=False)
            z_up = self._mask_latent_channels(z_up, t)

        h = torch.cat([x, z_up], dim=1)
        h = self.conv_in(h)

        # down with skips
        s1 = self.rb1(h, emb)
        h = self.down1(s1)

        h = self.rb2(h, emb)
        s2 = self.rb2b(h, emb)
        h = self.down2(s2)

        h = self.rb3(h, emb)
        s3 = self.rb3b(h, emb)
        h = self.down3(s3)

        # bottleneck
        h = self.mid1(h, emb)
        h = self.mid2(h, emb)

        # up
        h = self.up3(h, s3.shape)
        h = torch.cat([h, s3], dim=1)
        h = self.urb3(h, emb)
        h = self.urb3b(h, emb)

        h = self.up2(h, s2.shape)
        h = torch.cat([h, s2], dim=1)
        h = self.urb2(h, emb)
        h = self.urb2b(h, emb)

        h = self.up1(h, s1.shape)
        h = torch.cat([h, s1], dim=1)
        h = self.urb1(h, emb)
        h = self.urb1b(h, emb)

        return self.conv_out(h)


# ============================================================
# 3D ResNet encoder for condition (ngal + vpec)
# ============================================================

class ResBlockEnc3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.act = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(out_ch)

        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResNetEncoder3D(nn.Module):
    """
    Condition encoder: (B,2,D,H,W) -> (B, latent_img_channels, Dz,Hz,Wz)
    We downsample a few times to get a compact spatial latent.
    """

    def __init__(self, in_channels: int = 2, latent_img_channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        self.layer1 = ResBlockEnc3D(32, 64, stride=2)   # /2
        self.layer2 = ResBlockEnc3D(64, 128, stride=2)  # /4
        self.layer3 = ResBlockEnc3D(128, 128, stride=1)
        self.layer4 = ResBlockEnc3D(128, 256, stride=2) # /8

        self.out = nn.Conv3d(256, latent_img_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return self.out(h)
