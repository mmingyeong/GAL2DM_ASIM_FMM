"""
Conditional Flow Matching model for 3D dark matter reconstruction.

Task:
    (ngal, vpec) -> DM (3D voxel field)

Design:
    - Encoder (ResNet-style): condition -> spatial latent h
    - Velocity network (UNet-style): v_theta(x_t, t, h)
    - Flow matching (straight-line / rectified): regress v_theta toward (x1 - x0)
    - Inference: sample x0 ~ N(0,I) and integrate ODE from t=0 to 1 to generate DM.

Inspired by:
    - sidk2/cosmo-compression (CosmoFlow reference code)
    - "CosmoFlow: Scale-Aware Representation Learning for Cosmology with Flow Matching" (arXiv:2507.11842)
"""

import torch
from torch import nn
from src.model_tools import FlowMatching as fm
from src.model_tools import ResNetEncoder3D, UNet3D, UNet3DConfig


class CondCosmoFlow(nn.Module):
    def __init__(
        self,
        cond_channels: int = 2,
        dm_channels: int = 1,
        latent_img_channels: int = 128,
        unet_base_channels: int = 40,
        unet_time_dim: int = 192,
        reverse: bool = False,
    ):
        super().__init__()

        self.cond_channels = cond_channels
        self.dm_channels = dm_channels
        self.latent_img_channels = latent_img_channels
        self.unet_base_channels = unet_base_channels
        self.unet_time_dim = unet_time_dim

        self.encoder = ResNetEncoder3D(
            in_channels=cond_channels,
            latent_img_channels=latent_img_channels,
        )

        velocity_model = UNet3D(UNet3DConfig(
            in_channels=dm_channels,
            latent_img_channels=latent_img_channels,
            time_dim=unet_time_dim,
            base_channels=unet_base_channels,
        ))

        self.flow = fm(velocity_model, reverse=reverse)

    def loss(self, cond: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t = torch.rand((y.shape[0],), device=y.device)
        h = self.encoder(cond)
        x0 = torch.randn_like(y)
        return self.flow.compute_loss(x0=x0, x1=y, h=h, t=t)

    @torch.no_grad()
    def reconstruct(
        self,
        cond: torch.Tensor,
        n_sampling_steps: int = 30,
    ) -> torch.Tensor:
        h = self.encoder(cond)
        x0 = torch.randn(
            (cond.shape[0], self.dm_channels, *cond.shape[2:]),
            device=cond.device,
            dtype=cond.dtype,
        )
        pred = self.flow.predict(x0, h=h, n_sampling_steps=n_sampling_steps)
        return pred