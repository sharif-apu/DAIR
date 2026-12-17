"""Spatially resolved Degradation Prior (SDP) encoder.

A hybrid convolution/attention VAE trained on degraded images only. Its
multi-scale encoder features (x1..x4) and the bottleneck mean (mu) are the
dense priors that condition the restoration network.

Parameter names match the original training code, so released checkpoints
load with ``strict=True``.
"""
import torch
import torch.nn as nn


class MHSA(nn.Module):
    """Multi-head self-attention over all spatial positions."""

    def __init__(self, dim, heads=4):
        super().__init__()
        # Kept for checkpoint compatibility; not applied in forward().
        self.norm = nn.LayerNorm([dim, 1, 1])
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.heads = heads

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.heads, C // self.heads, H * W).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (C ** 0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(2, 3).reshape(B, C, H, W)
        return self.proj(out)


class ResidualAttentionBlock(nn.Module):
    """Residual block with channel attention."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        res = self.conv2(self.relu(self.conv1(x)))
        return x + res * self.ca(res)


class UpResidualAttentionBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1)
        self.res_block = ResidualAttentionBlock(out_ch)

    def forward(self, x):
        return self.res_block(self.up(x))


class SDP(nn.Module):
    """Hybrid VAE that produces the spatially resolved degradation prior.

    Returns ``(x_recon, mu, logvar, x1, x2, x3, x4, z_sample)``. With
    ``skip_decoder=True`` (inference and restorer training) ``x_recon`` is
    ``None`` and the decoder is not run.
    """

    def __init__(self, in_channels=3, base_dim=40, depth=2, latent_dim=320):
        super().__init__()
        # Encoder
        self.down1 = nn.Conv2d(in_channels, base_dim, 3, 1, 1)
        self.enc1 = ResidualAttentionBlock(base_dim)
        self.down2 = nn.Conv2d(base_dim, base_dim * 2, 4, 2, 1)
        self.enc2 = ResidualAttentionBlock(base_dim * 2)
        self.down3 = nn.Conv2d(base_dim * 2, base_dim * 4, 4, 2, 1)
        self.enc3 = ResidualAttentionBlock(base_dim * 4)
        self.down4 = nn.Conv2d(base_dim * 4, base_dim * 8, 4, 2, 1)
        self.enc4 = ResidualAttentionBlock(base_dim * 8)

        # Attention bottleneck and Gaussian posterior
        self.trans_blocks = nn.Sequential(*[MHSA(base_dim * 8) for _ in range(depth)])
        self.to_mu = nn.Conv2d(base_dim * 8, latent_dim, 1)
        self.to_logvar = nn.Conv2d(base_dim * 8, latent_dim, 1)

        # Decoder (used only for SDP pre-training)
        self.dec4 = UpResidualAttentionBlock(base_dim * 8, base_dim * 4)
        self.dec3 = UpResidualAttentionBlock(base_dim * 4, base_dim * 2)
        self.dec2 = UpResidualAttentionBlock(base_dim * 2, base_dim)
        self.dec1 = nn.Conv2d(base_dim, in_channels, 3, 1, 1)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x, skip_decoder=False):
        x1 = self.enc1(self.down1(x))   # [B,  40, H,   W  ]
        x2 = self.enc2(self.down2(x1))  # [B,  80, H/2, W/2]
        x3 = self.enc3(self.down3(x2))  # [B, 160, H/4, W/4]
        x4 = self.enc4(self.down4(x3))  # [B, 320, H/8, W/8]

        z = self.trans_blocks(x4)
        mu = self.to_mu(z)
        logvar = self.to_logvar(z)
        z_sample = self.reparameterize(mu, logvar)

        if skip_decoder:
            return None, mu, logvar, x1, x2, x3, x4, z_sample

        d = self.dec2(self.dec3(self.dec4(z_sample)))
        x_recon = torch.tanh(self.dec1(d))
        return x_recon, mu, logvar, x1, x2, x3, x4, z_sample
