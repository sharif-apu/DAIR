"""DAIR restoration network.

A dual-branch (luminance / chrominance) encoder-decoder conditioned on the
SDP features through three pathways:

* which - prior-guided attention in every encoder stage (IGAB with z_l),
* where - per-stage degradation maps that gate the decoder,
* what  - mu-conditioned fusion of the two branches at the bottleneck.

Parameter names match the original training code, so released checkpoints
load with ``strict=True``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class IG_MSA(nn.Module):
    """Channel-wise self-attention whose values are modulated by a prior."""

    def __init__(self, dim, dim_head=64, heads=8):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def forward(self, x_in, prior):
        """x_in, prior: [B, H, W, C] -> [B, H, W, C]"""
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)
        q_inp, k_inp, v_inp = self.to_q(x), self.to_k(x), self.to_v(x)
        q, k, v, prior = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
            (q_inp, k_inp, v_inp, prior.flatten(1, 2)),
        )
        v = v * prior
        q, k, v = q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = (k @ q.transpose(-2, -1)) * self.rescale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
        out_c = self.proj(x).view(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        """x: [B, H, W, C]"""
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        return self.fn(self.norm(x), *args, **kwargs)


class IGAB(nn.Module):
    """Prior-guided attention block ("which" pathway)."""

    def __init__(self, dim, dim_head=64, heads=8, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleList([IG_MSA(dim=dim, dim_head=dim_head, heads=heads),
                           PreNorm(dim, FeedForward(dim=dim))])
            for _ in range(num_blocks)
        ])

    def forward(self, x, prior):
        """x, prior: [B, C, H, W]"""
        x = x.permute(0, 2, 3, 1)
        prior = prior.permute(0, 2, 3, 1)
        for attn, ff in self.blocks:
            x = attn(x, prior) + x
            x = ff(x) + x
        return x.permute(0, 3, 1, 2)


class FusionMu(nn.Module):
    """Bottleneck fusion of the two branches, FiLM-conditioned on mu ("what")."""

    def __init__(self, dim, dim_head=80, heads=4):
        super().__init__()
        self.chrom = IG_MSA(dim, dim_head, heads)
        self.lum = IG_MSA(dim, dim_head, heads)
        self.cross = IG_MSA(dim, dim_head, heads)
        self.c_norm = nn.LayerNorm(dim)
        self.l_norm = nn.LayerNorm(dim)
        self.cr_norm = nn.LayerNorm(dim)
        self.mu_conv = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, 1), nn.SiLU(),
            nn.Conv2d(2 * dim, 2 * dim, 1),
        )

    def forward(self, lum4, chrom4, mu_map):
        c_in = chrom4.permute(0, 2, 3, 1)
        l_in = lum4.permute(0, 2, 3, 1)
        c = self.c_norm(self.chrom(c_in, c_in))
        l = self.l_norm(self.lum(l_in, l_in))
        fused = self.cr_norm(self.cross(c, l) + c + l).permute(0, 3, 1, 2).contiguous()
        gamma, beta = torch.chunk(self.mu_conv(mu_map), 2, dim=1)
        return fused * (1 + gamma) + beta


def lum_chrom(x):
    """Split an RGB tensor into luminance and chrominance (RGB - L)."""
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return lum, x[:, 0:3] - lum


class Illumination_Estimator(nn.Module):
    def __init__(self, n_fea_middle, n_fea_in=4, n_fea_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2,
                                    bias=True, groups=n_fea_in)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img, lum):
        return self.conv2(self.depth_conv(self.conv1(torch.cat([img, lum], dim=1))))


class chrom_Estimator(nn.Module):
    def __init__(self, n_fea_middle, n_fea_in=4, n_fea_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(6, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2,
                                    bias=True, groups=n_fea_in)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img, chrom):
        return self.conv2(self.depth_conv(self.conv1(torch.cat([img, chrom], dim=1))))


def get_attention_config(dim, heads=4):
    return dim // heads, heads


def fft2_features(x):
    """Magnitude and phase of the 2-D FFT of a zero-mean feature map."""
    x = x - x.mean(dim=[2, 3], keepdim=True)
    fft = torch.fft.fft2(x, norm='ortho')
    return torch.cat([torch.abs(fft), torch.angle(fft)], dim=1)


class DegradationAttentionBlock(nn.Module):
    """Predicts a per-stage degradation map from features and prior ("where")."""

    def __init__(self, dim):
        super().__init__()
        self.fuse_lc = nn.Conv2d(dim, dim, 3, padding=1)
        self.to_q = nn.Conv2d(dim, dim, 1)
        self.to_k = nn.Conv2d(dim, dim, 1)
        self.to_v = nn.Conv2d(dim, dim, 1)
        self.freq_proj = nn.Sequential(nn.Conv2d(dim * 2, dim, kernel_size=1), nn.ReLU(inplace=True))
        self.attn_out = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True))
        self.map_out = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, 1, 1),
        )

    def forward(self, feat_lum, feat_chrom, z):
        x = self.fuse_lc(feat_lum + feat_chrom)
        z_enhanced = z + self.freq_proj(fft2_features(z))
        q, k, v = self.to_q(x), self.to_k(z_enhanced), self.to_v(z_enhanced)
        attn_feat = self.attn_out(torch.sigmoid(q * k) * v + x)
        return self.map_out(attn_feat), attn_feat


class DecoderAttentionBlock(nn.Module):
    """Gates decoder features with a degradation map and encoder skip features."""

    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Conv2d(dim, dim, 1)
        self.k_proj = nn.Conv2d(1, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.attn_out = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.ReLU(inplace=True))

    def forward(self, dec_feat, deg_map, feat_lc):
        attn = torch.sigmoid(self.q_proj(dec_feat) * self.k_proj(deg_map))
        return self.attn_out(attn * self.v_proj(feat_lc) + dec_feat)


class DAIRRestorer(nn.Module):
    """Restoration network conditioned on SDP features (x1..x4) and mu."""

    def __init__(self, in_channels=3, out_channels=3, n_feat=40, num_blocks=(1, 1, 1, 1)):
        super().__init__()
        dim = n_feat
        d2, d4, d8 = dim * 2, dim * 4, dim * 8

        self.lum_estimator = Illumination_Estimator(n_feat)
        self.chrom_estimator = chrom_Estimator(n_feat)
        self.lum_embedding = nn.Conv2d(in_channels, dim, 3, 1, 1, bias=False)
        self.chrom_embedding = nn.Conv2d(in_channels, dim, 3, 1, 1, bias=False)

        # Separate luminance / chrominance encoders at four scales
        self.lum_encoder1 = IGAB(dim, *get_attention_config(dim), num_blocks[0])
        self.chrom_encoder1 = IGAB(dim, *get_attention_config(dim), num_blocks[0])
        self.lum_down1 = nn.Conv2d(dim, d2, 4, 2, 1)
        self.chrom_down1 = nn.Conv2d(dim, d2, 4, 2, 1)

        self.lum_encoder2 = IGAB(d2, *get_attention_config(d2), num_blocks[1])
        self.chrom_encoder2 = IGAB(d2, *get_attention_config(d2), num_blocks[1])
        self.lum_down2 = nn.Conv2d(d2, d4, 4, 2, 1)
        self.chrom_down2 = nn.Conv2d(d2, d4, 4, 2, 1)

        self.lum_encoder3 = IGAB(d4, *get_attention_config(d4), num_blocks[2])
        self.chrom_encoder3 = IGAB(d4, *get_attention_config(d4), num_blocks[2])
        self.lum_down3 = nn.Conv2d(d4, d8, 4, 2, 1)
        self.chrom_down3 = nn.Conv2d(d4, d8, 4, 2, 1)

        self.lum_encoder4 = IGAB(d8, *get_attention_config(d8), num_blocks[3])
        self.chrom_encoder4 = IGAB(d8, *get_attention_config(d8), num_blocks[3])

        # Degradation maps ("where")
        self.deg_block1 = DegradationAttentionBlock(dim)
        self.deg_block2 = DegradationAttentionBlock(d2)
        self.deg_block3 = DegradationAttentionBlock(d4)
        self.deg_block4 = DegradationAttentionBlock(d8)

        # mu fusion at the bottleneck ("what")
        self.fusion_mu = FusionMu(d8)

        # Decoder
        self.dup1 = nn.ConvTranspose2d(d8, d4, 2, 2)
        self.dup2 = nn.ConvTranspose2d(d4, d2, 2, 2)
        self.dup3 = nn.ConvTranspose2d(d2, dim, 2, 2)
        self.fuse1 = DecoderAttentionBlock(d8)
        self.fuse2 = DecoderAttentionBlock(d4)
        self.fuse3 = DecoderAttentionBlock(d2)
        self.fuse4 = DecoderAttentionBlock(dim)

        self.recon = nn.Conv2d(dim, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, img, z1, z2, z3, z4, mu):
        """Returns the restored image in [-1, 1] and the four degradation maps."""
        l, c = lum_chrom(img)
        lum_in = self.lrelu(self.lum_embedding(img * self.lum_estimator(img, l) + img))
        chrom_in = self.lrelu(self.chrom_embedding(img * self.chrom_estimator(img, c) + img))

        lum1, chrom1 = self.lum_encoder1(lum_in, z1), self.chrom_encoder1(chrom_in, z1)
        lum2 = self.lum_encoder2(self.lrelu(self.lum_down1(lum1)), z2)
        chrom2 = self.chrom_encoder2(self.lrelu(self.chrom_down1(chrom1)), z2)
        lum3 = self.lum_encoder3(self.lrelu(self.lum_down2(lum2)), z3)
        chrom3 = self.chrom_encoder3(self.lrelu(self.chrom_down2(chrom2)), z3)
        lum4 = self.lum_encoder4(self.lrelu(self.lum_down3(lum3)), z4)
        chrom4 = self.chrom_encoder4(self.lrelu(self.chrom_down3(chrom3)), z4)

        deg1, _ = self.deg_block1(lum1, chrom1, z1)
        deg2, _ = self.deg_block2(lum2, chrom2, z2)
        deg3, _ = self.deg_block3(lum3, chrom3, z3)
        deg4, _ = self.deg_block4(lum4, chrom4, z4)

        merged = self.fusion_mu(lum4, chrom4, mu)

        up1 = self.lrelu(self.dup1(self.fuse1(merged, deg4, lum4 + chrom4)))
        up2 = self.lrelu(self.dup2(self.fuse2(up1, deg3, lum3 + chrom3)))
        up3 = self.lrelu(self.dup3(self.fuse3(up2, deg2, lum2 + chrom2)))
        dec4 = self.fuse4(up3, deg1, lum1 + chrom1)

        out = torch.tanh(self.recon(dec4) + img)
        return out, [deg1, deg2, deg3, deg4]
