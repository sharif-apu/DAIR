import torch
import torch.nn as nn
import torch.nn.functional as F
import piq


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020) on [B, C] features."""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.eps = 1e-8

    def forward(self, features, labels):
        B = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        features = F.normalize(features, dim=1)
        logits = features @ features.T / self.temperature
        logits_mask = 1.0 - torch.eye(B, device=features.device)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + self.eps)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + self.eps)
        return -mean_log_prob_pos.mean()


def kl_divergence(mu, logvar):
    """KL(q(z|x) || N(0, I)), averaged over all latent elements."""
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def restoration_loss(pred, target):
    """L1 + (1 - SSIM); images in [-1, 1], SSIM computed in [0, 1]."""
    ssim = piq.ssim((pred.clamp(-1, 1) + 1) / 2, (target + 1) / 2, data_range=1.0)
    return F.l1_loss(pred, target) + (1 - ssim)
