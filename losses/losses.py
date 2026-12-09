"""Loss functions for FaRL-CMRGNet."""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCrossEntropy(nn.Module):
    """Cross-entropy with optional logit adjustment tau * log(pi) and label smoothing."""

    def __init__(self, class_counts: List[int], tau: float = 1.0, label_smoothing: float = 0.05) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
        priors = counts / counts.sum()
        self.register_buffer("log_priors", torch.log(priors + 1e-12))
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        adj_logits = logits_f + self.tau * self.log_priors.to(device=logits.device, dtype=torch.float32).unsqueeze(0)
        return F.cross_entropy(adj_logits, targets, label_smoothing=self.label_smoothing)


class RegionReliabilityLoss(nn.Module):
    """Smooth-L1 + pairwise ranking loss over 4 anatomical regions [jaw, brows, eyes_nose, mouth]."""

    def __init__(self, rank_weight: float = 0.25, margin: float = 0.1) -> None:
        super().__init__()
        self.rank_weight = rank_weight
        self.margin = margin

    def forward(
        self,
        r_hat: torch.Tensor,
        r_target: torch.Tensor,
        region_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute regression + directional ranking loss on (B, 4) region predictions in fp32."""
        r_hat_f = r_hat.float()
        r_target_f = r_target.float()
        diff = F.smooth_l1_loss(r_hat_f, r_target_f, beta=0.1, reduction="none")
        if region_valid_mask is not None:
            mask = region_valid_mask.float()
            reg_loss = (diff * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            reg_loss = diff.mean()

        # Pairwise ranking across flattened valid region scores so cleaner regions score higher
        flat_p = r_hat_f.reshape(-1)
        flat_t = r_target_f.reshape(-1)
        if region_valid_mask is not None:
            keep = region_valid_mask.reshape(-1) > 0.5
            flat_p, flat_t = flat_p[keep], flat_t[keep]

        n = flat_p.numel()
        if n < 2:
            return reg_loss

        t_diff = flat_t.unsqueeze(1) - flat_t.unsqueeze(0)
        p_diff = flat_p.unsqueeze(1) - flat_p.unsqueeze(0)
        pairs = t_diff > self.margin
        if pairs.any():
            rank_loss = F.relu((t_diff - p_diff)[pairs]).mean()
            return reg_loss + self.rank_weight * rank_loss
        return reg_loss


class SupConLoss(nn.Module):
    """Numerically stable Supervised Contrastive loss computed in fp32 to avoid fp16 underflow."""

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        feat_f = F.normalize(features.float(), dim=-1)
        device = feat_f.device
        b = feat_f.shape[0]
        if b < 2:
            return feat_f.new_tensor(0.0)

        sim = (feat_f @ feat_f.t()) / self.temperature
        sim_max, _ = sim.max(dim=1, keepdim=True)
        logits = sim - sim_max.detach()

        labels_col = labels.view(-1, 1)
        pos_mask = (labels_col == labels_col.t()).to(torch.float32)
        eye = torch.eye(b, device=device, dtype=torch.float32)
        pos_mask = pos_mask * (1.0 - eye)
        logits_mask = 1.0 - eye

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        pos_per_row = pos_mask.sum(dim=1)
        valid = pos_per_row > 0
        if not valid.any():
            return feat_f.new_tensor(0.0)
        mean_log_prob_pos = (pos_mask[valid] * log_prob[valid]).sum(dim=1) / pos_per_row[valid]
        return -mean_log_prob_pos.mean()
