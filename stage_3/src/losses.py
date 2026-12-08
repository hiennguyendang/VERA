"""Paper-reported Stage-3 masked CE, ordinal penalty, and temporal-swap consistency."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import constants as C
import config


def class_weight_from_counts(counts) -> torch.Tensor:
    """Mean-normalized inverse-frequency weights for stable, improved, and worsened."""
    counts = np.clip(np.asarray(counts, dtype=np.float64), 1.0, None)
    weights = counts.sum() / (C.NUM_PROG * counts)
    return torch.tensor(weights, dtype=torch.float32)


def progression_loss(logits: torch.Tensor, target: torch.Tensor, region_mask: torch.Tensor,
                     weight: torch.Tensor | None = None,
                     distance_penalty_weight: float = 0.0) -> tuple[torch.Tensor, int]:
    """Weighted CE plus expected ordinal distance over valid region-disease cells."""
    valid = (target != C.UNKNOWN) & region_mask.bool().unsqueeze(-1)
    if not valid.any():
        return logits.sum() * 0.0, 0
    flat_logits = logits[valid]
    flat_target = target[valid]
    if weight is not None:
        weight = weight.to(flat_logits.device)
    loss = F.cross_entropy(flat_logits, flat_target, weight=weight)

    if distance_penalty_weight > 0:
        probs = F.softmax(flat_logits, dim=-1)
        # Class IDs are stable, improved, worsened; ordinal order is improved < stable < worsened.
        coordinates = torch.tensor([0.0, -1.0, 1.0], dtype=probs.dtype, device=probs.device)
        distances = (coordinates[flat_target, None] - coordinates[None, :]).abs()
        loss = loss + float(distance_penalty_weight) * (probs * distances).sum(dim=-1).mean()
    return loss, int(valid.sum())


def flip_consistency_loss(logits: torch.Tensor, flipped_logits: torch.Tensor,
                          region_mask: torch.Tensor,
                          flipped_region_mask: torch.Tensor | None = None,
                          temperature: float = 1.0) -> tuple[torch.Tensor, int]:
    """Symmetric KL after reversing time and exchanging improved with worsened."""
    t = max(float(temperature), 1e-6)
    flip_idx = torch.tensor(C.FLIP_CLASS_MAP, dtype=torch.long, device=logits.device)
    aligned_flip = flipped_logits.index_select(-1, flip_idx)

    logp = F.log_softmax(logits / t, dim=-1)
    p = logp.exp()
    logq = F.log_softmax(aligned_flip / t, dim=-1)
    q = logq.exp()
    per_cell = 0.5 * (
        F.kl_div(logp, q, reduction="none").sum(dim=-1) +
        F.kl_div(logq, p, reduction="none").sum(dim=-1)
    ) * (t * t)

    valid = region_mask.bool()
    if flipped_region_mask is not None:
        valid = valid & flipped_region_mask.bool()
    valid = valid.unsqueeze(-1).expand_as(per_cell)
    excluded = [C.CHEX_INDEX[name] for name in config.FLIP_EXCLUDE_DISEASES
                if name in C.CHEX_INDEX]
    if excluded:
        valid[:, :, excluded] = False
    if not valid.any():
        return logits.sum() * 0.0, 0
    return per_cell[valid].mean(), int(valid.sum())