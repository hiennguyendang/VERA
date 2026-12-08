from __future__ import annotations

import torch
import torch.nn as nn

import config
import constants as C
from heads import MLPHead
from pooling import BBoxRegionPool, CrossAttnFuse


def _finish(out: torch.Tensor) -> torch.Tensor:
    """Reshape head output to [B,29,14,3] in stable/improved/worsened order."""
    b, r, _ = out.shape
    return out.view(b, r, C.NUM_CHEX, C.NUM_PROG)


class TemporalProgressionModel(nn.Module):
    """Patch fusion -> current-image detector-box pooling -> shared temporal MLP."""

    def __init__(self, feat_dim: int, fuse_blocks: int = config.FUSE_BLOCKS):
        super().__init__()
        if fuse_blocks not in (0, 1):
            raise ValueError("the paper compares zero versus one temporal fusion block")
        self.fuse = nn.ModuleList([
            CrossAttnFuse(feat_dim, config.FUSE_HEADS, config.HEAD_DROPOUT)
            for _ in range(fuse_blocks)
        ])
        self.pool = BBoxRegionPool(feat_dim, config.POOL_HEADS)
        self.head = MLPHead(feat_dim, C.NUM_CHEX * C.NUM_PROG,
                            config.HEAD_HIDDEN, config.HEAD_DROPOUT)

    def forward(self, batch: dict, return_alpha: bool = False):
        current = batch["patch_curr"]
        prior = batch["patch_prior"]
        for block in self.fuse:
            current = block(current, prior)
        regional, alpha = self.pool(current, batch["box_curr"])
        logits = _finish(self.head(regional))
        return (logits, alpha) if return_alpha else logits


def build_model(feat_dim: int, fuse_blocks: int = config.FUSE_BLOCKS):
    """Build a paper-reported Stage-3 condition from frozen image features only."""
    return TemporalProgressionModel(feat_dim, fuse_blocks)
