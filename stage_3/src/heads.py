"""Shared one-hidden-layer MLP head used by the paper's Stage-3 model."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_head(in_dim: int, out_dim: int, head_type: str = "mlp",
              hidden: int = 512, dropout: float = 0.1) -> MLPHead:
    if head_type != "mlp":
        raise ValueError("the paper's Stage-3 head is a shared MLP")
    return MLPHead(in_dim, out_dim, hidden, dropout)