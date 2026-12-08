"""MLP prediction heads and the graph-constrained Stage-2 disease readout."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import constants as C


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int | None = None,
                 dropout: float | None = None):
        super().__init__()
        hidden = config.HEAD_HIDDEN if hidden is None else hidden
        dropout = config.CONCEPT_DROPOUT if dropout is None else dropout
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_head(in_dim: int, out_dim: int, head_type: str | None = None,
              hidden: int | None = None, dropout: float | None = None) -> MLPHead:
    """Create the MLP head used by all Stage-2 paper conditions."""
    selected = config.HEAD_TYPE if head_type is None else head_type
    if selected != "mlp":
        raise ValueError("the paper's Stage-2 conditions use MLP heads")
    return MLPHead(in_dim, out_dim, hidden, dropout)


class ConceptDiseaseHead(nn.Module):
    """Masked, non-negative concept-to-disease mapping from the fixed graph."""

    def __init__(self, num_concepts: int, num_chex: int):
        super().__init__()
        edge_init = max(float(config.FAITHFUL_EDGE_INIT), 1e-6)
        raw_edge_init = torch.log(torch.expm1(torch.tensor(edge_init)))
        self.weight = nn.Parameter(
            torch.full((num_chex, num_concepts), float(raw_edge_init)))
        self.bias = nn.Parameter(torch.full((num_chex,), float(config.FAITHFUL_BIAS_INIT)))
        mask = torch.zeros(num_chex, num_concepts)
        for disease_index, concept_indices in C.CHEX_FROM_CONCEPTS.items():
            for concept_index in concept_indices:
                mask[disease_index, concept_index] = 1.0
        self.register_buffer("cmask", mask)

    @torch.no_grad()
    def initialize_bias_from_prevalence(self, prevalence: torch.Tensor) -> None:
        prevalence = prevalence.to(self.bias.device, self.bias.dtype).clamp(0.01, 0.99)
        self.bias.copy_(torch.logit(prevalence))

    def forward(self, concept_probabilities: torch.Tensor) -> torch.Tensor:
        constrained_weights = F.softplus(self.weight) * self.cmask
        return concept_probabilities @ constrained_weights.t() + self.bias


def make_disease_head(num_concepts: int, num_chex: int) -> ConceptDiseaseHead:
    if config.DISEASE_HEAD != "faithful":
        raise ValueError("the paper's graph-constrained path uses the faithful non-negative head")
    return ConceptDiseaseHead(num_concepts, num_chex)
