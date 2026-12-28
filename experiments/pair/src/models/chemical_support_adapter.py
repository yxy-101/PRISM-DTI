"""Evidence-space adaptation conditioned on train-only local chemistry support."""

from __future__ import annotations

import torch
from torch import nn


class ChemicalSupportEvidenceAdapter(nn.Module):
    """Create a zero-initialized latent residual from pair and support features.

    The module changes the fused representation before evidential prediction;
    it does not apply a post-hoc probability transform. The support vector is
    expected to contain train-only smoothed target prevalence, log support
    count, positive/negative same-target chemical similarity, and availability.
    """

    SUPPORT_DIM = 5

    def __init__(
        self,
        representation_dim: int,
        hidden_dim: int = 64,
        max_residual: float = 0.1,
        direct_concat: bool = False,
    ) -> None:
        super().__init__()
        self.representation_dim = int(representation_dim)
        self.max_residual = float(max_residual)
        self.direct_concat = bool(direct_concat)
        if self.max_residual <= 0.0:
            raise ValueError("max_residual must be positive")
        self.support_encoder = nn.Sequential(
            nn.Linear(self.SUPPORT_DIM, int(hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.Tanh(),
        )
        self.residual = nn.Sequential(
            nn.Linear(self.representation_dim + int(hidden_dim), int(hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(hidden_dim), self.representation_dim),
        )
        if not self.direct_concat:
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def forward(self, representation: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        if representation.dim() != 2 or representation.size(-1) != self.representation_dim:
            raise ValueError("representation must have shape [batch, representation_dim]")
        if support.dim() != 2 or support.shape != (representation.size(0), self.SUPPORT_DIM):
            raise ValueError("pair_support_features must have shape [batch, 5]")
        support = support.to(device=representation.device, dtype=representation.dtype)
        if not bool(torch.isfinite(support).all().item()):
            raise ValueError("pair_support_features must be finite")
        context = self.support_encoder(support)
        projected = self.residual(torch.cat((representation, context), dim=-1))
        # No local positive/negative chemical neighbour means no evidence-based
        # reason to alter the backbone representation.
        gate = support[:, 4:5].clamp(0.0, 1.0)
        if self.direct_concat:
            return torch.where(gate > 0, projected, representation)
        residual = self.max_residual * torch.tanh(projected)
        return representation + gate * residual
