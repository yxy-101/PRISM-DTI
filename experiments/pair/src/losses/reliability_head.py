"""Losses for the PCS-aware reliability-gated prediction head."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def reliability_head_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: Dict[str, Any],
    sample_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Train `p_final` with BCE, ranking, PPCE proxy, and gate-risk terms."""
    if "p_final" not in outputs:
        zero = labels.float().sum() * 0.0
        return zero, {"enabled": False}

    p_final = outputs["p_final"][:, -1].clamp(1e-6, 1.0 - 1e-6)
    final_logit = outputs.get("final_logit", _logit(p_final))
    p_raw = outputs["p_raw"][:, -1].clamp(1e-6, 1.0 - 1e-6)
    p_do = outputs.get("p_do", outputs["p_raw"])[:, -1].clamp(1e-6, 1.0 - 1e-6)
    pcs = outputs.get("pcs", p_raw - p_do).reshape(-1)
    labels_float = labels.float()

    bce = F.binary_cross_entropy(p_final, labels_float, reduction="none")
    if sample_weights is not None:
        weights = sample_weights.to(device=bce.device, dtype=bce.dtype)
        bce_loss = (bce * weights).sum() / weights.sum().clamp_min(1e-8)
    else:
        bce_loss = bce.mean()

    ranking_loss = pairwise_ranking_loss(final_logit=final_logit, labels=labels)
    ppce_loss = ppce_proxy_loss(
        p_final=p_final,
        p_raw=p_raw,
        pcs=pcs,
        labels=labels,
        tau=float(config.get("ppce_tau", 0.8)),
    )
    gate_loss = gate_risk_loss(
        final_gate=outputs.get("final_gate"),
        p_raw=p_raw,
        pcs=pcs,
        labels=labels,
        tau=float(config.get("ppce_tau", 0.8)),
    )

    bce_weight = float(config.get("bce_weight", 1.0))
    ranking_weight = float(config.get("ranking_loss_weight", 0.1))
    ppce_weight = float(config.get("ppce_proxy_weight", 0.05))
    gate_weight = float(config.get("gate_risk_weight", 0.0))
    total = (
        bce_weight * bce_loss
        + ranking_weight * ranking_loss
        + ppce_weight * ppce_loss
        + gate_weight * gate_loss
    )
    components = {
        "enabled": True,
        "bce_loss": float(bce_loss.detach().cpu().item()),
        "ranking_loss": float(ranking_loss.detach().cpu().item()),
        "ppce_proxy_loss": float(ppce_loss.detach().cpu().item()),
        "gate_risk_loss": float(gate_loss.detach().cpu().item()),
        "bce_weight": bce_weight,
        "ranking_loss_weight": ranking_weight,
        "ppce_proxy_weight": ppce_weight,
        "gate_risk_weight": gate_weight,
        "weighted_loss": float(total.detach().cpu().item()),
    }
    return total, components


def pairwise_ranking_loss(final_logit: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Soft pairwise ranking loss that directly targets AUC-style ordering."""
    positive_scores = final_logit[labels == 1]
    negative_scores = final_logit[labels == 0]
    if positive_scores.numel() == 0 or negative_scores.numel() == 0:
        return final_logit.sum() * 0.0
    score_differences = positive_scores.unsqueeze(1) - negative_scores.unsqueeze(0)
    return F.softplus(-score_differences).mean()


def ppce_proxy_loss(
    p_final: torch.Tensor,
    p_raw: torch.Tensor,
    pcs: torch.Tensor,
    labels: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Penalize final high-confidence positives on raw-positive PCS-risk negatives."""
    negative_mask = labels == 0
    risk_mask = negative_mask & (p_raw >= float(tau)) & (pcs > 0)
    if not bool(risk_mask.any().item()):
        return p_final.sum() * 0.0
    high_final = F.relu(p_final[risk_mask] - float(tau)).pow(2)
    pcs_weight = 1.0 + pcs[risk_mask].clamp_min(0.0).detach()
    return (high_final * pcs_weight).mean()


def gate_risk_loss(
    final_gate: Optional[torch.Tensor],
    p_raw: torch.Tensor,
    pcs: torch.Tensor,
    labels: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Discourage raw-branch trust on raw-high, PCS-positive negative samples."""
    if final_gate is None:
        return p_raw.sum() * 0.0
    gate = final_gate.reshape(-1).clamp(0.0, 1.0)
    negative_mask = labels == 0
    risk_mask = negative_mask & (p_raw >= float(tau)) & (pcs > 0)
    if not bool(risk_mask.any().item()):
        return gate.sum() * 0.0
    pcs_weight = 1.0 + pcs[risk_mask].clamp_min(0.0).detach()
    return (gate[risk_mask].pow(2) * pcs_weight).mean()


def _logit(probability: torch.Tensor) -> torch.Tensor:
    probability = probability.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(probability) - torch.log1p(-probability)
