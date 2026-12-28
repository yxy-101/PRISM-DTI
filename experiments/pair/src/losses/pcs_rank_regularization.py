"""PCS-guided hard-negative ranking regularization."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def pcs_guided_hard_negative_regularization(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: Dict[str, Any],
    sample_weights: Optional[torch.Tensor] = None,
    epoch: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Rank positives above PCS-risk negatives and suppress raw risk confidence."""
    p_raw = outputs["p_raw"][:, -1].clamp(1e-6, 1.0 - 1e-6)
    p_do = outputs.get("p_do", outputs["p_raw"])[:, -1].clamp(1e-6, 1.0 - 1e-6)
    pcs = outputs.get("pcs", p_raw - p_do).reshape(-1)
    raw_logit = _logit(p_raw)

    tau = float(config.get("tau", 0.8))
    pcs_threshold = float(config.get("pcs_threshold", 0.0))
    margin = float(config.get("margin", 0.0))
    positive_mask = labels == 1
    negative_mask = labels == 0
    mode = str(config.get("mode", "hard_negative")).strip().lower()
    if mode in {"stratified_curriculum", "curriculum"}:
        risk_mask, curriculum_components = _stratified_curriculum_risk_mask(
            p_raw=p_raw,
            pcs=pcs,
            negative_mask=negative_mask,
            config=config,
            epoch=epoch,
        )
    else:
        risk_mask = negative_mask & ((p_raw >= tau) | (pcs > pcs_threshold))
        curriculum_components = {
            "active": True,
            "mode": mode,
            "warmup_epochs": 0,
            "curriculum_scale": 1.0,
            "pcs_quantile": None,
            "pcs_quantile_threshold": pcs_threshold,
            "max_risk_fraction": None,
        }

    ranking_loss = _ranking_loss(
        scores=raw_logit,
        positive_mask=positive_mask,
        risk_mask=risk_mask,
        margin=margin,
    )
    risk_loss = _risk_confidence_loss(
        p_raw=p_raw,
        pcs=pcs,
        risk_mask=risk_mask,
        tau=tau,
        sample_weights=sample_weights,
    )

    ranking_weight = float(config.get("ranking_weight", 0.05))
    risk_weight = float(config.get("risk_weight", 0.05))
    curriculum_scale = float(curriculum_components.get("curriculum_scale", 1.0))
    total = curriculum_scale * (ranking_weight * ranking_loss + risk_weight * risk_loss)

    components = {
        "enabled": True,
        **curriculum_components,
        "ranking_loss": float(ranking_loss.detach().cpu().item()),
        "risk_confidence_loss": float(risk_loss.detach().cpu().item()),
        "ranking_weight": ranking_weight,
        "risk_weight": risk_weight,
        "tau": tau,
        "pcs_threshold": pcs_threshold,
        "margin": margin,
        "positive_count": int(positive_mask.sum().detach().cpu().item()),
        "risk_negative_count": int(risk_mask.sum().detach().cpu().item()),
        "weighted_loss": float(total.detach().cpu().item()),
    }
    return total, components


def _stratified_curriculum_risk_mask(
    p_raw: torch.Tensor,
    pcs: torch.Tensor,
    negative_mask: torch.Tensor,
    config: Dict[str, Any],
    epoch: Optional[int],
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Select only late-stage high-confidence, high-PCS negative samples."""
    zero_mask = negative_mask & torch.zeros_like(negative_mask, dtype=torch.bool)
    current_epoch = 0 if epoch is None else int(epoch)
    warmup_epochs = int(config.get("warmup_epochs", 0))
    ramp_epochs = max(1, int(config.get("ramp_epochs", 1)))
    pcs_quantile = float(config.get("pcs_quantile", 0.75))
    tau = float(config.get("tau", 0.85))
    pcs_threshold = float(config.get("pcs_threshold", 0.0))
    max_risk_fraction = float(config.get("max_risk_fraction", 0.1))

    if current_epoch < warmup_epochs:
        return zero_mask, {
            "active": False,
            "mode": "stratified_curriculum",
            "warmup_epochs": warmup_epochs,
            "current_epoch": current_epoch,
            "curriculum_scale": 0.0,
            "pcs_quantile": pcs_quantile,
            "pcs_quantile_threshold": None,
            "max_risk_fraction": max_risk_fraction,
        }

    quantile_pool_mask = negative_mask & (pcs > pcs_threshold)
    if not bool(quantile_pool_mask.any().item()):
        quantile_threshold = pcs.new_tensor(float("inf"))
    else:
        quantile_threshold = torch.quantile(
            pcs[quantile_pool_mask].detach(),
            q=max(0.0, min(1.0, pcs_quantile)),
        )

    risk_mask = (
        negative_mask
        & (p_raw >= tau)
        & (pcs > pcs_threshold)
        & (pcs >= quantile_threshold)
    )
    risk_mask = _limit_risk_fraction(
        risk_mask=risk_mask,
        p_raw=p_raw,
        pcs=pcs,
        max_risk_fraction=max_risk_fraction,
    )
    elapsed = current_epoch - warmup_epochs + 1
    curriculum_scale = min(1.0, max(0.0, float(elapsed) / float(ramp_epochs)))
    return risk_mask, {
        "active": bool(risk_mask.any().item()),
        "mode": "stratified_curriculum",
        "warmup_epochs": warmup_epochs,
        "current_epoch": current_epoch,
        "curriculum_scale": curriculum_scale,
        "pcs_quantile": pcs_quantile,
        "pcs_quantile_threshold": None
        if torch.isinf(quantile_threshold).item()
        else float(quantile_threshold.detach().cpu().item()),
        "max_risk_fraction": max_risk_fraction,
    }


def _limit_risk_fraction(
    risk_mask: torch.Tensor,
    p_raw: torch.Tensor,
    pcs: torch.Tensor,
    max_risk_fraction: float,
) -> torch.Tensor:
    """Keep only the top-risk negatives when the batch contains too many."""
    risk_count = int(risk_mask.sum().detach().cpu().item())
    if risk_count == 0:
        return risk_mask
    max_fraction = max(0.0, min(1.0, float(max_risk_fraction)))
    if max_fraction <= 0.0:
        return risk_mask & torch.zeros_like(risk_mask, dtype=torch.bool)
    max_count = max(1, int(torch.ceil(p_raw.new_tensor(p_raw.numel() * max_fraction)).item()))
    if risk_count <= max_count:
        return risk_mask

    risk_indices = torch.nonzero(risk_mask, as_tuple=False).reshape(-1)
    risk_scores = p_raw[risk_indices].detach() + pcs[risk_indices].clamp_min(0.0).detach()
    top_positions = torch.topk(risk_scores, k=max_count, largest=True).indices
    keep_indices = risk_indices[top_positions]
    limited = torch.zeros_like(risk_mask, dtype=torch.bool)
    limited[keep_indices] = True
    return limited


def _ranking_loss(
    scores: torch.Tensor,
    positive_mask: torch.Tensor,
    risk_mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    positive_scores = scores[positive_mask]
    risk_scores = scores[risk_mask]
    if positive_scores.numel() == 0 or risk_scores.numel() == 0:
        return scores.sum() * 0.0
    pairwise_margin = positive_scores.unsqueeze(1) - risk_scores.unsqueeze(0)
    return F.softplus(float(margin) - pairwise_margin).mean()


def _risk_confidence_loss(
    p_raw: torch.Tensor,
    pcs: torch.Tensor,
    risk_mask: torch.Tensor,
    tau: float,
    sample_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    if not bool(risk_mask.any().item()):
        return p_raw.sum() * 0.0
    excess_confidence = F.relu(p_raw[risk_mask] - float(tau)).pow(2)
    pcs_weight = 1.0 + pcs[risk_mask].clamp_min(0.0).detach()
    if sample_weights is not None:
        pcs_weight = pcs_weight * sample_weights[risk_mask].to(
            device=pcs_weight.device,
            dtype=pcs_weight.dtype,
        )
    return (excess_confidence * pcs_weight).sum() / pcs_weight.sum().clamp_min(1e-8)


def _logit(probability: torch.Tensor) -> torch.Tensor:
    probability = probability.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(probability) - torch.log1p(-probability)
