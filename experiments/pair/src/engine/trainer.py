"""Dummy training loop for raw-vs-causal EviTAPB-DTI ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from src.losses.evidential_loss import evidential_loss
from src.losses.pcs_rank_regularization import (
    pcs_guided_hard_negative_regularization,
)
from src.losses.reliability_head import reliability_head_loss


@dataclass
class Trainer:
    """Run a tiny optimization loop against synthetic DTI feature inputs.

    TODO: Replace this with real dataloaders, validation, and checkpointing.
    """

    model: torch.nn.Module
    config: Dict[str, Any]
    config_path: str

    def run(self) -> Dict[str, Any]:
        """Train for a few dummy steps and report branch output statistics."""
        trainer_config = self.config.get("trainer", {})
        dummy_config = self.config.get("dummy_batch", {})
        model_config = self.config.get("model", {})

        requested_device = str(trainer_config.get("device", "cpu"))
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        device = torch.device(requested_device)
        batch_size = int(trainer_config.get("batch_size", 2))
        num_steps = int(trainer_config.get("num_steps", 2))
        learning_rate = float(trainer_config.get("learning_rate", 1e-3))
        loss_config = self._resolve_loss_config()
        pcs_rank_config = self._resolve_pcs_rank_regularization_config()
        reliability_head_config = self._resolve_reliability_head_config()

        module_switches = self._apply_module_switches()
        frozen_modules = self._set_module_trainability(module_switches)
        disabled_modules = [
            name for name, enabled in module_switches.items() if not enabled
        ]
        self.model.to(device)
        self.model.train()
        trainable_parameters = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters remain after applying switches.")
        optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
        loss_history = []
        final_shapes = {}

        for _step in range(num_steps):
            batch = self._build_dummy_batch(
                batch_size=batch_size,
                dummy_config=dummy_config,
                model_config=model_config,
                randomization_config=self.config.get("randomization", {}),
                module_switches=module_switches,
                step=_step,
                device=device,
            )
            targets = torch.randint(
                low=0,
                high=int(model_config.get("num_classes", 2)),
                size=(batch_size,),
                device=device,
            )

            optimizer.zero_grad()
            outputs = self.model(batch)
            loss = self._configured_branch_loss(
                outputs=outputs,
                branch="raw",
                targets=targets,
                loss_config=loss_config,
                step=_step,
            )
            if module_switches["causal_branch"] and "p_do" in outputs:
                loss = loss + self._configured_branch_loss(
                    outputs=outputs,
                    branch="causal",
                    targets=targets,
                    loss_config=loss_config,
                    step=_step,
                )
            if "alpha_pair" in outputs:
                pair_weight = float(
                    self.config.get("loss", {}).get("pair_support_loss_weight", 1.0)
                )
                pair_loss = evidential_loss(
                    alpha=outputs["alpha_pair"],
                    targets=targets,
                    loss_type=str(loss_config["evidential_loss_type"]),
                    kl_weight=float(loss_config["kl_weight"]),
                    kl_annealing_factor=self._kl_annealing_factor(_step, loss_config),
                )
                loss = loss + pair_weight * pair_loss
            if pcs_rank_config["enabled"]:
                rank_loss, _rank_components = pcs_guided_hard_negative_regularization(
                    outputs=outputs,
                    labels=targets,
                    config=pcs_rank_config,
                )
                loss = loss + float(pcs_rank_config["loss_weight"]) * rank_loss
            if reliability_head_config["enabled"]:
                head_loss, _head_components = reliability_head_loss(
                    outputs=outputs,
                    labels=targets,
                    config=reliability_head_config,
                )
                loss = loss + float(reliability_head_config["loss_weight"]) * head_loss
            loss.backward()
            optimizer.step()

            loss_history.append(round(float(loss.detach().cpu().item()), 6))
            final_shapes = _tensor_shapes(outputs)

        return {
            "status": "ok",
            "config": self.config_path,
            "steps": num_steps,
            "loss_history": loss_history,
            "loss_config": loss_config,
            "pcs_rank_regularization_config": pcs_rank_config,
            "reliability_head_config": reliability_head_config,
            "output_shapes": final_shapes,
            "module_switches": module_switches,
            "disabled_modules": disabled_modules,
            "frozen_modules": frozen_modules,
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
            "required_external_features": self.model.required_external_features(),
        }

    def _resolve_reliability_head_config(self) -> Dict[str, Any]:
        """Normalize optional reliability-head settings for dummy training."""
        configured = self.config.get("reliability_head", {})
        if not isinstance(configured, dict):
            configured = {}
        return {
            "enabled": _as_bool(configured.get("enabled", False)),
            "loss_weight": float(configured.get("loss_weight", 1.0)),
            "bce_weight": float(configured.get("bce_weight", 1.0)),
            "ranking_loss_weight": float(configured.get("ranking_loss_weight", 0.1)),
            "ppce_proxy_weight": float(configured.get("ppce_proxy_weight", 0.05)),
            "gate_risk_weight": float(configured.get("gate_risk_weight", 0.0)),
            "ppce_tau": float(configured.get("ppce_tau", 0.8)),
        }

    def _resolve_pcs_rank_regularization_config(self) -> Dict[str, Any]:
        """Normalize optional PCS-guided hard-negative ranking settings."""
        configured = self.config.get("pcs_rank_regularization", {})
        if not isinstance(configured, dict):
            configured = {}
        return {
            "enabled": _as_bool(configured.get("enabled", False)),
            "loss_weight": float(configured.get("loss_weight", 1.0)),
            "ranking_weight": float(configured.get("ranking_weight", 0.05)),
            "risk_weight": float(configured.get("risk_weight", 0.05)),
            "tau": float(configured.get("tau", 0.8)),
            "pcs_threshold": float(configured.get("pcs_threshold", 0.0)),
            "margin": float(configured.get("margin", 0.0)),
        }

    def _resolve_loss_config(self) -> Dict[str, Any]:
        """Normalize dummy-trainer loss settings."""
        trainer_config = self.config.get("trainer", {})
        configured = self.config.get("loss", {})
        if not isinstance(configured, dict):
            configured = {}
        loss_type = str(
            configured.get(
                "type", configured.get("loss_type", self.config.get("loss_type", "nll"))
            )
        ).strip().lower()
        if loss_type in {"edl", "evidential", "dirichlet"}:
            loss_type = "evidential"
        return {
            "type": loss_type,
            "evidential_loss_type": str(
                configured.get(
                    "evidential_loss_type", configured.get("edl_type", "digamma")
                )
            ).strip().lower(),
            "raw_loss_weight": float(
                configured.get("raw_loss_weight", trainer_config.get("raw_loss_weight", 1.0))
            ),
            "causal_loss_weight": float(
                configured.get(
                    "causal_loss_weight",
                    trainer_config.get("causal_loss_weight", 1.0),
                )
            ),
            "kl_weight": float(configured.get("kl_weight", 0.0)),
            "kl_annealing_epochs": int(configured.get("kl_annealing_epochs", 1)),
            "uncertainty_regularizer_weight": float(
                configured.get(
                    "uncertainty_regularizer_weight",
                    trainer_config.get("uncertainty_weight", 0.01),
                )
            ),
        }

    def _configured_branch_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        branch: str,
        targets: torch.Tensor,
        loss_config: Dict[str, Any],
        step: int,
    ) -> torch.Tensor:
        """Compute either legacy NLL or configured EDL dummy loss."""
        is_raw = branch == "raw"
        branch_weight = float(
            loss_config["raw_loss_weight"]
            if is_raw
            else loss_config["causal_loss_weight"]
        )
        if loss_config["type"] == "evidential":
            alpha_key = "alpha_raw" if is_raw else "alpha_do"
            uncertainty_key = "u_raw" if is_raw else "u_do"
            branch_loss = evidential_loss(
                alpha=outputs[alpha_key],
                targets=targets,
                loss_type=str(loss_config["evidential_loss_type"]),
                kl_weight=float(loss_config["kl_weight"]),
                kl_annealing_factor=self._kl_annealing_factor(step, loss_config),
            )
            uncertainty_penalty = outputs[uncertainty_key].mean()
            return branch_weight * (
                branch_loss
                + float(loss_config["uncertainty_regularizer_weight"])
                * uncertainty_penalty
            )

        probability_key = "p_raw" if is_raw else "p_do"
        uncertainty_key = "u_raw" if is_raw else "u_do"
        log_probs = torch.log(outputs[probability_key].clamp_min(1e-8))
        classification_loss = F.nll_loss(log_probs, targets)
        uncertainty_penalty = outputs[uncertainty_key].mean()
        return branch_weight * (
            classification_loss
            + float(loss_config["uncertainty_regularizer_weight"]) * uncertainty_penalty
        )

    @staticmethod
    def _kl_annealing_factor(step: int, loss_config: Dict[str, Any]) -> float:
        """Return a simple step-based KL annealing factor in [0, 1]."""
        annealing_steps = int(loss_config.get("kl_annealing_epochs", 1))
        if annealing_steps <= 0:
            return 1.0
        return min(1.0, float(step + 1) / float(annealing_steps))

    def _build_dummy_batch(
        self,
        batch_size: int,
        dummy_config: Dict[str, Any],
        model_config: Dict[str, Any],
        randomization_config: Dict[str, Any],
        module_switches: Dict[str, bool],
        step: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Create a synthetic batch matching the raw backbone input contract."""
        protein_seq_len = int(dummy_config.get("protein_seq_len", 32))
        drug2d_seq_len = int(dummy_config.get("drug2d_seq_len", 24))
        drug3d_num_nodes = int(dummy_config.get("drug3d_num_nodes", 16))

        protein_input_dim = int(model_config.get("protein_input_dim", 1024))
        drug2d_input_dim = int(model_config.get("drug2d_input_dim", 768))
        drug3d_input_dim = int(model_config.get("drug3d_input_dim", 300))

        protein_features = torch.randn(
            batch_size, protein_seq_len, protein_input_dim, device=device
        )
        if module_switches["target_randomization"]:
            protein_features = self._randomize_dummy_protein_features(
                protein_features=protein_features,
                randomization_config=randomization_config,
                step=step,
            )

        return {
            "protein_features": protein_features,
            "drug2d_features": torch.randn(
                batch_size, drug2d_seq_len, drug2d_input_dim, device=device
            ),
            "drug3d_features": torch.randn(
                batch_size, drug3d_num_nodes, drug3d_input_dim, device=device
            ),
        }

    def _randomize_dummy_protein_features(
        self,
        protein_features: torch.Tensor,
        randomization_config: Dict[str, Any],
        step: int,
    ) -> torch.Tensor:
        """Apply config-controlled target randomization to synthetic features."""
        mode = str(randomization_config.get("mode", "delete")).lower()
        if mode == "delete":
            rate = float(randomization_config.get("deletion_rate", 0.15))
        elif mode == "mutate":
            rate = float(randomization_config.get("mutation_rate", 0.15))
        else:
            rate = float(
                randomization_config.get(
                    "rate", randomization_config.get("deletion_rate", 0.15)
                )
            )
        rate = _clamp_probability(rate)
        seed = int(randomization_config.get("seed", 7)) + int(step)
        generator = torch.Generator()
        generator.manual_seed(seed)

        if mode == "delete":
            keep_mask = torch.rand(
                protein_features.size(0),
                protein_features.size(1),
                1,
                generator=generator,
            ) >= rate
            keep_mask = keep_mask.to(protein_features.device)
            all_deleted = ~keep_mask.any(dim=1, keepdim=True)
            if bool(all_deleted.any().item()):
                first_position = torch.zeros_like(keep_mask)
                first_position[:, :1, :] = True
                keep_mask = torch.where(
                    all_deleted.expand_as(keep_mask),
                    first_position,
                    keep_mask,
                )
            return protein_features * keep_mask.to(protein_features.dtype)

        if mode == "mutate":
            mutate_mask = torch.rand(
                protein_features.size(0),
                protein_features.size(1),
                1,
                generator=generator,
            ) < rate
            replacement = torch.randn(
                protein_features.shape,
                generator=generator,
                dtype=protein_features.dtype,
            )
            return torch.where(
                mutate_mask.to(protein_features.device),
                replacement.to(protein_features.device),
                protein_features,
            )

        if mode == "shuffle":
            permutation = torch.randperm(
                protein_features.size(1),
                generator=generator,
                device=torch.device("cpu"),
            ).to(protein_features.device)
            return protein_features.index_select(dim=1, index=permutation)

        raise ValueError("Unsupported target randomization mode: %s" % mode)

    def _apply_module_switches(self) -> Dict[str, bool]:
        """Apply config-driven ablation switches to the model instance."""
        switches = _resolve_module_switches(self.config)
        attribute_map = {
            "enable_causal_branch": switches["causal_branch"],
            "enable_randomization": switches["target_randomization"],
            "use_cam": switches["cam"],
            "use_backdoor": switches["backdoor"],
        }
        for attribute_name, enabled in attribute_map.items():
            if hasattr(self.model, attribute_name):
                setattr(self.model, attribute_name, enabled)
        if hasattr(self.model, "module_switches"):
            return self.model.module_switches()
        return switches

    def _set_module_trainability(self, switches: Dict[str, bool]) -> List[str]:
        """Freeze disabled ablation modules before optimizer construction."""
        for parameter in self.model.parameters():
            parameter.requires_grad = True

        frozen_modules = []
        if not switches["causal_branch"]:
            frozen_modules.extend(
                _set_requires_grad(getattr(self.model, "cam", None), "cam", False)
            )
            frozen_modules.extend(
                _set_requires_grad(
                    getattr(self.model, "causal_fusion", None),
                    "causal_fusion",
                    False,
                )
            )
            frozen_modules.extend(
                _set_requires_grad(
                    getattr(self.model, "causal_evidential_head", None),
                    "causal_evidential_head",
                    False,
                )
            )
            frozen_modules.append("backdoor_pooling")
            return frozen_modules

        if not switches["cam"]:
            frozen_modules.extend(
                _set_requires_grad(getattr(self.model, "cam", None), "cam", False)
            )
        if not switches["backdoor"]:
            frozen_modules.append("backdoor_pooling")
        return frozen_modules


def _tensor_shapes(outputs: Dict[str, Any]) -> Dict[str, list]:
    """Return tensor output shapes as plain lists for JSON logging."""
    return {
        key: list(value.shape)
        for key, value in outputs.items()
        if torch.is_tensor(value)
    }


def _resolve_module_switches(config: Dict[str, Any]) -> Dict[str, bool]:
    """Resolve effective raw-vs-causal ablation switches from config."""
    ablation_config = config.get("ablation", {})
    debiasing_config = config.get("debiasing", {})
    randomization_config = config.get("randomization", {})

    causal_enabled = _as_bool(
        ablation_config.get("causal_branch", debiasing_config.get("enabled", True))
    )
    randomization_enabled = _as_bool(
        ablation_config.get(
            "target_randomization", randomization_config.get("enabled", True)
        )
    )
    cam_enabled = causal_enabled and _as_bool(
        ablation_config.get("cam", debiasing_config.get("use_cam", True))
    )
    backdoor_enabled = causal_enabled and _as_bool(
        ablation_config.get("backdoor", debiasing_config.get("use_backdoor", True))
    )
    return {
        "causal_branch": causal_enabled,
        "target_randomization": randomization_enabled,
        "cam": cam_enabled,
        "backdoor": backdoor_enabled,
    }


def _set_requires_grad(module: Any, module_name: str, requires_grad: bool) -> List[str]:
    """Set trainability on a module if it exists and return frozen names."""
    if module is None:
        return []
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad
    if requires_grad:
        return []
    return [module_name]


def _as_bool(value: Any) -> bool:
    """Parse booleans from YAML/JSON scalar values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _clamp_probability(value: float) -> float:
    """Clamp a config probability into [0, 1]."""
    return min(1.0, max(0.0, float(value)))
