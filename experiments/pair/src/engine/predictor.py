"""Prediction loop skeleton.

TODO: Load checkpoints and write branch-preserving prediction CSV files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class Predictor:
    """Minimal predictor that runs one placeholder model forward."""

    model: Any
    checkpoint_path: Optional[str] = None

    def run(self) -> Dict[str, Any]:
        """Run the skeleton prediction smoke test."""
        # TODO: Load model weights, iterate data, and save raw-vs-causal outputs.
        outputs = self.model.forward({}) if hasattr(self.model, "forward") else {}
        return {
            "status": "template_only",
            "checkpoint": self.checkpoint_path,
            "output_keys": sorted(outputs),
        }
