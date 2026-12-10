"""
Monte Carlo Dropout uncertainty quantification.

Why MC-Dropout and not a deep ensemble: an ensemble of N independently
trained models would mean N models resident in RAM simultaneously, which
is the one thing we most want to avoid on an 8GB laptop. MC-Dropout gets a
usable epistemic-uncertainty estimate out of the *single* model we already
loaded, at the cost of a handful of extra forward passes (see
config.MC_DROPOUT_PASSES) instead of extra RAM.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from . import config


@dataclass
class UncertaintyResult:
    mean_probs: Dict[str, float]
    std_probs: Dict[str, float]
    predictive_entropy: float  # scalar summary, averaged over pathologies
    high_uncertainty: bool


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-8
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


@torch.no_grad()
def mc_dropout_predict(model: torch.nn.Module, input_tensor: torch.Tensor,
                        pathologies: List[str],
                        passes: int = None) -> UncertaintyResult:
    passes = passes or config.MC_DROPOUT_PASSES
    outputs = []
    for _ in range(passes):
        out = model(input_tensor)  # (1, num_pathologies), already ~probabilities
        outputs.append(out.squeeze(0).cpu().numpy())

    stacked = np.stack(outputs, axis=0)  # (passes, num_pathologies)
    stacked = np.clip(stacked, 0.0, 1.0)

    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    entropy_per_label = _binary_entropy(mean)
    predictive_entropy = float(entropy_per_label.mean())

    return UncertaintyResult(
        mean_probs={p: float(mean[i]) for i, p in enumerate(pathologies)},
        std_probs={p: float(std[i]) for i, p in enumerate(pathologies)},
        predictive_entropy=predictive_entropy,
        high_uncertainty=predictive_entropy >= config.UNCERTAINTY_HIGH_THRESHOLD,
    )
