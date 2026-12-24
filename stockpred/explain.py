"""SHAP explanations for the sequence models."""

import numpy as np
import shap
import torch

from .config import SEED, SHAP_BACKGROUND, SHAP_SAMPLES
from .train import Ensemble


def feature_contributions(model: Ensemble, background: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """SHAP value of each feature for each sample, shape (samples, features).

    Each input is a window of days, so SHAP gives one value per (day, feature);
    these are summed over the window to get a single value per feature.

    The model averages several networks. SHAP values are additive, so the average of the
    networks' values explains the averaged forecast.
    """
    rng = np.random.default_rng(SEED)
    baseline = background[rng.choice(len(background), min(SHAP_BACKGROUND, len(background)), replace=False)]

    total = np.zeros((len(samples), samples.shape[2]))
    for i, member in enumerate(model.members):
        explainer = shap.GradientExplainer(member.eval(), torch.from_numpy(baseline))
        values = np.asarray(explainer.shap_values(torch.from_numpy(samples), nsamples=SHAP_SAMPLES // len(model.members), rseed=SEED + i))
        total += values.reshape(samples.shape).sum(axis=1)
    return total / len(model.members)
