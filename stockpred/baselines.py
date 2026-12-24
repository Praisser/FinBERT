"""Simple forecasts that the deep models must beat to be worth using.

The naive baseline (tomorrow's close equals today's) needs no code of its own: it is a
predicted return of zero.
"""

import numpy as np
from sklearn.linear_model import Ridge

from .config import RIDGE_ALPHAS
from .dataset import SequenceData


def tune_ridge(data: SequenceData) -> tuple[Ridge, dict, list[dict]]:
    """Linear regression on the same windows as the deep models. Like them, its setting
    (the penalty alpha) is the one with the lowest validation loss.

    Returns the model, its parameters and every setting tried.
    """
    trials, best = [], None
    for alpha in RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(flatten(data.X_train), data.y_train)
        val_loss = float(np.mean((model.predict(flatten(data.X_val)) - data.y_val) ** 2))
        trials.append({"params": {"alpha": alpha}, "val_loss": val_loss})
        if best is None or val_loss < best[1]:
            best = (model, val_loss, {"alpha": alpha})

    model, _, params = best
    for trial in trials:
        trial["selected"] = trial["params"] == params
    return model, params, trials


def flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)
