"""Model evaluation: error metrics, skill against the naive baseline, and significance tests.

The naive baseline predicts that tomorrow's close equals today's. R² on price is close to 1
even for that forecast, because prices move little from one day to the next. The skill
score and R² on returns show whether a model adds anything.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import SIGNIFICANCE

NAIVE = "Naive"


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def regression_metrics(actual: np.ndarray, predicted: np.ndarray, previous: np.ndarray) -> dict[str, float | None]:
    """Errors of predicted closes. `previous` is the close of the day before each prediction."""
    actual_return, predicted_return = np.log(actual / previous), np.log(predicted / previous)
    moved = actual_return != 0
    has_direction = np.any(predicted_return != 0)  # the naive baseline predicts no direction
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": rmse(actual, predicted),
        "R2": float(r2_score(actual, predicted)),
        "R2_return": float(r2_score(actual_return, predicted_return)),
        "Direction": float(np.mean(np.sign(predicted_return[moved]) == np.sign(actual_return[moved]))) if has_direction else None,
        "Skill": 1 - rmse(actual, predicted) / rmse(actual, previous),
    }


def up_rate(actual: np.ndarray, previous: np.ndarray) -> float:
    """Directional accuracy of always predicting a rise."""
    moved = actual != previous
    return float(np.mean(actual[moved] > previous[moved]))


def diebold_mariano(loss_difference: np.ndarray) -> float:
    """Two-sided p-value of the Diebold-Mariano test for one-step forecasts, with the
    small-sample correction of Harvey, Leybourne and Newbold (1997).

    `loss_difference` is one forecast's squared error minus the other's, day by day. A small
    p-value means the two forecasts differ by more than chance explains.
    """
    d = np.asarray(loss_difference, dtype=float)
    n = len(d)
    if n < 2 or np.allclose(d, d[0]):
        return 1.0
    statistic = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)
    return float(2 * stats.t.sf(abs(statistic), df=n - 1))


def holm(p_values) -> np.ndarray:
    """Holm's correction: raises p-values to allow for having made several comparisons."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def compare(actual: np.ndarray, previous: np.ndarray, returns: dict[tuple[str, str], np.ndarray]) -> list[dict]:
    """One row of metrics per forecast, starting with the naive baseline.

    `returns` maps (model, features) to predicted log returns of shape (seeds, days). The
    metrics describe the average of the seeds, which is the forecast shown to the user.
    RMSE_seed_mean and RMSE_seed_std describe the seeds one by one. p_value compares the
    forecast's squared errors with those of the naive baseline.
    """
    rows = [{"model": NAIVE, "features": "none", **regression_metrics(actual, previous, previous),
             "RMSE_seed_mean": None, "RMSE_seed_std": None, "p_value": None}]
    for (model, features), by_seed in returns.items():
        predicted = to_price(previous, by_seed)
        seeds = [rmse(actual, previous * np.exp(one)) for one in by_seed]
        rows.append({
            "model": model, "features": features, **regression_metrics(actual, predicted, previous),
            "RMSE_seed_mean": float(np.mean(seeds)),
            "RMSE_seed_std": float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None,
            "p_value": diebold_mariano((actual - predicted) ** 2 - (actual - previous) ** 2),
        })
    return rows


def to_price(previous: np.ndarray, by_seed: np.ndarray) -> np.ndarray:
    """Predicted closes from the average of the seeds' predicted log returns."""
    return previous * np.exp(by_seed.mean(axis=0))


def compare_pair(actual: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """How much lower (negative) or higher (positive) the first forecast's RMSE is, as a
    share of the second's, and the p-value of that difference."""
    return {
        "change": rmse(actual, first) / rmse(actual, second) - 1,
        "p_value": diebold_mariano((actual - first) ** 2 - (actual - second) ** 2),
    }


def verdict(comparison: pd.DataFrame) -> tuple[str, str]:
    """Headline and explanation of whether any model beat the naive baseline."""
    models = comparison[comparison["model"] != NAIVE]
    clear = models[beats_naive(models)]
    best = models.loc[models["Skill"].idxmax()]
    name = f"{best['model']} {best['features']}"
    if best["Skill"] <= 0:
        return "Not beaten", "No model beat the naive baseline on this stock."
    if clear.empty:
        return "Not clearly beaten", (
            f"No model clearly beat the naive baseline on this stock. The closest, {name}, had an error "
            f"{best['Skill']:.1%} lower, which is within what chance explains."
        )
    names = ", ".join(f"{row.model} {row.features}" for row in clear.itertuples())
    return "Beaten", f"Better than the naive baseline by more than chance explains: {names}."


def beats_naive(comparison: pd.DataFrame) -> pd.Series:
    """Which forecasts are better than the naive baseline by more than chance explains."""
    models = comparison[comparison["model"] != NAIVE]
    clear = (models["Skill"] > 0) & (holm(models["p_value"]) < SIGNIFICANCE)
    return clear.reindex(comparison.index, fill_value=False)
