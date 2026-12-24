"""Turn the daily dataset into scaled sliding windows with a chronological split."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import FOLDS, MIN_TEST_DAYS, TARGET, TEST_FRACTION, VAL_FRACTION, WALK_FORWARD_FRACTION, WARMUP_ROWS, WINDOW


@dataclass
class SequenceData:
    """Model-ready arrays. X has shape (samples, WINDOW, features); y is the scaled target."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_latest: np.ndarray    # the most recent window, used for the next-day forecast
    test_rows: np.ndarray   # dataset row of the last day in each test window
    x_mean: np.ndarray      # scaling of the features, fitted on the training rows
    x_std: np.ndarray
    y_mean: float
    y_std: float

    def to_return(self, y_scaled: np.ndarray) -> np.ndarray:
        """Undo target scaling: model output -> log return."""
        return y_scaled * self.y_std + self.y_mean


def final_split(n: int) -> tuple[int, int, int]:
    """Where training, validation and test end, for n samples in time order. The test period is the most recent."""
    n_test, n_val = int(n * TEST_FRACTION), int(n * VAL_FRACTION)
    return n - n_val - n_test, n - n_test, n


def walk_forward_splits(n: int) -> list[tuple[int, int, int]]:
    """Splits for walk-forward validation: FOLDS consecutive test blocks that together cover the
    last WALK_FORWARD_FRACTION of the samples. Each block is predicted from everything before it."""
    edges = np.linspace(n * (1 - WALK_FORWARD_FRACTION), n, FOLDS + 1).round().astype(int).tolist()
    return [(start - int(start * VAL_FRACTION), start, end) for start, end in zip(edges, edges[1:])]


def require_enough_days(trading_days: int, splits=None) -> None:
    """Stop with a clear message if a test period would be too short to mean anything.

    `trading_days` counts days with prices, before the warm-up rows are left out. `splits`
    turns a number of samples into (train end, validation end, test end) tuples.
    """
    splits = splits or (lambda n: [final_split(n)])
    samples = max(trading_days - WARMUP_ROWS - WINDOW, 0)
    shortest = min(end - start for _, start, end in splits(samples))
    if shortest < MIN_TEST_DAYS:
        raise ValueError(
            f"Not enough history: {trading_days} trading days leave a test period of {shortest} days, "
            f"and at least {MIN_TEST_DAYS} are needed. Choose a longer date range."
        )


def count_samples(data: pd.DataFrame) -> int:
    """Number of input windows whose next-day return is known."""
    return int(data[TARGET].iloc[WINDOW - 1 :].notna().sum())


def prepare(data: pd.DataFrame, features: list[str], split: tuple[int, int, int] | None = None) -> SequenceData:
    """`split` gives the sample numbers where training, validation and test end; by default the final split."""
    X = data[features].to_numpy(np.float64)
    y = data[TARGET].to_numpy(np.float64)

    window_ends = np.arange(WINDOW - 1, len(data))
    labelled = window_ends[~np.isnan(y[window_ends])]
    train, val, test, _ = np.split(labelled, split or final_split(len(labelled)))

    # Fit scalers on training rows only, so nothing leaks from the future.
    scaler = StandardScaler().fit(X[: train[-1] + 1])
    y_mean, y_std = y[train].mean(), y[train].std()
    y_scaled = ((y - y_mean) / y_std).astype(np.float32)

    windows = np.lib.stride_tricks.sliding_window_view(scaler.transform(X).astype(np.float32), WINDOW, axis=0)
    windows = windows.transpose(0, 2, 1)  # (n, features, window) -> (n, window, features)

    def take(ends: np.ndarray) -> np.ndarray:
        return windows[ends - WINDOW + 1]

    return SequenceData(
        X_train=take(train), y_train=y_scaled[train],
        X_val=take(val), y_val=y_scaled[val],
        X_test=take(test), y_test=y_scaled[test],
        X_latest=take(window_ends[-1:]),
        test_rows=test,
        x_mean=scaler.mean_, x_std=scaler.scale_,
        y_mean=float(y_mean), y_std=float(y_std),
    )
