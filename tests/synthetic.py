"""Synthetic stocks for tests."""

import numpy as np
import pandas as pd

from stockpred.config import US


def prices_and_news(signal: float = 0, days: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each day's return is random, plus `signal` times the previous day's news sentiment.
    With signal 0 the price is a pure random walk."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2022-01-03", periods=days, name="date")
    sentiment = rng.uniform(-1, 1, days)
    returns = rng.normal(0, 0.01, days)
    returns[1:] += signal * sentiment[:-1]
    close = 100 * np.exp(returns.cumsum())
    prices = pd.DataFrame(
        {"Open": close * np.exp(rng.normal(0, 0.003, days)), "High": close * 1.01, "Low": close * 0.99, "Close": close,
         "Volume": rng.uniform(1e6, 2e6, days)}, index=index,
    )
    news = pd.DataFrame({
        "published": (index + pd.Timedelta(hours=12)).tz_localize(US.timezone).tz_convert("UTC"),
        "headline": [f"Headline {i}" for i in range(days)],
        "positive": (1 + sentiment) / 2, "negative": (1 - sentiment) / 2, "neutral": 0.0, "label": "neutral",
    })
    return prices, news
