"""Shared fixtures. Every test runs offline, on a temporary database, with a fake FinBERT."""

import pandas as pd
import pytest
import torch

from stockpred import collect, config, db, explain, pipeline, saved, sentiment, train
from tests.synthetic import prices_and_news

torch.set_num_threads(1)  # fastest for networks this small, and leaves the other cores free


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    def fake_finbert(headlines):
        row = {"positive": 0.6, "negative": 0.1, "neutral": 0.3, "label": "positive"}
        return pd.DataFrame([row] * len(headlines))

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "market.db")
    monkeypatch.setattr(collect.requests, "get", no_network)
    monkeypatch.setattr(collect.yf, "Ticker", no_network)
    monkeypatch.setattr(sentiment, "score_headlines", fake_finbert)


@pytest.fixture
def market(monkeypatch, tmp_path):
    """A synthetic stock behind the real pipeline, with small training settings."""
    prices, _ = prices_and_news(days=560)

    def fetch_prices(ticker, start, end, now=None):
        return prices.loc[str(start) : str(end)]

    monkeypatch.setattr(collect, "fetch_prices", fetch_prices)
    monkeypatch.setattr(collect, "_search", lambda q, retries=3: [("Wed, 05 Jul 2023 14:00:00 GMT", "Good news")])
    monkeypatch.setattr(collect, "company_name", lambda ticker: "Test")
    for module in (config, pipeline, saved):
        monkeypatch.setattr(module, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "SEARCH_SPACE", {"LSTM": {"hidden": [4], "layers": [1]}, "Transformer": {"d_model": [8], "layers": [1]}})
    monkeypatch.setattr(train, "SEEDS", [1, 2])
    monkeypatch.setattr(train, "EPOCHS", 2)
    monkeypatch.setattr(explain, "SHAP_SAMPLES", 4)
    return prices
