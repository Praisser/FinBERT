"""The evaluation must tell a stock with nothing to learn from one with a real signal."""

import pandas as pd
import pytest
import torch

from stockpred import evaluate, experiment, explain, features, pipeline, train
from stockpred.config import US, WARMUP_ROWS
from stockpred.models import MODELS
from tests.synthetic import prices_and_news


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Small settings, so that the whole pipeline runs in seconds."""
    monkeypatch.setattr(pipeline, "SEARCH_SPACE", {"LSTM": {"hidden": [16], "layers": [1]}, "Transformer": {"d_model": [16], "layers": [1]}})
    monkeypatch.setattr(experiment, "SEARCH_SPACE", pipeline.SEARCH_SPACE)
    monkeypatch.setattr(train, "SEEDS", [1, 2])
    monkeypatch.setattr(train, "EPOCHS", 15)
    monkeypatch.setattr(train, "PATIENCE", 4)
    monkeypatch.setattr(explain, "SHAP_SAMPLES", 20)


def stock(signal: float, days: int = 600, seed: int = 0) -> pd.DataFrame:
    """A synthetic stock with `days` days left after the indicator warm-up."""
    prices, news = prices_and_news(signal, days + WARMUP_ROWS, seed)
    return features.build_dataset(prices, features.daily_sentiment(news, prices.index, US))


def test_random_walk_shows_no_skill():
    results = pipeline.model_results(stock(signal=0))
    comparison = pd.DataFrame(results.comparison)
    assert not evaluate.beats_naive(comparison).any()
    assert comparison["R2"].min() > 0.8  # although R² on price looks impressive
    assert comparison["R2_return"].max() < 0.05


def test_planted_signal_is_found_and_credited_to_sentiment():
    results = pipeline.model_results(stock(signal=0.02))
    comparison = pd.DataFrame(results.comparison).set_index(["features", "model"])
    clear = evaluate.beats_naive(comparison.reset_index()).set_axis(comparison.index)
    assert clear["with sentiment"].all()
    assert not clear["without sentiment"].any()
    for effect in results.sentiment_effect.values():
        assert effect["change"] < 0 and effect["p_value"] < 0.05
    # SHAP explains the same averaged forecast, so it must also point at sentiment
    for values in results.shap.values():
        assert values.abs().mean().idxmax() == "sentiment"


def test_every_model_is_judged_on_the_same_days():
    results = pipeline.model_results(stock(signal=0, days=300))
    rows = pd.DataFrame(results.comparison)
    assert list(rows["model"]) == ["Naive", "Ridge", *MODELS, "Ridge", *MODELS]
    assert list(results.predictions.columns) == ["actual", *MODELS, "Naive"]
    assert evaluate.rmse(results.predictions["actual"], results.predictions["LSTM"]) == pytest.approx(
        rows.query("model == 'LSTM' and features == 'with sentiment'")["RMSE"].item()
    )


def test_ensemble_is_the_average_of_its_members():
    members = [MODELS["LSTM"](3, 30, hidden=4, layers=1).eval() for _ in range(3)]
    x = torch.randn(5, 30, 3)
    expected = sum(member(x) for member in members) / 3
    assert torch.allclose(train.Ensemble(members)(x), expected, atol=1e-6)


def test_experiment_reports_the_planted_signal():
    folds = {name: [experiment.run_fold(data, n) for n in (0, 4)] for name, data in
             {"UP": stock(0.02, seed=1), "DOWN": stock(0.02, seed=2)}.items()}
    results, predictions = experiment.results_table(folds), experiment.predictions_table(folds)
    assert not predictions.duplicated(["ticker", "date"]).any()
    effect = experiment.paired(predictions, "LSTM with sentiment", "LSTM without sentiment")
    assert effect["better"] == 2 and effect["joint_p"] < 0.05
    text = experiment.summary(results, predictions)
    assert "Clearly lower error over all stocks together: Ridge, LSTM, Transformer." in text
