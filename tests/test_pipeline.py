"""The whole run with a fake Yahoo Finance and Google News: outputs, saved models, dates and limits."""

import json
import sqlite3
from datetime import date

import pandas as pd
import pytest

from stockpred import collect, db, pipeline, saved
from stockpred.config import MARKET_FEATURES
from stockpred.dataset import require_enough_days, walk_forward_splits

START, END = date(2022, 1, 3), date(2024, 2, 20)


def test_run_saves_everything_and_the_forecast_can_be_reproduced(market):
    out = pipeline.run("test", start=START, end=END)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["as_of"] == market.loc[: str(END)].index[-1].strftime("%Y-%m-%d")

    # the saved weights, scaling and dataset give the same forecast again
    assert saved.reproduce_forecast("TEST") == pytest.approx(summary["forecast"], rel=1e-6)
    settings = json.loads((out / "models.json").read_text())
    assert settings["features"] == [*MARKET_FEATURES, "sentiment"]
    assert {"git_commit", "seeds", "params", "x_mean", "x_std", "y_mean", "y_std"} <= settings.keys()

    # the report's Fig. 4.2: technical features and model results are in the database
    with sqlite3.connect(db.DB_PATH) as conn:
        stored = pd.read_sql("SELECT * FROM features WHERE ticker = 'TEST' ORDER BY date", conn)
        results = pd.read_sql("SELECT * FROM model_results WHERE ticker = 'TEST'", conn)
    conn.close()
    dataset = pd.read_csv(out / "dataset.csv")
    assert stored["rsi"].tolist() == pytest.approx(dataset["rsi"].tolist())
    assert len(results) == len(summary["comparison"]) == 7
    lstm = results[(results["model"] == "LSTM") & (results["features"] == "with sentiment")].iloc[0]
    assert lstm["forecast"] == pytest.approx(summary["forecast"]["LSTM"])
    assert results["forecast"].notna().sum() == 2


def test_date_range_is_respected(market):
    prices, _, _ = pipeline.collect_data("TEST", start=date(2022, 2, 1), end=date(2024, 1, 31))
    assert (prices.index[0].date(), prices.index[-1].date()) == (date(2022, 2, 1), date(2024, 1, 31))


def test_start_after_end_is_an_error(market):
    with pytest.raises(ValueError, match="before the end date"):
        pipeline.collect_data("TEST", start=END, end=START)


def test_short_history_stops_before_collecting_news(market, monkeypatch):
    def no_news(*args, **kwargs):
        raise AssertionError("news must not be collected")

    monkeypatch.setattr(collect, "fetch_news", no_news)
    with pytest.raises(ValueError, match="Not enough history: 45 trading days"):
        pipeline.collect_data("TEST", start=START, end=date(2022, 3, 4))


@pytest.mark.parametrize(("days", "enough"), [(45, False), (489, False), (490, True), (1200, True)])
def test_minimum_history(days, enough):
    if enough:
        require_enough_days(days)
    else:
        with pytest.raises(ValueError, match="at least 60 are needed"):
            require_enough_days(days)


def test_walk_forward_needs_more_history_than_a_single_run():
    with pytest.raises(ValueError, match="Not enough history"):
        require_enough_days(600, walk_forward_splits)
    require_enough_days(1230, walk_forward_splits)
