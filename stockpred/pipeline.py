"""End-to-end pipeline: collect -> features -> tune & train -> evaluate -> explain -> save.

Each stage is a function, so the notebook can run them one at a time.
Results for each ticker are written to artifacts/<TICKER>/:
    dataset.csv       merged market + indicator + sentiment dataset
    predictions.csv   actual vs predicted close over the test period, with the naive baseline
    shap_<model>.csv  per-feature SHAP values (test period + next-day forecast)
    summary.json      model comparison, tuning results and next-day forecast
    models.pt/.json   trained networks with their scaling and settings (see saved.py)
    figures/*.png     report charts
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import collect, db, explain, features, ingest, plots, saved
from .config import ARTIFACTS_DIR, FEATURE_SETS, HISTORY_YEARS, MAIN, REDUCED, SEARCH_SPACE
from .dataset import SequenceData, prepare, require_enough_days
from .evaluate import NAIVE, compare, compare_pair, to_price, up_rate
from .models import MODELS
from .train import Ensemble, fit_network, fit_ridge, predict

log = logging.getLogger(__name__)


@dataclass
class Results:
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)  # actual vs predicted close, test period
    comparison: list[dict] = field(default_factory=list)             # metrics per model and feature set, naive first
    sentiment_effect: dict[str, dict] = field(default_factory=dict)  # change in RMSE from adding sentiment, per model
    up_rate: float = 0.0                                             # share of test days on which the price rose
    tuning: list[dict] = field(default_factory=list)                 # every hyperparameter setting tried
    forecast: dict[str, float] = field(default_factory=dict)         # next-day close per model
    shap: dict[str, pd.DataFrame] = field(default_factory=dict)      # per-feature SHAP values per model
    networks: dict[str, Ensemble] = field(default_factory=dict)      # trained models behind the forecast
    params: dict[str, dict] = field(default_factory=dict)            # their tuned settings
    seq: SequenceData | None = None                                  # their input data and scaling


def collect_data(
    ticker: str, years: int = HISTORY_YEARS, news_query: str | None = None, start: date | None = None, end: date | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Update the database for this stock, then read back prices, scored headlines and the news query used.

    The period is start to end. By default it ends today and covers `years` years.
    """
    ticker = ticker.upper()
    end = min(end or date.today(), date.today())
    start = start or end - timedelta(days=round(365.25 * years))
    if start >= end:
        raise ValueError(f"The start date ({start}) must be before the end date ({end})")

    ingest.update_prices(ticker, start, end)
    prices = db.load_prices(ticker, start)
    require_enough_days(len(prices))  # before the slow part
    query = news_query or collect.default_news_query(ticker)
    ingest.update_news(ticker, query, start, end)
    return prices, db.load_news(ticker, query, start), query


def build_dataset(ticker: str, prices: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    if news.empty:
        log.warning("No headlines found; sentiment will be zero")
    return features.build_dataset(prices, features.daily_sentiment(news, prices.index, collect.exchange_for(ticker)))


def model_results(data: pd.DataFrame) -> Results:
    """Tune, train, evaluate and explain the models, with and without sentiment, next to
    the naive and ridge baselines on the same test days."""
    close = data["Close"].to_numpy()
    results = Results()
    returns, params = {}, {}  # by (model, feature set)

    for variant, cols in FEATURE_SETS.items():
        seq = prepare(data, cols)
        dates, actual, previous = data.index[seq.test_rows + 1], close[seq.test_rows + 1], close[seq.test_rows]

        for name in ["Ridge", *MODELS]:
            log.info("Tuning %s (%s)", name, variant)
            fit = fit_network(MODELS[name], seq, SEARCH_SPACE[name]) if name in MODELS else fit_ridge(seq)
            returns[name, variant], params[name, variant] = fit.test_returns, fit.params
            results.tuning += [{"model": name, "features": variant, **trial} for trial in fit.trials]

            if variant == MAIN and fit.model is not None:
                results.networks[name], results.params[name], results.seq = fit.model, fit.params, seq
                next_return = seq.to_return(predict(fit.model, seq.X_latest))[0]
                results.forecast[name] = float(close[-1] * np.exp(next_return))

                log.info("Explaining %s predictions with SHAP", name)
                samples = np.concatenate([seq.X_test, seq.X_latest])
                shap_pct = explain.feature_contributions(fit.model, seq.X_train, samples) * seq.y_std * 100
                index = pd.Index([*dates.strftime("%Y-%m-%d"), "forecast"], name="date")
                results.shap[name] = pd.DataFrame(shap_pct, index=index, columns=cols)

    predicted = {key: to_price(previous, by_seed) for key, by_seed in returns.items()}
    results.comparison = [{**row, "params": params.get((row["model"], row["features"]), {})} for row in compare(actual, previous, returns)]
    results.up_rate = up_rate(actual, previous)
    results.sentiment_effect = {
        name: compare_pair(actual, predicted[name, MAIN], predicted[name, REDUCED]) for name in ["Ridge", *MODELS]
    }
    results.predictions = pd.DataFrame(
        {"actual": actual, **{name: predicted[name, MAIN] for name in MODELS}, NAIVE: previous}, index=pd.Index(dates, name="date")
    )
    return results


def save_results(ticker: str, news_query: str, data: pd.DataFrame, results: Results) -> Path:
    ticker = ticker.upper()
    out = ARTIFACTS_DIR / ticker
    (out / "figures").mkdir(parents=True, exist_ok=True)

    data.to_csv(out / "dataset.csv")
    results.predictions.to_csv(out / "predictions.csv")
    for name, values in results.shap.items():
        values.to_csv(out / f"shap_{name}.csv")

    saved.save_models(out, results.networks, results.params, results.seq)
    db.save_features(ticker, data)
    db.save_model_results(ticker, pd.Timestamp.now(tz="UTC"), results.comparison, results.forecast, MAIN)

    missing, weeks = ingest.missing_weeks(ticker, news_query, data.index[0].date(), data.index[-1].date())
    summary = {
        "ticker": ticker,
        "news_query": news_query,
        "news_weeks": weeks,
        "news_weeks_missing": missing,
        "start": data.index[0].strftime("%Y-%m-%d"),
        "as_of": data.index[-1].strftime("%Y-%m-%d"),
        "last_close": float(data["Close"].iloc[-1]),
        "forecast": results.forecast,
        "comparison": results.comparison,
        "sentiment_effect": results.sentiment_effect,
        "up_rate": results.up_rate,
        "tuning": results.tuning,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    figures = {
        "prediction": plots.prediction_figure(results.predictions),
        "sentiment": plots.sentiment_figure(data),
        "comparison": plots.comparison_figure(pd.DataFrame(results.comparison)),
        **{f"shap_{name}": plots.shap_figure(values, name) for name, values in results.shap.items()},
    }
    for name, fig in figures.items():
        fig.savefig(out / "figures" / f"{name}.png", dpi=150)
    return out


def run(
    ticker: str, years: int = HISTORY_YEARS, news_query: str | None = None, start: date | None = None, end: date | None = None
) -> Path:
    prices, news, query = collect_data(ticker, years, news_query, start, end)
    log.info("Building features from %d trading days and %d headlines", len(prices), len(news))
    data = build_dataset(ticker, prices, news)
    results = model_results(data)
    out = save_results(ticker, query, data, results)
    log.info("Done. Results saved to %s", out)
    return out
