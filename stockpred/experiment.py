"""Do the models have skill? Walk-forward validation over several stocks.

    python -m stockpred.experiment                 all stocks in EXPERIMENT_TICKERS
    python -m stockpred.experiment AAPL TCS.NS     only these

The dashboard's run judges one stock on one test period. This judges several stocks on
FOLDS consecutive test blocks each. Within a fold, tuning uses only that fold's validation
data. Results are written to artifacts/experiment/:
    results.csv      metrics per stock, fold and model ("all" is the folds joined together)
    predictions.csv  every prediction, from which the results can be recalculated
    summary.md       the answers to the project's questions
"""

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    ARTIFACTS_DIR,
    EXPERIMENT_TICKERS,
    EXPERIMENT_WORKERS,
    FEATURE_SETS,
    FOLDS,
    HISTORY_YEARS,
    MAIN,
    REDUCED,
    SEARCH_SPACE,
    SEEDS,
    SIGNIFICANCE,
)
from .dataset import count_samples, prepare, require_enough_days, walk_forward_splits
from .evaluate import NAIVE, compare, compare_pair, diebold_mariano, holm, to_price
from .models import MODELS
from .train import fit_network, fit_ridge

log = logging.getLogger(__name__)

NAMES = ["Ridge", *MODELS]


@dataclass
class Fold:
    """Test-block predictions of every model for one stock."""

    dates: pd.DatetimeIndex
    actual: np.ndarray
    previous: np.ndarray
    returns: dict[tuple[str, str], np.ndarray]  # (model, features) -> predicted log returns, shape (seeds, days)


def run_fold(data: pd.DataFrame, number: int) -> Fold:
    close = data["Close"].to_numpy()
    split = walk_forward_splits(count_samples(data))[number]
    returns = {}
    for variant, cols in FEATURE_SETS.items():
        seq = prepare(data, cols, split)
        for name in NAMES:
            fit = fit_network(MODELS[name], seq, SEARCH_SPACE[name]) if name in MODELS else fit_ridge(seq)
            returns[name, variant] = fit.test_returns
    rows = seq.test_rows
    return Fold(data.index[rows + 1], close[rows + 1], close[rows], returns)


def join(folds: list[Fold]) -> Fold:
    return Fold(
        folds[0].dates.append([fold.dates for fold in folds[1:]]),
        np.concatenate([fold.actual for fold in folds]),
        np.concatenate([fold.previous for fold in folds]),
        {key: np.concatenate([fold.returns[key] for fold in folds], axis=1) for key in folds[0].returns},
    )


def run_all(datasets: dict[str, pd.DataFrame], workers: int) -> dict[str, list[Fold]]:
    """Run every fold of every stock, several at a time. Each process uses one CPU thread,
    which is the most efficient choice for networks this small."""
    folds = {ticker: [None] * FOLDS for ticker in datasets}
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        jobs = {pool.submit(run_fold, data, n): (ticker, n) for ticker, data in datasets.items() for n in range(FOLDS)}
        for done, job in enumerate(as_completed(jobs), 1):
            ticker, n = jobs[job]
            folds[ticker][n] = job.result()
            log.info("%s fold %d finished (%d of %d)", ticker, n + 1, done, len(jobs))
    return folds


def results_table(folds: dict[str, list[Fold]]) -> pd.DataFrame:
    rows = []
    for ticker, parts in folds.items():
        for label, fold in [*enumerate(parts, 1), ("all", join(parts))]:
            about = {"ticker": ticker, "fold": label, "days": len(fold.dates), "from": fold.dates[0].date(), "to": fold.dates[-1].date()}
            rows += [{**about, **row} for row in compare(fold.actual, fold.previous, fold.returns)]
    return pd.DataFrame(rows)


def predictions_table(folds: dict[str, list[Fold]]) -> pd.DataFrame:
    tables = []
    for ticker, parts in folds.items():
        for n, fold in enumerate(parts, 1):
            prices = {f"{name} {variant}": to_price(fold.previous, r) for (name, variant), r in fold.returns.items()}
            tables.append(pd.DataFrame({"ticker": ticker, "fold": n, "date": fold.dates, "actual": fold.actual, NAIVE: fold.previous, **prices}))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- summary
def paired(predictions: pd.DataFrame, first: str, second: str) -> dict:
    """Compare two forecasts on every stock, and on all stocks together.

    For the joint test, each stock's squared errors are scaled by its naive error and
    averaged over the stocks for each date. That gives one series, so stocks that move
    together are not counted as independent evidence.
    """
    changes, p_values, scaled = [], [], []
    for _, stock in predictions.groupby("ticker", sort=False):
        actual = stock["actual"].to_numpy()
        result = compare_pair(actual, stock[first].to_numpy(), stock[second].to_numpy())
        changes.append(result["change"])
        p_values.append(result["p_value"])
        difference = (stock["actual"] - stock[first]) ** 2 - (stock["actual"] - stock[second]) ** 2
        scaled.append(pd.Series((difference / ((stock["actual"] - stock[NAIVE]) ** 2).mean()).to_numpy(), index=stock["date"]))
    changes, p_values = np.array(changes), np.array(p_values)
    together = pd.concat(scaled, axis=1).mean(axis=1)
    return {
        "stocks": len(changes), "better": int((changes < 0).sum()), "change": float(changes.mean()),
        "changes": changes, "p_values": p_values,
        "joint_change": float(together.mean()), "joint_p": diebold_mariano(together.to_numpy()),
    }


def _table(first_column: str, comparisons: dict[str, dict]) -> tuple[str, str]:
    """Markdown table of paired comparisons, and a one-line verdict on them."""
    adjusted = holm(np.concatenate([c["p_values"] for c in comparisons.values()]))
    joint = holm([c["joint_p"] for c in comparisons.values()])
    lines = [
        f"| {first_column} | Stocks with lower error | Clearly lower | Clearly higher | Average change in RMSE | All stocks together, p-value |",
        "|---|---|---|---|---|---|",
    ]
    start, better, worse = 0, [], []
    for (name, c), joint_p in zip(comparisons.items(), joint):
        clear = adjusted[start : start + c["stocks"]] < SIGNIFICANCE
        start += c["stocks"]
        lower, higher = int((clear & (c["changes"] < 0)).sum()), int((clear & (c["changes"] > 0)).sum())
        lines.append(f"| {name} | {c['better']} of {c['stocks']} | {lower} | {higher} | {c['change']:+.2%} | {"< 0.001" if joint_p < 0.001 else f"{joint_p:.3f}"} |")
        if joint_p < SIGNIFICANCE:
            (better if c["joint_change"] < 0 else worse).append(name)
    verdict = "No measurable difference over all stocks together."
    if better or worse:
        verdict = " ".join(
            f"Clearly {word} error over all stocks together: {', '.join(names)}." for word, names in [("lower", better), ("higher", worse)] if names
        )
    return "\n".join(lines), verdict


def summary(results: pd.DataFrame, predictions: pd.DataFrame) -> str:
    overall = results[results["fold"] == "all"]
    models = overall[overall["model"] != NAIVE]
    networks = models[models["model"].isin(MODELS)]
    noise = (networks["RMSE_seed_std"] / networks["RMSE_seed_mean"]).median()
    tickers = list(overall["ticker"].unique())

    naive_table, naive_verdict = _table("Model", {
        f"{name} {variant}": paired(predictions, f"{name} {variant}", NAIVE) for name in NAMES for variant in FEATURE_SETS
    })
    if not naive_verdict.startswith("Clearly lower"):
        naive_verdict = f"No. {naive_verdict}"
    sentiment_table, sentiment_verdict = _table("Model", {
        name: paired(predictions, f"{name} {MAIN}", f"{name} {REDUCED}") for name in NAMES
    })
    network_table, network_verdict = _table("Features", {
        variant: paired(predictions, f"LSTM {variant}", f"Transformer {variant}") for variant in FEATURE_SETS
    })

    detail = ["| Stock | Test days | Model | MAE | RMSE | RMSE per seed | R² | R² on returns | Direction | Skill |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in overall[(overall["features"] == MAIN) | (overall["model"] == NAIVE)].itertuples():
        spread = "" if pd.isna(row.RMSE_seed_std) else f"{row.RMSE_seed_mean:.3f} ± {row.RMSE_seed_std:.3f}"
        direction = "" if pd.isna(row.Direction) else f"{row.Direction:.1%}"
        detail.append(
            f"| {row.ticker} | {row.days} | {row.model} | {row.MAE:.3f} | {row.RMSE:.3f} | {spread} | {row.R2:.3f} | "
            f"{row.R2_return:+.3f} | {direction} | {row.Skill:+.2%} |"
        )
    rises = predictions.groupby("ticker", sort=False).apply(lambda s: (s["actual"] > s[NAIVE])[s["actual"] != s[NAIVE]].mean(), include_groups=False)
    always_up = ", ".join(f"{ticker} {share:.1%}" for ticker, share in rises.items())

    return f"""# Multi-stock experiment

Stocks: {", ".join(tickers)}. {FOLDS} walk-forward test blocks each, {overall["from"].min()} to {overall["to"].max()}.
Every network was tuned inside each block and trained from {len(SEEDS)} random seeds; the seeds' average is the forecast.
The naive baseline predicts that tomorrow's close equals today's.

"Clearly" means p < {SIGNIFICANCE} in a Diebold-Mariano test, after Holm's correction for making several
comparisons. A negative change is an improvement. For scale, changing only the random seed moves
a network's RMSE by about {noise:.2%}.

## Does any model beat the naive baseline?

**{naive_verdict}**

{naive_table}

## Does news sentiment help?

**{sentiment_verdict}** Each model is compared with itself trained without sentiment.

{sentiment_table}

## Is LSTM or Transformer better?

**{network_verdict}** LSTM compared with Transformer: a negative change favours the LSTM.

{network_table}

## Results per stock, with sentiment

Skill is the reduction in RMSE relative to the naive baseline: above 0 is better than naive. R² on price is
close to 1 even for the naive baseline, so it does not show skill. Always predicting a rise would get
the direction right on this share of days: {always_up}.

{chr(10).join(detail)}
"""


def run(tickers: list[str], years: int = HISTORY_YEARS, workers: int = EXPERIMENT_WORKERS) -> Path:
    from . import pipeline  # loads FinBERT and SHAP, which the worker processes do not need

    datasets = {}
    for ticker in tickers:
        prices, news, _ = pipeline.collect_data(ticker, years)
        require_enough_days(len(prices), walk_forward_splits)
        datasets[ticker.upper()] = pipeline.build_dataset(ticker, prices, news)

    log.info("Running %d folds for each of %d stocks, %d at a time", FOLDS, len(datasets), workers)
    started = time.time()
    folds = run_all(datasets, workers)
    log.info("Training took %.1f minutes", (time.time() - started) / 60)

    out = ARTIFACTS_DIR / "experiment"
    out.mkdir(parents=True, exist_ok=True)
    results, predictions = results_table(folds), predictions_table(folds)
    results.to_csv(out / "results.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "summary.md").write_text(summary(results, predictions), encoding="utf-8")
    log.info("Done. Results saved to %s", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="stockpred.experiment", description="Walk-forward validation over several stocks.")
    parser.add_argument("tickers", nargs="*", default=EXPERIMENT_TICKERS, help="Yahoo Finance tickers (default: the list in config.py)")
    parser.add_argument("--years", type=int, default=HISTORY_YEARS, help="years of history to use")
    parser.add_argument("--workers", type=int, default=EXPERIMENT_WORKERS, help="folds to run at the same time")
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("stockpred").setLevel(logging.INFO)
    log.setLevel(logging.INFO)  # this module is called __main__ when run as a command
    run(args.tickers, args.years, args.workers)
