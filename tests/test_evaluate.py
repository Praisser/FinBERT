"""Metrics, significance tests and the splits they are measured on."""

import numpy as np
import pandas as pd
import pytest

from stockpred import evaluate
from stockpred.config import FOLDS, MARKET_FEATURES, TARGET, WINDOW
from stockpred.dataset import count_samples, final_split, prepare, walk_forward_splits

PREVIOUS = np.array([100.0, 102.0, 101.0, 105.0])
ACTUAL = np.array([102.0, 101.0, 105.0, 104.0])


def test_naive_forecast_has_no_skill():
    metrics = evaluate.regression_metrics(ACTUAL, PREVIOUS, PREVIOUS)
    assert metrics["Skill"] == 0
    assert metrics["Direction"] is None


def test_perfect_forecast_has_full_skill():
    metrics = evaluate.regression_metrics(ACTUAL, ACTUAL, PREVIOUS)
    assert (metrics["RMSE"], metrics["Skill"], metrics["Direction"], metrics["R2_return"]) == (0, 1, 1, 1)


def test_high_price_r2_needs_no_skill():
    close = 100 * np.exp(np.random.default_rng(0).normal(0, 0.01, 500).cumsum())
    metrics = evaluate.regression_metrics(close[1:], close[:-1], close[:-1])
    assert metrics["R2"] > 0.9
    assert metrics["R2_return"] <= 0


def test_up_rate_ignores_unchanged_days():
    assert evaluate.up_rate(np.array([2.0, 1.0, 1.0]), np.array([1.0, 2.0, 1.0])) == 0.5


def test_diebold_mariano_matches_a_t_test_on_the_differences():
    from scipy import stats

    d = np.random.default_rng(1).normal(0.1, 1, 200)
    assert evaluate.diebold_mariano(d) == pytest.approx(stats.ttest_1samp(d, 0).pvalue, rel=0.05)
    assert evaluate.diebold_mariano(np.zeros(50)) == 1


def test_diebold_mariano_false_alarm_rate():
    rng = np.random.default_rng(2)
    alarms = np.mean([evaluate.diebold_mariano(rng.normal(size=150)) < 0.05 for _ in range(2000)])
    assert 0.035 < alarms < 0.065


def test_holm():
    assert evaluate.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_pair_is_negative_when_the_first_is_better():
    assert evaluate.compare_pair(ACTUAL, ACTUAL + 1, ACTUAL + 2)["change"] == pytest.approx(-0.5)


def test_final_split_takes_the_most_recent_samples():
    assert final_split(1000) == (700, 850, 1000)


def test_walk_forward_blocks_are_consecutive_and_reach_the_end():
    splits = walk_forward_splits(1200)
    assert len(splits) == FOLDS
    assert splits[0][1] == 600
    assert splits[-1][2] == 1200
    for (_, _, end), (_, start, _) in zip(splits, splits[1:]):
        assert start == end
    assert all(train_end < test_start < test_end for train_end, test_start, test_end in splits)


def test_a_fold_sees_nothing_after_its_test_block():
    rng = np.random.default_rng(3)
    data = pd.DataFrame(rng.normal(size=(400, len(MARKET_FEATURES))), columns=MARKET_FEATURES)
    data[TARGET] = rng.normal(size=400)
    data.loc[399, TARGET] = np.nan
    split = walk_forward_splits(count_samples(data))[1]
    fold = prepare(data, MARKET_FEATURES, split)

    changed = data.copy()
    changed.iloc[fold.test_rows[0] + 1 :] *= 50  # everything after the first test day's features
    again = prepare(changed, MARKET_FEATURES, split)
    for part in ["X_train", "y_train", "X_val", "y_val"]:
        assert np.array_equal(getattr(fold, part), getattr(again, part))
    assert np.array_equal(fold.X_test[0], again.X_test[0])
    assert len(fold.X_train) + len(fold.X_val) == fold.test_rows[0] - (WINDOW - 1)


@pytest.mark.parametrize(
    ("skill", "p_value", "headline"),
    [(-0.01, 0.001, "Not beaten"), (0.01, 0.6, "Not clearly beaten"), (0.05, 0.001, "Beaten")],
)
def test_verdict_wording_follows_the_result(skill, p_value, headline):
    comparison = pd.DataFrame([
        {"model": "Naive", "features": "none", "Skill": 0.0, "p_value": None},
        {"model": "LSTM", "features": "with sentiment", "Skill": skill, "p_value": p_value},
        {"model": "Ridge", "features": "with sentiment", "Skill": -0.02, "p_value": 0.5},
    ])
    title, text = evaluate.verdict(comparison)
    assert title == headline
    assert ("LSTM" in text) == (skill > 0)
    assert "Ridge" not in text
