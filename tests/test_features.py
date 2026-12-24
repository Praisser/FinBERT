"""Technical indicators, and which trading session each headline counts toward."""

import numpy as np
import pandas as pd
import pytest

from stockpred import features
from stockpred.config import INDIA, MARKET_FEATURES, SENTIMENT_FEATURES, US, WARMUP_ROWS
from stockpred.features import daily_sentiment
from tests.synthetic import prices_and_news

# Mon 2 to Fri 13 Nov 2026, with Wed 11 Nov removed to act as an exchange holiday
SESSIONS = pd.bdate_range("2026-11-02", "2026-11-13").drop(pd.Timestamp("2026-11-11"))


def session_of(moment: str, exchange) -> str | None:
    """The session that a headline published at `moment` (exchange time) counts toward."""
    published = pd.Timestamp(moment, tz=exchange.timezone).tz_convert("UTC")
    news = pd.DataFrame({"published": [published], "positive": [0.9], "negative": [0.1]})
    daily = daily_sentiment(news, SESSIONS, exchange)
    hit = daily[daily != 0]
    assert len(hit) <= 1
    return f"{hit.index[0]:%a %d}" if len(hit) else None


@pytest.mark.parametrize(
    ("exchange", "moment", "session"),
    [
        (US, "2026-11-03 09:00", "Tue 03"),
        (US, "2026-11-03 15:59", "Tue 03"),  # just before the close
        (US, "2026-11-03 16:00", "Wed 04"),  # at the close
        (US, "2026-11-03 23:59", "Wed 04"),
        (US, "2026-11-06 17:00", "Mon 09"),  # Friday evening
        (US, "2026-11-07 12:00", "Mon 09"),  # weekend
        (US, "2026-11-11 10:00", "Thu 12"),  # holiday
        (US, "2026-11-10 18:00", "Thu 12"),  # evening before a holiday
        (INDIA, "2026-11-03 09:00", "Tue 03"),
        (INDIA, "2026-11-03 15:29", "Tue 03"),
        (INDIA, "2026-11-03 15:30", "Wed 04"),
        (INDIA, "2026-11-03 16:00", "Wed 04"),  # used to count as Tuesday
        (INDIA, "2026-11-03 20:00", "Wed 04"),
        (INDIA, "2026-11-03 23:59", "Wed 04"),
        (INDIA, "2026-11-07 12:00", "Mon 09"),
        (INDIA, "2026-11-11 10:00", "Thu 12"),
    ],
)
def test_headline_counts_toward_the_first_session_closing_after_it(exchange, moment, session):
    assert session_of(moment, exchange) == session


def test_news_after_the_last_close_reaches_no_session():
    assert session_of("2026-11-13 16:00", US) is None


def test_daily_sentiment_is_the_mean_of_the_days_headlines():
    news = pd.DataFrame(
        {
            "published": pd.to_datetime(["2026-11-03 15:00", "2026-11-03 16:00"], utc=True),
            "positive": [0.8, 0.1],
            "negative": [0.2, 0.5],
        }
    )
    daily = daily_sentiment(news, SESSIONS, US)
    assert daily.loc["2026-11-03"] == pytest.approx((0.6 - 0.4) / 2)
    assert daily.drop(pd.Timestamp("2026-11-03")).eq(0).all()


@pytest.mark.parametrize(
    ("stamp", "exchange", "session"),
    [
        ("2025-10-30 07:00", US, "2025-10-31"),     # Apple's results of 30 Oct 2025, released after the close
        ("2025-10-30 07:00", INDIA, "2025-10-31"),
        ("2025-10-30 07:01", US, "2025-10-30"),     # a real time
        ("2025-12-10 08:00", US, "2025-12-11"),     # midnight Pacific in winter
        ("2025-11-01 07:00", US, "2025-11-03"),     # Saturday; the clocks change on Sunday
        ("2025-10-31 07:00", US, "2025-11-03"),     # Friday
    ],
)
def test_headline_without_a_time_counts_from_the_end_of_its_day(stamp, exchange, session):
    news = pd.DataFrame({"published": [pd.Timestamp(stamp, tz="UTC")], "positive": [0.9], "negative": [0.1]})
    daily = daily_sentiment(news, pd.bdate_range("2025-10-27", "2025-12-31"), exchange)
    assert list(daily[daily != 0].index) == [pd.Timestamp(session)]


def test_stock_without_headlines_is_neutral():
    news = pd.DataFrame({"published": pd.to_datetime([], utc=True), "positive": [], "negative": []})
    assert daily_sentiment(news, SESSIONS, US).eq(0).all()


def test_indicators_against_hand_calculation():
    close = pd.Series([10.0, 11, 12, 11, 13], index=pd.bdate_range("2026-01-05", periods=5))
    # Wilder's smoothing with period 2. Changes: up 1, up 1, down 1, up 2
    gain = (((1 + 1) / 2 + 0) / 2 + 2) / 2
    loss = (((0 + 0) / 2 + 1) / 2 + 0) / 2
    assert features.rsi(close, 2).iloc[-1] == pytest.approx(100 - 100 / (1 + gain / loss))

    prices, _ = prices_and_news(days=300)
    indicators, close = features.technical_indicators(prices), prices["Close"]
    assert indicators["return"].iloc[-1] == pytest.approx(np.log(close.iloc[-1] / close.iloc[-2]))
    assert indicators["close_vs_sma"].iloc[-1] == pytest.approx(close.iloc[-1] / close.iloc[-20:].mean() - 1)
    assert indicators["volume_ratio"].iloc[-1] == pytest.approx(prices["Volume"].iloc[-1] / prices["Volume"].iloc[-20:].mean())
    assert indicators["rsi"].dropna().between(0, 100).all()


@pytest.mark.parametrize("cut", [150, 299, 420])
def test_features_never_use_later_data(cut):
    """Features up to day T must stay identical when everything after day T is removed."""
    prices, news = prices_and_news(days=450)
    day = prices.index[cut]
    known = news[news["published"] < (day + pd.Timedelta(hours=16)).tz_localize(US.timezone)]

    columns = MARKET_FEATURES + SENTIMENT_FEATURES
    full = features.build_dataset(prices, daily_sentiment(news, prices.index, US)).loc[:day, columns]
    past = prices.loc[:day]
    cut_off = features.build_dataset(past, daily_sentiment(known, past.index, US))[columns]
    pd.testing.assert_frame_equal(full, cut_off, check_exact=True)
    assert len(full) == cut + 1 - WARMUP_ROWS


def test_target_is_the_next_days_return():
    prices, news = prices_and_news(days=200)
    data = features.build_dataset(prices, daily_sentiment(news, prices.index, US))
    close = prices["Close"]
    assert data["target"].iloc[0] == pytest.approx(np.log(close.iloc[WARMUP_ROWS + 1] / close.iloc[WARMUP_ROWS]))
    assert np.isnan(data["target"].iloc[-1])


def test_macd_has_settled_after_the_warm_up():
    """Starting the price history 200 days later must not change MACD once the warm-up is over."""
    prices, _ = prices_and_news(days=500)
    full, late = (features.technical_indicators(p)["macd"] for p in (prices, prices.iloc[200:]))
    difference = (full - late).abs() / full.abs().mean()
    assert difference.iloc[200 + WARMUP_ROWS :].max() < 0.05  # it is about 0.3 after 26 rows
