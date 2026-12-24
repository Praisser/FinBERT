"""Feature engineering: technical indicators, daily news sentiment and the merged dataset."""

import numpy as np
import pandas as pd

from .config import MARKET_FEATURES, NEWS_TIMEZONE, SENTIMENT_FEATURES, TARGET, WARMUP_ROWS, Exchange


def technical_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    close, volume = prices["Close"], prices["Volume"]
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26

    return pd.DataFrame(
        {
            "return": np.log(close).diff(),
            "intraday": np.log(close / prices["Open"]),
            "hl_range": (prices["High"] - prices["Low"]) / close,
            "volume_ratio": volume / volume.rolling(20).mean(),
            "rsi": rsi(close, 14),
            "macd": macd / close,
            "macd_signal": macd.ewm(span=9, adjust=False).mean() / close,
            "close_vs_sma": close / close.rolling(20).mean() - 1,
            "close_vs_ema": close / close.ewm(span=20, adjust=False).mean() - 1,
        },
        index=prices.index,
    )


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Relative Strength Index with Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def daily_sentiment(news: pd.DataFrame, trading_days: pd.DatetimeIndex, exchange: Exchange) -> pd.Series:
    """Average headline sentiment (positive - negative) per trading day; 0 on days without news.

    Each headline is assigned to the first trading session that closes after it
    was published, so a prediction made at a day's close never sees later news.
    """
    published = _latest_possible_time(news["published"]).dt.tz_convert(exchange.timezone).dt.tz_localize(None)
    day = published.dt.normalize()
    day += pd.to_timedelta((published.dt.time >= exchange.close).astype(int), unit="D")

    pos = trading_days.searchsorted(day)
    in_range = pos < len(trading_days)
    scored = pd.DataFrame(
        {
            "date": trading_days[pos[in_range]],
            "score": (news["positive"] - news["negative"])[in_range].to_numpy(),
        }
    )
    daily = scored.groupby("date")["score"].mean().reindex(trading_days, fill_value=0.0)
    return daily.astype(float).rename("sentiment")


def _latest_possible_time(published: pd.Series) -> pd.Series:
    """Move headlines that have a date but no time to the end of that day.

    Google News stamps most older headlines with exactly midnight Pacific time. Apple's results,
    released after the close, carry a stamp from before the open. Reading that as a real time
    would let a prediction use news from after the close it is made at.
    """
    local = published.dt.tz_convert(NEWS_TIMEZONE)
    return local.where(local != local.dt.normalize(), local + pd.DateOffset(days=1))


def build_dataset(prices: pd.DataFrame, sentiment: pd.Series) -> pd.DataFrame:
    """One row per trading day: OHLCV, indicators, sentiment and the next-day target.

    The last row has no target; it is the input for the next-day forecast. The first
    WARMUP_ROWS are left out, because the indicators have not settled there yet.
    """
    data = prices.join(technical_indicators(prices)).join(sentiment)
    features = MARKET_FEATURES + SENTIMENT_FEATURES
    data[features] = data[features].replace([np.inf, -np.inf], np.nan).ffill()
    data[TARGET] = data["return"].shift(-1)
    return data.iloc[WARMUP_ROWS:].dropna(subset=features)
