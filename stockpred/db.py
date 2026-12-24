"""SQLite storage for collected prices and FinBERT-scored headlines."""

import logging
import sqlite3
from contextlib import closing
from datetime import date, datetime

import pandas as pd

from .config import DB_PATH, MARKET_FEATURES, NEWS_TIMEZONE, SENTIMENT_FEATURES

log = logging.getLogger(__name__)

# The database is a cache of downloaded data, plus a copy of each run's results. When an existing
# table changes, raise this number: the old tables are then dropped and everything is collected again.
SCHEMA_VERSION = 2
FEATURE_COLUMNS = MARKET_FEATURES + SENTIMENT_FEATURES
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL,
    date   TEXT NOT NULL,               -- YYYY-MM-DD
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS news (
    ticker    TEXT NOT NULL,
    query     TEXT NOT NULL,            -- news search the headline came from
    published TEXT NOT NULL,            -- UTC, YYYY-MM-DD HH:MM:SS
    day       TEXT NOT NULL,            -- Pacific date of publication; the same headline can return on another day
    headline  TEXT NOT NULL,
    positive REAL, negative REAL, neutral REAL, label TEXT,
    PRIMARY KEY (ticker, query, headline, day)
);
CREATE TABLE IF NOT EXISTS news_weeks (  -- weeks already collected for each search
    ticker     TEXT NOT NULL,
    query      TEXT NOT NULL,
    week       TEXT NOT NULL,           -- first day of the week
    fetched_on TEXT NOT NULL,           -- when it was last collected
    PRIMARY KEY (ticker, query, week)
);
CREATE TABLE IF NOT EXISTS features (    -- technical indicators and daily sentiment of the last run
    ticker TEXT NOT NULL,
    date   TEXT NOT NULL,
    {", ".join(f'"{name}" REAL' for name in FEATURE_COLUMNS)},
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS model_results (  -- test metrics of every run
    ticker   TEXT NOT NULL,
    run_at   TEXT NOT NULL,             -- UTC, YYYY-MM-DD HH:MM:SS
    model    TEXT NOT NULL,
    features TEXT NOT NULL,             -- with sentiment, without sentiment, or none
    mae REAL, rmse REAL, r2 REAL, r2_return REAL, direction REAL, skill REAL,
    forecast REAL,                      -- next-day close, for the models shown on the dashboard
    PRIMARY KEY (ticker, run_at, model, features)
);
"""

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
NEWS_COLUMNS = ["published", "headline", "positive", "negative", "neutral", "label"]


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        old = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        if old:
            log.warning("The database layout has changed; all prices and headlines will be downloaded again")
        conn.executescript("".join(f"DROP TABLE {name};" for name in old) + f"PRAGMA user_version = {SCHEMA_VERSION};")
    conn.executescript(SCHEMA)
    return conn


def _utc_text(moment: date | datetime | pd.Timestamp) -> str:
    ts = pd.Timestamp(moment)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def publication_day(published: pd.Series) -> pd.Series:
    """Date by Google's clock (YYYY-MM-DD), which is the same whether or not Google gives the time."""
    return published.dt.tz_convert(NEWS_TIMEZONE).dt.strftime("%Y-%m-%d")


def save_prices(ticker: str, prices: pd.DataFrame) -> None:
    """Replace a stock's price history. Adjusted prices change after dividends and splits,
    so the whole history is rewritten rather than appended to."""
    rows = [
        (ticker, day.strftime("%Y-%m-%d"), *values)
        for day, values in zip(prices.index, prices[PRICE_COLUMNS].astype(float).itertuples(index=False))
    ]
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM prices WHERE ticker = ?", (ticker,))
        conn.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)", rows)


def load_prices(ticker: str, since: date) -> pd.DataFrame:
    sql = """SELECT date, open AS Open, high AS High, low AS Low, close AS Close, volume AS Volume
             FROM prices WHERE ticker = ? AND date >= ? ORDER BY date"""
    with closing(connect()) as conn:
        return pd.read_sql(sql, conn, params=(ticker, since.isoformat()), parse_dates=["date"], index_col="date")


def save_news(ticker: str, query: str, news: pd.DataFrame) -> None:
    """Add scored headlines; ones already stored are skipped."""
    days = publication_day(news["published"])
    news = news.assign(published=news["published"].map(_utc_text))
    rows = [(ticker, query, published, day, *rest) for day, (published, *rest) in zip(days, news[NEWS_COLUMNS].itertuples(index=False))]
    with closing(connect()) as conn, conn:
        conn.executemany("INSERT OR IGNORE INTO news VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def load_news(ticker: str, query: str, since: date | datetime | pd.Timestamp) -> pd.DataFrame:
    sql = f"""SELECT {', '.join(NEWS_COLUMNS)} FROM news
              WHERE ticker = ? AND query = ? AND published >= ? ORDER BY published"""
    with closing(connect()) as conn:
        news = pd.read_sql(sql, conn, params=(ticker, query, _utc_text(since)))
    news["published"] = pd.to_datetime(news["published"], utc=True)
    return news


def stored_headlines(ticker: str, query: str) -> set[tuple[str, str]]:
    """(headline, day of publication) of everything stored for this search."""
    with closing(connect()) as conn:
        return set(conn.execute("SELECT headline, day FROM news WHERE ticker = ? AND query = ?", (ticker, query)))


def news_weeks(ticker: str, query: str) -> dict[date, date]:
    """Weeks collected so far, with the date each was last collected."""
    with closing(connect()) as conn:
        rows = conn.execute("SELECT week, fetched_on FROM news_weeks WHERE ticker = ? AND query = ?", (ticker, query))
        return {date.fromisoformat(week): date.fromisoformat(fetched_on) for week, fetched_on in rows}


def save_news_weeks(ticker: str, query: str, weeks: list[date], fetched_on: date) -> None:
    rows = [(ticker, query, week.isoformat(), fetched_on.isoformat()) for week in weeks]
    with closing(connect()) as conn, conn:
        conn.executemany("INSERT OR REPLACE INTO news_weeks VALUES (?, ?, ?, ?)", rows)


def save_features(ticker: str, data: pd.DataFrame) -> None:
    """Replace a stock's technical indicators and daily sentiment."""
    rows = [(ticker, day.strftime("%Y-%m-%d"), *values) for day, *values in data[FEATURE_COLUMNS].astype(float).itertuples()]
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM features WHERE ticker = ?", (ticker,))
        conn.executemany(f"INSERT INTO features VALUES ({', '.join('?' * (len(FEATURE_COLUMNS) + 2))})", rows)


def save_model_results(ticker: str, run_at: datetime | pd.Timestamp, comparison: list[dict], forecast: dict[str, float], main: str) -> None:
    """Add one run's test metrics. `main` names the feature set that the forecasts come from."""
    metrics = ["MAE", "RMSE", "R2", "R2_return", "Direction", "Skill"]
    rows = [
        (ticker, _utc_text(run_at), row["model"], row["features"], *(row[name] for name in metrics),
         forecast.get(row["model"]) if row["features"] == main else None)
        for row in comparison
    ]
    with closing(connect()) as conn, conn:
        conn.executemany(f"INSERT OR REPLACE INTO model_results VALUES ({', '.join('?' * 11)})", rows)
