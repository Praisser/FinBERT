"""Keeps the database current: fetch what is missing, score new headlines with FinBERT, store."""

import logging
from datetime import date, timedelta

import pandas as pd

from . import collect, db, sentiment
from .config import MAX_MISSING_NEWS, NEWS_WINDOW_DAYS

log = logging.getLogger(__name__)


def update_prices(ticker: str, start: date, end: date) -> None:
    log.info("Downloading %s prices from %s to %s", ticker, start, end)
    db.save_prices(ticker, collect.fetch_prices(ticker, start, end))


def update_news(ticker: str, query: str, start: date, end: date, today: date | None = None) -> None:
    """Collect the weeks that are missing or may still gain headlines.

    A week is recorded only once its request succeeds, so failed weeks are retried on the
    next run. Google keeps adding headlines for a few days, so a week counts as final only
    if it was collected at least a week after it ended.
    """
    today = today or date.today()
    fetched = db.news_weeks(ticker, query)
    final_after = timedelta(days=2 * NEWS_WINDOW_DAYS)  # the week itself, then a week to settle
    due = [week for week in _weeks(start, end) if week not in fetched or fetched[week] < week + final_after]
    if due:
        log.info("Collecting %r headlines for %d weeks from %s", query, len(due), due[0])
        news, collected = collect.fetch_news(query, due)
        store_headlines(ticker, query, news)
        db.save_news_weeks(ticker, query, collected, today)

    missing, total = missing_weeks(ticker, query, start, end)
    if missing > MAX_MISSING_NEWS * total:
        log.warning("%d of %d weeks of headlines are still missing and count as neutral days; run again to retry", missing, total)


def missing_weeks(ticker: str, query: str, start: date, end: date) -> tuple[int, int]:
    """How many weeks between start and end were never collected, and how many there are."""
    weeks, fetched = _weeks(start, end), db.news_weeks(ticker, query)
    return sum(week not in fetched for week in weeks), len(weeks)


def _weeks(start: date, end: date) -> list[date]:
    """First day of every week that overlaps start to end. Weeks always begin on a Monday,
    so they stay the same from one run to the next."""
    first = start.toordinal() - (start.toordinal() - 1) % NEWS_WINDOW_DAYS
    return [date.fromordinal(day) for day in range(first, end.toordinal() + 1, NEWS_WINDOW_DAYS)]


def store_headlines(ticker: str, query: str, news: pd.DataFrame) -> int:
    """Score headlines not yet in the database and save them. Returns how many were new."""
    stored = db.stored_headlines(ticker, query)
    keys = zip(news["headline"], db.publication_day(news["published"]))
    new = news[[key not in stored for key in keys]].reset_index(drop=True)
    if new.empty:
        return 0
    log.info("Scoring %d new headlines with FinBERT", len(new))
    db.save_news(ticker, query, new.join(sentiment.score_headlines(new["headline"].tolist())))
    return len(new)


def refresh_live(ticker: str, query: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latest 1-minute prices and the last 24 hours of headlines.

    New headlines are scored and stored. Those published after the last close belong to the next
    trading session, so they affect a forecast only once that session has closed.
    """
    bars = collect.fetch_intraday(ticker)
    store_headlines(ticker, query, collect.fetch_latest_news(query))
    news = db.load_news(ticker, query, since=pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1))
    return bars, news
