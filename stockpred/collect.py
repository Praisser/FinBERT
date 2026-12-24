"""Data sources: prices from Yahoo Finance and news headlines from Google News."""

import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import cache

import pandas as pd
import requests
import yfinance as yf

from .config import CLOSE_BUFFER_MINUTES, DEFAULT_CLOSE, EXCHANGES, NEWS_WINDOW_DAYS, Exchange
from .db import publication_day

log = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"


@cache
def exchange_for(ticker: str) -> Exchange:
    """Time zone and closing time of the exchange a stock trades on."""
    suffix = ticker.upper().rpartition(".")[2] if "." in ticker else ""
    if suffix in EXCHANGES and not ticker.startswith("^"):  # indices such as ^NSEI have no suffix
        return EXCHANGES[suffix]

    timezone = yf.Ticker(ticker).get_history_metadata().get("exchangeTimezoneName")
    if not timezone:
        raise ValueError(f"Yahoo Finance gives no exchange time zone for {ticker!r}")
    for exchange in EXCHANGES.values():
        if exchange.timezone == timezone:
            return exchange
    log.warning("Closing time of %s's exchange is not in config.py; assuming %s %s", ticker, f"{DEFAULT_CLOSE:%H:%M}", timezone)
    return Exchange(timezone, DEFAULT_CLOSE)


def fetch_prices(ticker: str, start: date, end: date, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily OHLCV (split/dividend adjusted) of finished trading days, indexed by date.

    `now` is the current time, which tests can set.
    """
    prices = yf.Ticker(ticker).history(start=start, end=end + timedelta(days=1), auto_adjust=True)
    if prices.empty:
        raise ValueError(f"No price data found for ticker {ticker!r}")
    prices.index = prices.index.tz_localize(None).normalize()
    prices.index.name = "date"
    prices = prices[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return drop_unfinished_day(prices, exchange_for(ticker), now or pd.Timestamp.now(tz="UTC"))


def drop_unfinished_day(prices: pd.DataFrame, exchange: Exchange, now: pd.Timestamp) -> pd.DataFrame:
    """Remove today's row until the exchange has closed: until then its close is only the latest price."""
    now = now.tz_convert(exchange.timezone)
    today = pd.Timestamp(now.date())
    final_at = pd.Timestamp.combine(now.date(), exchange.close) + pd.Timedelta(minutes=CLOSE_BUFFER_MINUTES)
    if today in prices.index and now.tz_localize(None) < final_at:
        log.info("Leaving out %s: that trading day has not finished", today.date())
        return prices.drop(today)
    return prices


def fetch_intraday(ticker: str) -> pd.DataFrame:
    """1-minute OHLCV bars for the last few sessions, in the exchange's time zone."""
    bars = yf.Ticker(ticker).history(period="5d", interval="1m")
    if bars.empty:
        raise ValueError(f"No intraday data found for ticker {ticker!r}")
    return bars[["Open", "High", "Low", "Close", "Volume"]]


# Endings such as "Inc.", "& Co." and "Public Limited Company", which headlines leave out
LEGAL_ENDING = re.compile(
    r"[\s,&]+(inc|incorporated|corp|corporation|co|company|ltd|limited|public|plc|holdings?|group|n\.?v|s\.?a|ag|se)\.?$",
    re.IGNORECASE,
)


def default_news_query(ticker: str) -> str:
    """'RELIANCE.NS' -> '"Reliance Industries"', 'AAPL' -> 'Apple stock'.

    A name of several words is specific enough to search as an exact phrase. A single word,
    such as Apple, needs "stock" to keep out unrelated news.
    """
    name = company_name(ticker)
    if name is None:
        return f"{ticker.split('.')[0].lstrip('^')} stock"
    return f'"{name}"' if " " in name else f"{name} stock"


def company_name(ticker: str) -> str | None:
    """Company name as headlines write it, or None if Yahoo Finance does not give one."""
    try:
        name = yf.Ticker(ticker).get_history_metadata().get("longName")
    except Exception as exc:  # yfinance raises many kinds of error; the ticker still works as a query
        log.warning("Could not look up the company name of %s (%s); searching news by ticker", ticker, exc)
        return None
    if not name:
        return None
    short = name.replace('"', "").strip()
    while LEGAL_ENDING.search(short):
        short = LEGAL_ENDING.sub("", short)
    return short.removeprefix("The ")


def fetch_news(query: str, weeks: list[date]) -> tuple[pd.DataFrame, list[date]]:
    """Headlines matching `query` published in the given weeks (each named by its first day).

    Returns the headlines, with columns published (UTC timestamp) and headline, and the
    weeks whose request succeeded.
    """
    searches = [f"{query} after:{week} before:{week + timedelta(days=NEWS_WINDOW_DAYS)}" for week in weeks]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_search, searches))

    collected = [week for week, result in zip(weeks, results) if result is not None]
    if len(collected) < len(weeks):
        log.warning("%d of %d news requests failed; the next run will retry them", len(weeks) - len(collected), len(weeks))
    return _to_frame([row for result in results if result for row in result]), collected


def fetch_latest_news(query: str) -> pd.DataFrame:
    """Headlines from the last 24 hours."""
    rows = _search(f"{query} when:1d")
    if rows is None:
        raise ConnectionError("Could not reach Google News")
    return _to_frame(rows)


def _search(q: str, retries: int = 3) -> list[tuple[str, str]] | None:
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    for attempt in range(retries):
        try:
            resp = requests.get(GOOGLE_NEWS_RSS, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            resp.raise_for_status()
            return [_parse_item(item) for item in ET.fromstring(resp.content).iter("item")]
        except (requests.RequestException, ET.ParseError):
            time.sleep(2**attempt)
    return None


def _parse_item(item: ET.Element) -> tuple[str, str]:
    title = item.findtext("title", "")
    source = item.findtext("source", "")
    # Google appends the publisher: "Apple hits record high - Reuters"
    if source and title.endswith(f" - {source}"):
        title = title[: -len(source) - 3]
    return item.findtext("pubDate", ""), title.strip()


def _to_frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    news = pd.DataFrame(rows, columns=["published", "headline"])
    news["published"] = pd.to_datetime(news["published"], utc=True, format="mixed", errors="coerce")
    news = news[news["published"].notna() & (news["headline"] != "")]
    # Publishers reuse titles such as "Apple stock falls", so only repeats within a day are duplicates
    news = news.sort_values("published")
    return news[~news.assign(day=publication_day(news["published"])).duplicated(["headline", "day"])].reset_index(drop=True)
