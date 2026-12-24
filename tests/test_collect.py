"""Exchange lookup and price downloads."""

from datetime import date

import pandas as pd
import pytest

from stockpred import collect
from stockpred.config import INDIA, US


@pytest.fixture
def yahoo(monkeypatch):
    """A fake yfinance.Ticker. Set yahoo.metadata and yahoo.prices to choose its answers."""

    class Yahoo:
        metadata, prices = {}, pd.DataFrame()

        def __call__(self, ticker):
            return self

        def get_history_metadata(self):
            return self.metadata

        def history(self, **kwargs):
            return self.prices

    fake = Yahoo()
    monkeypatch.setattr(collect.yf, "Ticker", fake)
    collect.exchange_for.cache_clear()
    yield fake
    collect.exchange_for.cache_clear()


@pytest.mark.parametrize(("ticker", "exchange"), [("AAPL", US), ("BRK-B", US), ("RELIANCE.NS", INDIA), ("reliance.bo", INDIA)])
def test_known_exchanges_need_no_lookup(ticker, exchange):
    assert collect.exchange_for(ticker) == exchange


def test_unknown_exchange_uses_yahoos_time_zone_and_warns(yahoo, caplog):
    yahoo.metadata = {"exchangeTimezoneName": "Europe/London"}
    exchange = collect.exchange_for("VOD.L")
    assert (exchange.timezone, exchange.close.hour) == ("Europe/London", 16)
    assert "VOD.L" in caplog.text


def test_index_in_a_known_time_zone_uses_that_exchanges_close(yahoo):
    yahoo.metadata = {"exchangeTimezoneName": "Asia/Kolkata"}
    assert collect.exchange_for("^NSEI") == INDIA


def test_exchange_without_a_time_zone_is_an_error(yahoo):
    with pytest.raises(ValueError, match="time zone"):
        collect.exchange_for("VOD.L")


@pytest.mark.parametrize(
    ("ticker", "now", "last_day"),
    [
        ("AAPL", "2026-11-04 11:00-05:00", "2026-11-03"),  # market open
        ("AAPL", "2026-11-04 16:10-05:00", "2026-11-03"),  # closed, but inside the buffer
        ("AAPL", "2026-11-04 16:15-05:00", "2026-11-04"),  # closed
        ("AAPL", "2026-11-05 08:00-05:00", "2026-11-04"),  # next morning, before the open
        ("RELIANCE.NS", "2026-11-04 15:00+05:30", "2026-11-03"),
        ("RELIANCE.NS", "2026-11-04 15:45+05:30", "2026-11-04"),
        ("AAPL", "2026-11-05 01:00+05:30", "2026-11-03"),  # already the 5th in India, but New York is still trading
    ],
)
def test_todays_price_is_used_only_after_the_close(yahoo, ticker, now, last_day):
    days = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-04"], tz="UTC")
    yahoo.prices = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in ["Open", "High", "Low", "Close", "Volume"]}, index=days)
    prices = collect.fetch_prices(ticker, date(2026, 11, 2), date(2026, 11, 4), now=pd.Timestamp(now))
    assert prices.index[-1] == pd.Timestamp(last_day)


@pytest.mark.parametrize(
    ("name", "query"),
    [
        ("Apple Inc.", "Apple stock"),
        ("Reliance Industries Limited", '"Reliance Industries"'),
        ("JPMorgan Chase & Co.", '"JPMorgan Chase"'),
        ("ExxonMobil Holdings Corporation", "ExxonMobil stock"),
        ("The Coca-Cola Company", "Coca-Cola stock"),
        ("Vodafone Group Public Limited Company", "Vodafone stock"),
        ("Costco Wholesale Corporation", '"Costco Wholesale"'),  # "co" inside a word is not a legal ending
        ("Cisco", "Cisco stock"),
        (None, "TICK stock"),
    ],
)
def test_default_query_uses_the_company_name(yahoo, name, query):
    yahoo.metadata = {"longName": name}
    assert collect.default_news_query("TICK.NS") == query


def test_default_query_falls_back_to_the_ticker_when_yahoo_fails(caplog):
    assert collect.default_news_query("RELIANCE.NS") == "RELIANCE stock"  # the network is blocked in tests
    assert "searching news by ticker" in caplog.text
