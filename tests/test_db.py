"""Storage: repeated headlines and the schema version."""

import sqlite3
from datetime import date

import pandas as pd

from stockpred import collect, db, ingest

SINCE = date(2026, 1, 1)


def found(*rows):
    return collect._to_frame(list(rows))


def test_headline_repeated_on_another_day_is_kept_but_not_within_a_day():
    news = found(
        ("Tue, 03 Nov 2026 12:00:00 GMT", "Apple stock falls"),
        ("Tue, 03 Nov 2026 15:00:00 GMT", "Apple stock falls"),
        ("Thu, 05 Nov 2026 12:00:00 GMT", "Apple stock falls"),
    )
    assert list(news["published"].dt.day) == [3, 5]
    assert ingest.store_headlines("T", "q", news) == 2
    assert ingest.store_headlines("T", "q", news) == 0  # collected again: nothing new
    assert len(db.load_news("T", "q", SINCE)) == 2


def test_repeat_arriving_in_a_later_run_is_stored():
    ingest.store_headlines("T", "q", found(("Tue, 03 Nov 2026 12:00:00 GMT", "Apple stock falls")))
    assert ingest.store_headlines("T", "q", found(("Thu, 05 Nov 2026 12:00:00 GMT", "Apple stock falls"))) == 1


def test_empty_search_result_stores_nothing():
    assert ingest.store_headlines("T", "q", found()) == 0


def test_database_with_an_older_layout_is_rebuilt(caplog):
    conn = sqlite3.connect(db.DB_PATH)
    conn.executescript("CREATE TABLE news (headline TEXT); INSERT INTO news VALUES ('old'); CREATE TABLE news_coverage (x);")
    conn.close()
    assert db.load_news("T", "q", SINCE).empty
    assert "downloaded again" in caplog.text


def test_current_database_keeps_its_data(caplog):
    prices = pd.DataFrame({c: [1.0] for c in db.PRICE_COLUMNS}, index=pd.DatetimeIndex(["2026-11-03"], name="date"))
    db.save_prices("T", prices)
    assert len(db.load_prices("T", SINCE)) == 1
    assert not caplog.text


def test_same_article_with_and_without_a_time_is_one_headline():
    # 7 pm on 3 Nov in California is already 4 Nov in UTC
    assert ingest.store_headlines("T", "q", found(("Wed, 04 Nov 2026 03:00:00 GMT", "Apple stock falls"))) == 1
    assert ingest.store_headlines("T", "q", found(("Tue, 03 Nov 2026 08:00:00 GMT", "Apple stock falls"))) == 0
