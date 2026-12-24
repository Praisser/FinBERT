"""News collection: which weeks are searched, recorded and retried."""

import re
from datetime import date, timedelta

import pytest

from stockpred import collect, db, ingest

START, END = date(2026, 1, 5), date(2026, 3, 11)  # a Monday to a Wednesday, 10 weeks later
WEEKS = 10


class FakeNews:
    """Stands in for Google News: one headline per week, or a failure for chosen weeks."""

    def __init__(self):
        self.failing = lambda week: False
        self.searched = []

    def __call__(self, q, retries=3):
        week = date.fromisoformat(re.search(r"after:(\S+)", q)[1])
        self.searched.append(week)
        return None if self.failing(week) else [(f"{week} 12:00:00+00:00", f"Headline of {week}")]


@pytest.fixture
def google(monkeypatch):
    fake = FakeNews()
    monkeypatch.setattr(collect, "_search", fake)
    return fake


def update(today=END, start=START, end=END):
    ingest.update_news("T", "q", start, end, today=today)


def headlines():
    return len(db.load_news("T", "q", START - timedelta(days=7)))


def test_failed_weeks_are_retried_until_all_are_collected(google):
    google.failing = lambda week: True
    update()
    assert len(google.searched) == WEEKS
    assert ingest.missing_weeks("T", "q", START, END) == (WEEKS, WEEKS)

    google.failing = lambda week: False
    update()
    assert headlines() == WEEKS
    assert ingest.missing_weeks("T", "q", START, END) == (0, WEEKS)


def test_only_the_failed_week_and_recent_weeks_are_searched_again(google):
    broken = date(2026, 1, 19)
    google.failing = lambda week: week == broken
    update()
    google.failing, google.searched = lambda week: False, []
    update()
    # 2 March is the last full week, 9 March the current one: both may still gain headlines
    assert sorted(google.searched) == [broken, date(2026, 3, 2), date(2026, 3, 9)]


def test_a_week_collected_while_unfinished_is_completed_later(google):
    update()
    google.searched = []
    later = END + timedelta(days=60)
    update(today=later, end=later)
    assert date(2026, 3, 9) in google.searched
    assert date(2026, 2, 16) not in google.searched


def test_a_failed_refresh_does_not_forget_a_collected_week(google):
    update()
    google.failing = lambda week: True
    update()
    assert ingest.missing_weeks("T", "q", START, END) == (0, WEEKS)


def test_weeks_line_up_whatever_day_the_run_starts(google):
    update()
    google.searched = []
    update(start=START + timedelta(days=1))
    assert date(2026, 1, 12) not in google.searched


def test_warns_only_when_over_ten_percent_is_missing(google, caplog):
    google.failing = lambda week: week == date(2026, 1, 19)
    update()
    assert "still missing" not in caplog.text  # 1 of 10 weeks
    google.failing = lambda week: week in (date(2026, 1, 19), date(2026, 1, 26))
    ingest.update_news("T", "other", START, END, today=END)
    assert "2 of 10 weeks of headlines are still missing" in caplog.text
