"""The dashboard opens without errors and passes the chosen dates on."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from stockpred import ingest, pipeline

APP = Path(__file__).parent.parent / "app.py"


@pytest.fixture
def app(market, monkeypatch):
    """The dashboard, showing one finished run."""
    index = pd.date_range("2024-02-20 09:30", periods=30, freq="min", tz="America/New_York")
    bars = pd.DataFrame({name: 100.0 for name in ["Open", "High", "Low", "Close", "Volume"]}, index=index)
    news = pd.DataFrame(columns=["published", "headline", "positive", "negative", "neutral", "label"])
    monkeypatch.setattr(ingest, "refresh_live", lambda ticker, query: (bars, news))
    pipeline.run("TEST", start=date(2022, 1, 3), end=date(2024, 2, 20))
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_dashboard(app, monkeypatch):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Prediction", "Live market", "News sentiment", "Model comparison", "Explainability", "About"
    ]

    runs = []
    monkeypatch.setattr(pipeline, "run", lambda ticker, **settings: runs.append((ticker, settings["start"], settings["end"])))

    def analyse(start, end):
        app.text_input[0].set_value("aapl")
        app.date_input[0].set_value(start)
        app.date_input[1].set_value(end)
        app.button[0].click().run()

    analyse(date(2024, 1, 1), date(2024, 12, 31))
    assert "Choose a longer date range" in app.error[0].value and not runs

    analyse(date(2022, 1, 3), date(2025, 12, 31))
    assert runs == [("AAPL", date(2022, 1, 3), date(2025, 12, 31))]
    assert not app.error and not app.exception
