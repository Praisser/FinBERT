"""Dashboard: run the pipeline for a stock and present its predictions, live market data,
news sentiment, model comparison and SHAP explanations.

    streamlit run app.py
"""

import json
import logging
from datetime import date, timedelta
from html import escape

import pandas as pd
import streamlit as st

from dashboard import about, charts, ui
from dashboard.ui import day, pct, short_day
from stockpred import db, evaluate, ingest
from stockpred.config import ARTIFACTS_DIR, HISTORY_YEARS, LIVE_REFRESH_SECONDS, MAX_MISSING_NEWS, MIN_HISTORY_DAYS, SEEDS, SIGNIFICANCE
from stockpred.models import MODELS
from stockpred.pipeline import run

st.set_page_config(page_title="Stock Price Prediction", page_icon=":material/show_chart:", layout="wide")
ui.inject_css()

PARAM_NAMES = {"hidden": "hidden size", "d_model": "model size", "layers": "layers", "alpha": "penalty"}


class StatusHandler(logging.Handler):
    """Streams pipeline log messages into a Streamlit status box."""

    def __init__(self, status):
        super().__init__()
        self.status = status

    def emit(self, record):
        self.status.write(record.getMessage())


def run_pipeline(ticker: str, start: date, end: date, query: str | None) -> bool:
    logger = logging.getLogger("stockpred")
    logger.setLevel(logging.INFO)
    with st.status(f"Analysing {ticker}. This takes a few minutes.", expanded=True) as status:
        handler = StatusHandler(status)
        logger.addHandler(handler)
        try:
            run(ticker, news_query=query, start=start, end=end)
            status.update(label=f"{ticker} analysed", state="complete", expanded=False)
            return True
        except Exception as exc:
            status.update(label=f"Analysis failed: {exc}", state="error")
            return False
        finally:
            logger.removeHandler(handler)


@st.cache_data
def load_results(ticker: str, version: float) -> dict:
    """Read a ticker's pipeline output. `version` (file mtime) refreshes the cache after a re-run."""
    folder = ARTIFACTS_DIR / ticker
    return {
        "summary": json.loads((folder / "summary.json").read_text()),
        "predictions": pd.read_csv(folder / "predictions.csv", index_col="date", parse_dates=True),
        "dataset": pd.read_csv(folder / "dataset.csv", index_col="date", parse_dates=True),
        "shap": {name: pd.read_csv(folder / f"shap_{name}.csv", index_col="date") for name in MODELS},
    }


def format_params(params: dict) -> str:
    return ", ".join(f"{PARAM_NAMES.get(key, key)} {value:,.0f}" for key, value in params.items())


def day_change(closes: pd.Series) -> float:
    return closes.iloc[-1] / closes.iloc[-2] - 1


def headlines_table(news: pd.DataFrame) -> None:
    news = news.sort_values("published", ascending=False).assign(label=news["label"].str.capitalize())
    st.dataframe(
        news[["published", "headline", "label", "positive", "negative", "neutral"]],
        hide_index=True,
        height=420,
        column_config={
            "published": st.column_config.DatetimeColumn("Published (UTC)", format="D MMM YYYY, HH:mm"),
            "headline": st.column_config.TextColumn("Headline", width="large"),
            "label": "Sentiment",
            **{
                c: st.column_config.ProgressColumn(c.capitalize(), min_value=0, max_value=1, format="%.2f", width="small")
                for c in ["positive", "negative", "neutral"]
            },
        },
    )


@st.fragment(run_every=LIVE_REFRESH_SECONDS)
def live_market(ticker: str, query: str) -> None:
    """Re-runs on its own every LIVE_REFRESH_SECONDS while the page is open."""
    try:
        bars, news = ingest.refresh_live(ticker, query)
    except Exception as exc:
        st.warning(f"Live data is unavailable right now: {exc}")
        return

    sessions = bars.index.normalize()
    today = bars[sessions == sessions[-1]]
    earlier = bars[sessions < sessions[-1]]
    price, last_trade = today["Close"].iloc[-1], today.index[-1]
    previous_close = earlier["Close"].iloc[-1] if len(earlier) else None
    market_open = pd.Timestamp.now(tz=last_trade.tz) - last_trade < pd.Timedelta(minutes=15)
    sentiment = (news["positive"] - news["negative"]).mean() if len(news) else None

    st.html(
        f'<div class="fx-status"><b>Market {"open" if market_open else "closed"}</b>'
        f"<span>Last trade {short_day(last_trade)}, {last_trade:%H:%M %Z}</span>"
        f"<span>Updates every {LIVE_REFRESH_SECONDS} seconds</span></div>"
    )
    st.html(
        ui.figures([
            ("Last price", f"{price:,.2f}", "" if previous_close is None else f"{pct(price / previous_close - 1)} vs previous close"),
            ("Day range", f"{today['Low'].min():,.2f}<small>to {today['High'].max():,.2f}</small>", "this session"),
            ("Headlines", f"{len(news)}", "last 24 hours"),
            ("Sentiment", "None" if sentiment is None else f"{sentiment:+.2f}", "average, last 24 hours"),
        ])
    )
    with ui.panel("intraday"):
        ui.panel_header(f"Intraday price, {day(last_trade)}", "One-minute prices. The gray line marks the previous close.")
        charts.show(charts.intraday(today, previous_close))
    with ui.panel("live_news"):
        ui.panel_header("Latest headlines", (
            "Scored with FinBERT and saved. The forecast is made at the last close, so headlines published after it "
            "do not change it. They count toward the next trading session."
        ))
        st.html(ui.headline_list(news) if len(news) else '<div class="fx-panel-note">No headlines in the last 24 hours.</div>')


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.html(
        '<div class="fx-brand"><div class="fx-label">B.Tech major project</div>'
        '<div class="fx-brand-name">Stock Price Prediction</div>'
        '<div class="fx-panel-note">News sentiment with LSTM and Transformer models</div></div>'
    )
    picker = st.container()
    ui.side_label("Analyse a new stock")
    with st.form("analyse", border=False):
        new_ticker = st.text_input("Ticker", placeholder="AAPL, MSFT, RELIANCE.NS", help="A Yahoo Finance symbol.")
        new_query = st.text_input(
            "News search (optional)", placeholder="Company name",
            help="Words to search Google News for. Leave empty to use the company's name. Put an exact phrase in double quotes.",
        )
        today = date.today()
        range_start = st.date_input(
            "From", today - timedelta(days=round(365.25 * HISTORY_YEARS)), min_value=date(2005, 1, 1), max_value=today,
            help=f"The range must cover at least {MIN_HISTORY_DAYS} days, so that enough remain for testing.",
        )
        range_end = st.date_input("To", today, min_value=date(2005, 1, 1), max_value=today)
        submitted = st.form_submit_button("Run analysis", type="primary", width="stretch")
    st.html(f'<div class="fx-side-foot">{about.DEPARTMENT}<br>{about.COLLEGE}</div>')

if submitted and new_ticker.strip():
    ticker = new_ticker.strip().upper()
    if (range_end - range_start).days < MIN_HISTORY_DAYS:
        st.error(f"Choose a longer date range: at least {MIN_HISTORY_DAYS} days (about two years) between From and To.")
    elif run_pipeline(ticker, range_start, range_end, new_query.strip() or None):
        st.session_state["ticker"] = ticker

analysed = sorted(p.name for p in ARTIFACTS_DIR.glob("*") if (p / "summary.json").exists())
if not analysed:
    ui.section("Analyse your first stock", "Enter a Yahoo Finance ticker in the sidebar and click <b>Run analysis</b>. The first run takes about two minutes.")
    about.render()
    st.stop()

every = {t: load_results(t, (ARTIFACTS_DIR / t / "summary.json").stat().st_mtime) for t in analysed}
with picker:
    ui.side_label("Stocks")
    ticker = st.radio(
        "Stocks", analysed, key="ticker", label_visibility="collapsed",
        captions=[f"{every[t]['summary']['last_close']:,.2f}   {pct(day_change(every[t]['dataset']['Close']))}" for t in analysed],
    )

results = every[ticker]
summary, dataset = results["summary"], results["dataset"]
comparison = pd.DataFrame(summary["comparison"]).sort_values("RMSE", ignore_index=True)
if "Skill" not in comparison:
    st.warning(f"The saved results for {ticker} come from an older version. Run its analysis again to see them.")
    st.stop()
naive = comparison[comparison["model"] == evaluate.NAIVE].iloc[0]
baseline_result, baseline_text = evaluate.verdict(comparison)
news = db.load_news(ticker, summary["news_query"], since=pd.Timestamp(summary["start"]))
last_close, forecast = summary["last_close"], summary["forecast"]

# ---------------------------------------------------------------- header
left, right = st.columns([1, 1.6], gap="large", vertical_alignment="bottom")
with left:
    st.html(
        f'<div class="fx-symbol">{escape(ticker)}</div>'
        f'<div class="fx-price-line"><span class="fx-price">{last_close:,.2f}</span>'
        f'<span class="fx-change">{pct(day_change(dataset["Close"]))}</span></div>'
        f'<div class="fx-meta">Close on {day(summary["as_of"])}<br>'
        f'{len(dataset):,} trading days of prices. News search: {escape(summary["news_query"])}</div>'
    )
with right:
    charts.show(charts.price_outlook(dataset, forecast))

st.html(
    ui.figures([
        *[(f"{name} forecast", f"{price:,.2f}", f"{pct(price / last_close - 1)} next session") for name, price in forecast.items()],
        ("Naive baseline", baseline_result, "predicts no change from today"),
        ("Headlines analysed", f"{len(news):,}", f"on {int(dataset['sentiment'].ne(0).sum()):,} trading days"),
    ])
)
missing, weeks = summary.get("news_weeks_missing", 0), summary.get("news_weeks", 0)
if missing > MAX_MISSING_NEWS * weeks:
    st.warning(
        f"{missing} of {weeks} weeks of headlines could not be collected and count as neutral days. "
        "Run the analysis again to retry them."
    )
st.html('<div style="height:20px"></div>')

tab_pred, tab_live, tab_news, tab_compare, tab_shap, tab_about = st.tabs(
    ["Prediction", "Live market", "News sentiment", "Model comparison", "Explainability", "About"]
)

# ---------------------------------------------------------------- prediction
with tab_pred:
    predictions = results["predictions"]
    start, end = day(predictions.index[0]), day(predictions.index[-1])
    ui.section(
        "Actual and predicted close",
        f"Every trading day from {start} to {end}, predicted using only data available at the previous day's close. "
        "None of these days were used for training.",
    )
    main = comparison[comparison["features"] == "with sentiment"].set_index("model")
    st.html(
        ui.figures(
            [("Test period", f"{len(predictions)}<small>days</small>", f"{start} to {end}")]
            + [
                (name, f"{main.loc[name, 'RMSE']:.2f}<small>RMSE</small>", f"MAE {main.loc[name, 'MAE']:.2f}, {pct(main.loc[name, 'Skill'])} skill")
                for name in MODELS
            ]
            + [("Naive baseline", f"{naive['RMSE']:.2f}<small>RMSE</small>", f"MAE {naive['MAE']:.2f}, tomorrow = today")]
        )
    )
    st.html('<div style="height:16px"></div>')
    with ui.panel("prediction"):
        ui.panel_header("Closing price over the test period", "The bold line is the actual close. Gray lines are the predictions: solid for LSTM, dotted for Transformer. "
                        "They follow the actual line closely because each one starts from the previous day's close, not because they foresee the moves.")
        charts.show(charts.prediction(predictions))

# ---------------------------------------------------------------- live market
with tab_live:
    ui.section("Live market", "Prices and headlines update automatically while this page is open.")
    live_market(ticker, summary["news_query"])

# ---------------------------------------------------------------- news sentiment
with tab_news:
    counts = news["label"].value_counts()
    scores = news["positive"] - news["negative"]
    ui.section("News sentiment", f"FinBERT scored {len(news):,} headlines about {escape(ticker)} since {day(summary['start'])}.")
    st.html(
        ui.figures(
            [(label.capitalize(), f"{counts.get(label, 0) / max(len(news), 1):.0%}", f"{counts.get(label, 0):,} headlines") for label in ["positive", "neutral", "negative"]]
            + [("Average score", f"{scores.mean():+.2f}", "positive minus negative")]
        )
    )
    st.html('<div style="height:16px"></div>')
    with ui.panel("sentiment"):
        ui.panel_header(
            "Closing price and daily news sentiment",
            "Daily sentiment is the average of FinBERT's positive minus negative probability over that day's headlines. "
            "Days without news count as 0.",
        )
        charts.show(charts.price_and_sentiment(dataset))
    with ui.panel("headlines"):
        ui.panel_header("All headlines", "Sort by any column, or search with the icon in the table's corner.")
        headlines_table(news)

# ---------------------------------------------------------------- model comparison
with tab_compare:
    effects = [
        f"{'lowered' if effect['change'] < 0 else 'raised'} the {model} error by {abs(effect['change']):.2%}"
        + ("" if effect["p_value"] < SIGNIFICANCE else " (within chance)")
        for model, effect in summary["sentiment_effect"].items()
    ]
    ui.section("Model comparison", f"<b>{baseline_text}</b> Adding news sentiment {', '.join(effects[:-1])} and {effects[-1]}.")
    with ui.panel("ranking"):
        ui.panel_header(
            "Test results",
            "The naive baseline predicts that tomorrow's close equals today's. Skill is how much lower a model's RMSE is than "
            "the baseline's: above 0 is better. R² on price is close to 1 for every row, the baseline included, "
            "because prices move little in a day. A high value is expected even without skill, so look at skill and "
            "R² on returns instead. "
            f"Always predicting a rise gets the direction right on {summary['up_rate']:.1%} of these days.",
        )
        st.html(
            ui.table(
                [("Rank", ""), ("Model", ""), ("Features", ""), ("Tuned settings", "muted"), ("MAE", "num"), ("RMSE", "num"), ("Skill", "num"),
                 ("Direction", "num"), ("R² returns", "num"), ("R² price", "num")],
                [
                    (
                        [
                            str(rank), row.model, row.features, format_params(row.params), f"{row.MAE:.3f}",
                            f"{row.RMSE:.3f}" + ("" if pd.isna(row.RMSE_seed_std) else f" ± {row.RMSE_seed_std:.3f}"), pct(row.Skill),
                            "" if pd.isna(row.Direction) else f"{row.Direction:.1%}", f"{row.R2_return:.3f}", f"{row.R2:.4f}",
                        ],
                        "best" if row.model == evaluate.NAIVE else "",
                    )
                    for rank, row in enumerate(comparison.itertuples(), 1)
                ],
            )
        )
        st.html(
            f'<div class="fx-panel-note">LSTM and Transformer were each trained from {len(SEEDS)} random starts and their forecasts averaged. '
            "The ± is how much RMSE varied between those starts. Differences smaller than that mean little.</div>"
        )
    left, right = st.columns(2)
    for col, metric, title in [(left, "MAE", "Mean absolute error"), (right, "RMSE", "Root mean squared error")]:
        with col, ui.panel(f"error_{metric}"):
            ui.panel_header(title, "Bold bars use news sentiment, gray bars do not. The line marks the naive baseline.")
            charts.show(charts.error_bars(comparison, metric))

    tuning = pd.DataFrame(summary["tuning"]).sort_values(["model", "features", "val_loss"], ignore_index=True)
    with ui.panel("tuning"):
        ui.panel_header(
            "Hyperparameter tuning",
            f"{len(tuning)} settings were trained. For each model and feature set, the one with the lowest validation "
            "loss was kept. The test period was not used for this choice.",
        )
        with st.expander(f"All {len(tuning)} tuning runs"):
            st.html(
                ui.table(
                    [("Model", ""), ("Features", ""), ("Settings", "muted"), ("Validation loss", "num"), ("", "num")],
                    [
                        ([row.model, row.features, format_params(row.params), f"{row.val_loss:.4f}", "Selected" if row.selected else ""], "best" if row.selected else "")
                        for row in tuning.itertuples()
                    ],
                )
            )

# ---------------------------------------------------------------- explainability
with tab_shap:
    ui.section(
        "Explainability",
        "SHAP splits each prediction into the contribution of every input feature, in percentage points of "
        "predicted next-day return, summed over the 30-day input window.",
    )
    model_name = st.segmented_control("Model", list(MODELS), default=list(MODELS)[0], required=True, label_visibility="collapsed")
    shap_values = results["shap"][model_name]
    left, right = st.columns(2)
    with left, ui.panel("importance"):
        ui.panel_header("Overall feature importance", "Average size of each feature's effect across the test period.")
        charts.show(charts.importance(shap_values))
    with right, ui.panel("contributions"):
        ui.panel_header("Why this prediction?", "Bold bars pushed the predicted return up, gray bars pulled it down.")
        chosen = st.selectbox(
            "Prediction", shap_values.index[::-1].tolist(), label_visibility="collapsed",
            format_func=lambda d: "Next-session forecast" if d == "forecast" else day(d),
        )
        charts.show(charts.contributions(shap_values.loc[chosen]))

# ---------------------------------------------------------------- about
with tab_about:
    about.render()
