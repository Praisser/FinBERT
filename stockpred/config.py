"""Project-wide settings: paths, feature lists and training hyperparameters."""

from dataclasses import dataclass
from datetime import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"      # model results per ticker
DB_PATH = ROOT / "data" / "market.db"   # collected prices and scored headlines

# Data collection
HISTORY_YEARS = 5
MIN_HISTORY_DAYS = 750  # calendar days: enough for the warm-up, one window and MIN_TEST_DAYS
NEWS_WINDOW_DAYS = 7  # Google News is queried one week at a time to reach older headlines
NEWS_TIMEZONE = "America/Los_Angeles"  # Google News dates older headlines by the day here, without a time
MAX_MISSING_NEWS = 0.10  # warn when more than this share of the weeks could not be collected
LIVE_REFRESH_SECONDS = 60


@dataclass(frozen=True)
class Exchange:
    timezone: str
    close: time  # end of regular trading, local time


US = Exchange("America/New_York", time(16, 0))
# NSE and BSE. Checked against SEBI's circulars of 16 Jan and 15 Oct 2026. Regular trading
# ends at 15:30. Stocks with derivatives got a closing auction on 3 Aug 2026, which stopped
# taking orders at 15:30 and, since 7 Dec 2026, stops at 15:40. Using 15:30 throughout is
# right for every other stock, and never lets in news from after the close for these.
INDIA = Exchange("Asia/Kolkata", time(15, 30))
EXCHANGES = {"": US, "NS": INDIA, "BO": INDIA}  # by ticker suffix: RELIANCE.NS -> NS
DEFAULT_CLOSE = time(16, 0)  # for exchanges not listed here
CLOSE_BUFFER_MINUTES = 15    # wait after the close before trusting the day's price

# Sentiment
FINBERT_MODEL = "ProsusAI/finbert"

# Features. Price-based features are relative (returns, ratios) so they stay on
# the same scale as the stock trends up or down over the years.
MARKET_FEATURES = [
    "return",         # log return Close/prev Close
    "intraday",       # log return Close/Open
    "hl_range",       # (High - Low) / Close
    "volume_ratio",   # Volume / 20-day average volume
    "rsi",            # 14-day RSI
    "macd",           # MACD line / Close
    "macd_signal",    # MACD signal line / Close
    "close_vs_sma",   # Close / 20-day SMA - 1
    "close_vs_ema",   # Close / 20-day EMA - 1
]
WARMUP_ROWS = 60  # first rows left out while MACD, a long moving average, settles
# Headline counts are deliberately not a feature: Google News keeps far more
# headlines for recent weeks than for past years, so counts would mostly reflect
# the age of the data rather than the market.
SENTIMENT_FEATURES = [
    "sentiment",      # mean FinBERT (positive - negative) of the day's headlines, 0 if none
]
# The main models use all features; the second set measures how much sentiment helps.
MAIN, REDUCED = "with sentiment", "without sentiment"
FEATURE_SETS = {
    MAIN: MARKET_FEATURES + SENTIMENT_FEATURES,
    REDUCED: MARKET_FEATURES,
}
TARGET = "target"     # next day's log return

# Feature names as shown in charts
FEATURE_LABELS = {
    "return": "Daily return",
    "intraday": "Intraday return",
    "hl_range": "High-low range",
    "volume_ratio": "Volume vs 20-day average",
    "rsi": "RSI (14 days)",
    "macd": "MACD",
    "macd_signal": "MACD signal line",
    "close_vs_sma": "Close vs SMA (20 days)",
    "close_vs_ema": "Close vs EMA (20 days)",
    "sentiment": "News sentiment",
}

# Training
WINDOW = 30           # trading days of history fed to the models
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
MIN_TEST_DAYS = 60    # with fewer, the test errors say little
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10         # early-stopping patience (epochs)
LEARNING_RATE = 1e-3
SEED = 42
SEEDS = [1, 2, 3, 4, 5]  # after tuning, the chosen setting is trained once per seed and averaged

# Tuning: every combination is trained and the one with the lowest validation
# loss is kept. The test period is never used for this choice.
SEARCH_SPACE = {
    "LSTM": {"hidden": [32, 64], "layers": [1, 2]},
    "Transformer": {"d_model": [32, 64], "layers": [1, 2]},
}

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]  # penalty of the linear baseline, tuned the same way

# Evaluation
SIGNIFICANCE = 0.05  # p-value below which a difference is called clear

# Multi-stock experiment (python -m stockpred.experiment)
EXPERIMENT_TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
FOLDS = 5                    # consecutive test blocks in walk-forward validation
EXPERIMENT_WORKERS = 4       # folds run at the same time; each needs a few hundred MB of memory
WALK_FORWARD_FRACTION = 0.5  # share of the history that the test blocks cover together

# Explainability
SHAP_BACKGROUND = 100  # training windows used as the SHAP baseline
SHAP_SAMPLES = 200     # random samples per explained prediction, shared between the seeds
