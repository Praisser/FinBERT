"""Command line: python -m stockpred AAPL [--years 5 | --start 2022-01-01 --end 2025-12-31] [--query "Apple shares"]"""

import argparse
import logging
from datetime import date

from .config import HISTORY_YEARS
from .pipeline import run

parser = argparse.ArgumentParser(prog="stockpred", description="Run the full prediction pipeline for a stock.")
parser.add_argument("ticker", help="Yahoo Finance ticker, e.g. AAPL or RELIANCE.NS")
parser.add_argument("--years", type=int, default=HISTORY_YEARS, help="years of history to use")
parser.add_argument("--start", type=date.fromisoformat, help="first day, YYYY-MM-DD (instead of --years)")
parser.add_argument("--end", type=date.fromisoformat, help="last day, YYYY-MM-DD (default: today)")
parser.add_argument("--query", help="news search query (default: the company's name)")
args = parser.parse_args()

logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logging.getLogger("stockpred").setLevel(logging.INFO)
run(args.ticker, years=args.years, news_query=args.query, start=args.start, end=args.end)
