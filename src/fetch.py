"""Download the daily volatility-surface history on your own computer (under a minute):

    pip install yfinance pandas
    python src/fetch.py

Public daily option-chain histories are not free, so the surface is observed through Cboe's volatility indices, each a
model-free implied volatility of S&P 500 options at a fixed maturity (9 days, 30 days, 3, 6 and 12 months), plus the Cboe
SKEW index for the tail of the smile and SPY for realized volatility. Writes data/raw/surface.csv.
"""
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
TICKERS = {"^VIX9D": "vix9d", "^VIX": "vix", "^VIX3M": "vix3m", "^VIX6M": "vix6m", "^VIX1Y": "vix1y", "^SKEW": "skew", "SPY": "spy"}

if __name__ == "__main__":
    d = yf.download(list(TICKERS), start="2007-01-01", end="2026-12-15", auto_adjust=True, progress=False)["Close"]
    d = d.rename(columns=TICKERS)
    (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(ROOT / "data" / "raw" / "surface.csv")
    print("saved surface.csv", d.shape, d.index.min().date(), d.index.max().date())
    print(d.notna().sum())
