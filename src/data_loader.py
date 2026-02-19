import yfinance as yf
import pandas as pd

def download_data(start_date="2015-01-01", end_date="2026-01-01"):
    tickers = ["XLK", "SPY", "^VIX", "XLI"]
    data = yf.download(tickers, start=start_date, end=end_date)["Close"]
    return data
