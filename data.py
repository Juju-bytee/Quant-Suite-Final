"""Historical adjusted closing price fetcher built on yfinance."""
from __future__ import annotations

import pandas as pd
import yfinance as yf


def normalize_daily_index(index: pd.Index) -> pd.DatetimeIndex:
    """Convert index to tz-naive normalized daily dates without shifting local exchange dates."""
    idx = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def fetch_prices(tickers, start, end) -> pd.DataFrame:
    """Download adjusted closing prices and normalize date index across tickers."""
    if isinstance(tickers, str):
        tkr_list = [tickers.strip().upper()] if tickers.strip() else []
    else:
        tkr_list = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if not tkr_list:
        return pd.DataFrame()

    try:
        raw = yf.download(
            tkr_list if len(tkr_list) > 1 else tkr_list[0],
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
    except Exception:
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    elif isinstance(raw, pd.Series):
        prices = raw.to_frame(name=tkr_list[0])
    elif isinstance(raw, pd.DataFrame) and "Close" in raw.columns:
        prices = raw[["Close"]].rename(columns={"Close": tkr_list[0]})
    else:
        return pd.DataFrame()

    prices.columns = [str(c).strip().upper() for c in prices.columns]
    prices.index = normalize_daily_index(prices.index)
    prices = prices[prices.index.notna()]
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    # Drop completely empty rows/columns only; preserve holiday NaNs so downstream
    # calculations do not invent artificial 0% return days or silently drop US tickers.
    prices = prices.dropna(how="all").dropna(axis=1, how="all")
    return prices


if __name__ == "__main__":
    df = fetch_prices(["AAPL", "MSFT", "SPY"], "2025-01-01", "2025-06-01")
    print(df.columns.tolist())
    print(df.tail(2))
