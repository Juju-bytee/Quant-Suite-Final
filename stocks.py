"""Stock-level data fetching and technical indicator helpers for Quant Suite."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import yfinance as yf

WATCHLIST_PRESETS: dict[str, str] = {
    "Mega-Cap Tech": "AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, NFLX",
    "Semiconductors": "NVDA, AMD, AVGO, TSM, QCOM, ASML, MU, INTC",
    "S&P Leaders (12)": "AAPL, MSFT, NVDA, JPM, LLY, XOM, COST, V, UNH, HD, BRK-B, SPY",
    "Financials & Payments": "JPM, GS, MS, BAC, V, MA, BLK, BRK-B",
    "Healthcare & Biotech": "LLY, UNH, JNJ, ABBV, MRK, TMO, PFE, XLV",
    "Energy & Industrials": "XOM, CVX, COP, CAT, DE, HON, LMT, FCX",
    "Defensive & Dividend": "PG, KO, PEP, JNJ, O, XLU, XLP, TLT",
    "Global ETFs & Macro": "SPY, QQQ, IWM, EFA, EEM, TLT, GLD, USO",
}


def all_preset_tickers() -> list[str]:
    """Return all unique stock and ETF tickers across presets in stable order."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for csv in WATCHLIST_PRESETS.values():
        for tok in csv.split(","):
            sym = tok.strip().upper()
            if sym and sym not in seen_set:
                seen_set.add(sym)
                seen.append(sym)
    return seen

_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def safe_href(url: Any) -> str:
    """Allow only http/https external URLs; return '' for invalid or unsafe schemes."""
    if not url:
        return ""
    s = str(url).strip()
    try:
        parsed = urlparse(s)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return s
    except Exception:
        return ""
    return ""


def fetch_ohlcv(ticker: str, start: Any, end: Any) -> pd.DataFrame:
    """Download OHLCV data for a single ticker via yfinance."""
    sym = str(ticker).strip().upper()
    if not sym:
        return pd.DataFrame(columns=_OHLCV_COLS)

    try:
        raw = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame(columns=_OHLCV_COLS)

    if raw is None or raw.empty:
        return pd.DataFrame(columns=_OHLCV_COLS)

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(-1)
        if sym in lvl1:
            df = raw.xs(sym, axis=1, level=-1)
        elif sym in lvl0:
            df = raw.xs(sym, axis=1, level=0)
        else:
            df = raw.copy()
            df.columns = [c[0] for c in df.columns]
    else:
        df = raw.copy()

    cols = [c for c in _OHLCV_COLS if c in df.columns]
    if "Close" not in cols:
        return pd.DataFrame(columns=_OHLCV_COLS)

    out = df[cols].copy()
    for c in _OHLCV_COLS:
        if c not in out.columns:
            out[c] = np.nan

    out = out[_OHLCV_COLS].dropna(subset=["Close"])
    idx = pd.DatetimeIndex(pd.to_datetime(out.index, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[out.index.notna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of OHLCV DataFrame with SMA, Bollinger, RSI-14, and MACD columns."""
    out = df.copy()
    if out.empty or "Close" not in out.columns:
        return out

    close = out["Close"].astype(float)

    out["SMA20"] = close.rolling(20).mean()
    out["SMA50"] = close.rolling(50).mean()
    out["SMA200"] = close.rolling(200).mean()

    bb_std = close.rolling(20).std(ddof=0)
    out["BB_MID"] = out["SMA20"]
    out["BB_UPPER"] = out["BB_MID"] + 2.0 * bb_std
    out["BB_LOWER"] = out["BB_MID"] - 2.0 * bb_std

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(loss != 0.0, np.where(gain > 0.0, 100.0, 50.0))
    rsi.iloc[:1] = np.nan
    out["RSI14"] = rsi

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]
    return out


def _fmt_epoch_or_date(val: Any, include_time: bool = False) -> tuple[str | None, float]:
    """Return (formatted UTC string or None, unix timestamp float)."""
    if val is None or isinstance(val, bool):
        return None, 0.0
    if isinstance(val, (list, tuple)):
        if not val:
            return None, 0.0
        val = val[0]
    try:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val):
            dt = datetime.fromtimestamp(float(val), tz=timezone.utc)
            fmt = "%Y-%m-%d %H:%M" if include_time else "%Y-%m-%d"
            return dt.strftime(fmt), dt.timestamp()
        if hasattr(val, "strftime"):
            if isinstance(val, datetime):
                dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
                fmt = "%Y-%m-%d %H:%M" if include_time else "%Y-%m-%d"
                return dt.strftime(fmt), dt.timestamp()
            return val.strftime("%Y-%m-%d"), 0.0
        s = str(val).strip()
        if not s:
            return None, 0.0
        iso = s.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            fmt = "%Y-%m-%d %H:%M" if include_time else "%Y-%m-%d"
            return dt.strftime(fmt), dt.timestamp()
        except Exception:
            return s[:10], 0.0
    except Exception:
        return None, 0.0


def _num_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def compute_dividend_yield(info: dict[str, Any], current_price: float | None) -> float | None:
    """Compute dividend yield as a decimal fraction without magnitude-guessing heuristics."""
    div_rate = _num_or_none(info.get("dividendRate")) or _num_or_none(info.get("trailingAnnualDividendRate"))
    if div_rate is not None and current_price is not None and current_price > 0:
        return div_rate / current_price
    div_raw = _num_or_none(info.get("dividendYield"))
    if div_raw is not None:
        # yfinance >= 0.2.5x reports dividendYield in percent points (e.g., 0.44 for 0.44%).
        return div_raw / 100.0
    return None


def fetch_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch normalized fundamental metadata from yfinance Ticker.info and calendar."""
    sym = str(ticker).strip().upper()
    empty: dict[str, Any] = {
        "ticker": sym,
        "name": None,
        "quote_type": None,
        "currency": "USD",
        "market_cap": None,
        "trailing_pe": None,
        "forward_pe": None,
        "dividend_yield": None,
        "sector": None,
        "industry": None,
        "week52_high": None,
        "week52_low": None,
        "current_price": None,
        "ex_dividend_date": None,
        "earnings_date": None,
    }
    if not sym:
        return empty

    try:
        tkr = yf.Ticker(sym)
        info = tkr.info or {}
    except Exception:
        return empty

    current_price = _num_or_none(info.get("currentPrice"))
    if current_price is None:
        current_price = _num_or_none(info.get("regularMarketPrice"))

    div_yield = compute_dividend_yield(info, current_price)
    ex_div, _ = _fmt_epoch_or_date(info.get("exDividendDate"))
    earnings, _ = _fmt_epoch_or_date(info.get("earningsDate") or info.get("earningsTimestamp"))

    quote_type = info.get("quoteType") or None
    is_etf = str(quote_type or "").upper() == "ETF"

    if (not earnings or not ex_div) and not is_etf:
        try:
            cal = tkr.calendar
            if isinstance(cal, dict):
                if not earnings and "Earnings Date" in cal:
                    earnings, _ = _fmt_epoch_or_date(cal.get("Earnings Date"))
                if not ex_div and "Ex-Dividend Date" in cal:
                    ex_div, _ = _fmt_epoch_or_date(cal.get("Ex-Dividend Date"))
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                if not earnings and "Earnings Date" in cal.index:
                    earnings, _ = _fmt_epoch_or_date(cal.loc["Earnings Date"].iloc[0])
                if not ex_div and "Ex-Dividend Date" in cal.index:
                    ex_div, _ = _fmt_epoch_or_date(cal.loc["Ex-Dividend Date"].iloc[0])
        except Exception:
            pass

    sector = info.get("sector") or ("ETF / Index" if is_etf else None)

    return {
        "ticker": sym,
        "name": info.get("shortName") or info.get("longName") or None,
        "quote_type": quote_type,
        "currency": info.get("currency") or "USD",
        "market_cap": _num_or_none(info.get("marketCap")),
        "trailing_pe": _num_or_none(info.get("trailingPE")),
        "forward_pe": _num_or_none(info.get("forwardPE")),
        "dividend_yield": div_yield,
        "sector": sector,
        "industry": info.get("industry") or None,
        "week52_high": _num_or_none(info.get("fiftyTwoWeekHigh")),
        "week52_low": _num_or_none(info.get("fiftyTwoWeekLow")),
        "current_price": current_price,
        "ex_dividend_date": ex_div,
        "earnings_date": earnings,
    }


def fetch_news(ticker: str, limit: int = 8) -> list[dict[str, Any]]:
    """Fetch recent news headlines with full UTC timestamps and safe URL validation."""
    sym = str(ticker).strip().upper()
    if not sym:
        return []

    try:
        raw_items = yf.Ticker(sym).news or []
    except Exception:
        return []

    items: list[dict[str, Any]] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        content = entry.get("content") if isinstance(entry.get("content"), dict) else {}
        title = entry.get("title") or content.get("title") or ""
        if not title:
            continue

        provider = content.get("provider") if isinstance(content.get("provider"), dict) else {}
        publisher = entry.get("publisher") or provider.get("displayName") or "—"

        click = content.get("clickThroughUrl") if isinstance(content.get("clickThroughUrl"), dict) else {}
        canon = content.get("canonicalUrl") if isinstance(content.get("canonicalUrl"), dict) else {}
        link = safe_href(entry.get("link") or click.get("url") or canon.get("url") or "")

        pub_str, ts = _fmt_epoch_or_date(entry.get("providerPublishTime"), include_time=True)
        if not pub_str:
            pub_str, ts = _fmt_epoch_or_date(content.get("pubDate"), include_time=True)

        items.append(
            {
                "title": str(title),
                "publisher": str(publisher),
                "link": link,
                "published": pub_str or "",
                "ts": ts,
            }
        )
        if len(items) >= limit:
            break

    return items


def fetch_sector_map(tickers: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Lightweight sector lookup (skips calendar calls)."""
    mapping: dict[str, str] = {}
    for t in tickers:
        sym = str(t).strip().upper()
        if not sym:
            continue
        try:
            info = yf.Ticker(sym).info or {}
        except Exception:
            info = {}
        sector = info.get("sector")
        if sector:
            mapping[sym] = str(sector)
        elif str(info.get("quoteType") or "").upper() == "ETF":
            mapping[sym] = "ETF / Index"
        else:
            mapping[sym] = "Unknown"
    return mapping
