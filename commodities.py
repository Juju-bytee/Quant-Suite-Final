"""Gold & Oil commodities desk: spreads, ratios, risk metrics, and projections."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from data import normalize_daily_index
from metrics import var_cvar
from montecarlo import simulate_gbm_paths
from stocks import add_indicators, fetch_ohlcv

GOLD_TICKERS: dict[str, str] = {
    "GC=F": "Gold Futures (COMEX)",
    "GLD": "SPDR Gold Shares ETF",
}

OIL_TICKERS: dict[str, str] = {
    "CL=F": "WTI Crude Futures (NYMEX)",
    "BZ=F": "Brent Crude Futures (ICE)",
    "USO": "United States Oil Fund ETF",
}

ALL_COMMODITY_TICKERS: dict[str, str] = {**GOLD_TICKERS, **OIL_TICKERS}
_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_commodities_ohlcv(start: Any, end: Any) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV DataFrames for Gold & Oil in one batched download (with per-ticker fallback)."""
    syms = list(ALL_COMMODITY_TICKERS.keys())
    data: dict[str, pd.DataFrame] = {}

    try:
        raw = yf.download(syms, start=start, end=end, auto_adjust=True, progress=False, group_by="ticker")
    except Exception:
        raw = pd.DataFrame()

    if raw is not None and not raw.empty and isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(-1))
        for sym in syms:
            sub = None
            if sym in lvl0:
                sub = raw[sym].copy()
            elif sym in lvl1:
                sub = raw.xs(sym, axis=1, level=-1).copy()
            if sub is None or sub.empty or "Close" not in sub.columns:
                continue
            cols = [c for c in _OHLCV_COLS if c in sub.columns]
            sub = sub[cols].dropna(subset=["Close"])
            if sub.empty:
                continue
            for c in _OHLCV_COLS:
                if c not in sub.columns:
                    sub[c] = np.nan
            sub = sub[_OHLCV_COLS]
            sub.index = normalize_daily_index(sub.index)
            sub = sub[sub.index.notna()]
            sub = sub[~sub.index.duplicated(keep="last")].sort_index()
            if not sub.empty:
                data[sym] = add_indicators(sub)

    if not data:
        for sym in syms:
            df = fetch_ohlcv(sym, start, end)
            if df is not None and not df.empty:
                data[sym] = add_indicators(df)
    return data


def commodity_close_panel(ohlcv_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a date-aligned Close price DataFrame without forward-filling holidays."""
    series = {}
    for sym, df in ohlcv_map.items():
        if df is not None and not df.empty and "Close" in df.columns:
            s = df["Close"].astype(float).copy()
            s.index = normalize_daily_index(s.index)
            s = s[s.index.notna()]
            s = s[~s.index.duplicated(keep="last")]
            series[sym] = s
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index().dropna(how="all")


def compute_spreads_and_ratios(close_panel: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute date-aligned Brent-WTI spread (BZ=F - CL=F) and Gold/Oil ratio (GC=F / CL=F)."""
    out: dict[str, pd.Series] = {}

    if {"BZ=F", "CL=F"}.issubset(close_panel.columns):
        aligned_oil = close_panel[["BZ=F", "CL=F"]].dropna()
        if not aligned_oil.empty:
            out["brent_wti_spread"] = aligned_oil["BZ=F"] - aligned_oil["CL=F"]

    if {"GC=F", "CL=F"}.issubset(close_panel.columns):
        aligned_go = close_panel[["GC=F", "CL=F"]].dropna()
        aligned_go = aligned_go[aligned_go["CL=F"] > 0]
        if not aligned_go.empty:
            out["gold_oil_ratio"] = aligned_go["GC=F"] / aligned_go["CL=F"]

    return out


def commodity_equity_correlation(
    comm_close: pd.DataFrame,
    equity_prices: pd.DataFrame | None,
) -> pd.DataFrame:
    """Compute daily return correlation matrix between commodities and unique active equities."""
    if comm_close is None or comm_close.empty:
        return pd.DataFrame()

    c = comm_close.copy()
    c.index = normalize_daily_index(c.index)
    c = c[c.index.notna()]
    c = c[~c.index.duplicated(keep="last")]

    if equity_prices is not None and not equity_prices.empty:
        e = equity_prices.copy()
        e.index = normalize_daily_index(e.index)
        e = e[e.index.notna()]
        e = e[~e.index.duplicated(keep="last")]
        # Drop equity columns already present in commodities (e.g., GLD / USO) to avoid _eq duplicates.
        unique_eq_cols = [col for col in e.columns if col not in c.columns]
        combined = c.join(e[unique_eq_cols], how="inner") if unique_eq_cols else c
    else:
        combined = c

    rets = combined.pct_change(fill_method=None).dropna(how="all")
    if rets.empty or rets.shape[1] < 2:
        return pd.DataFrame()
    return rets.corr()


def compute_commodity_risk_table(
    comm_close: pd.DataFrame,
    benchmark: pd.Series | None = None,
    rf_annual: float = 0.04,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Calculate Ann. Vol, Sharpe, Sortino, Max DD, VaR 95/99, CVaR 95, and Beta vs SPY."""
    if comm_close is None or comm_close.empty:
        return pd.DataFrame()

    bm_rets = None
    if benchmark is not None and not benchmark.empty:
        b = benchmark.astype(float).copy()
        b.index = normalize_daily_index(b.index)
        b = b[b.index.notna()]
        b = b[~b.index.duplicated(keep="last")].sort_index()
        bm_rets = b.pct_change(fill_method=None).dropna()

    rf_daily = (1.0 + rf_annual) ** (1.0 / trading_days) - 1.0
    rows = []
    for col in comm_close.columns:
        px = comm_close[col].dropna().astype(float)
        if len(px) < 5:
            continue
        r = px.pct_change(fill_method=None).dropna()
        excess = r - rf_daily
        ann_ret = float(r.mean() * trading_days)
        ann_vol = float(r.std(ddof=1) * np.sqrt(trading_days))
        ex_std = float(excess.std(ddof=1))
        sharpe = float((excess.mean() / ex_std) * np.sqrt(trading_days)) if ex_std > 0 else np.nan
        downside = np.minimum(excess, 0.0)
        dd_dev = float(np.sqrt((downside**2).mean()) * np.sqrt(trading_days))
        sortino = float((excess.mean() * trading_days) / dd_dev) if dd_dev > 0 else np.nan
        mdd = float((px / px.cummax() - 1.0).min())
        var95, cvar95 = var_cvar(r, 0.95)
        var99, _ = var_cvar(r, 0.99)

        beta = np.nan
        if bm_rets is not None and not bm_rets.empty:
            aligned = pd.concat([r.rename("a"), bm_rets.rename("b")], axis=1).dropna()
            if len(aligned) >= 10 and aligned["b"].var() > 0:
                beta = float(aligned["a"].cov(aligned["b"]) / aligned["b"].var())

        rows.append(
            {
                "Ticker": col,
                "Name": ALL_COMMODITY_TICKERS.get(col, col),
                "Last": float(px.iloc[-1]),
                "Ann. Return": ann_ret,
                "Ann. Vol": ann_vol,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max Drawdown": mdd,
                "VaR 95%": var95,
                "VaR 99%": var99,
                "CVaR 95%": cvar95,
                "Beta vs SPY": beta,
            }
        )
    return pd.DataFrame(rows).set_index("Ticker") if rows else pd.DataFrame()


def project_commodity_prices(
    close: pd.Series,
    horizon_days: int = 90,
    n_paths: int = 1000,
    trading_days: int = 252,
    seed: int = 42,
) -> dict[str, Any]:
    """Build GBM cone (P05/P50/P95) + linear/exp trends calibrated on the trailing 252 sessions."""
    s = close.dropna().astype(float)
    if len(s) < 10:
        return {}
    last_price = float(s.iloc[-1])
    if last_price <= 0 or not np.isfinite(last_price):
        return {}

    # Use the trailing ~1 year consistently across GBM, linear, and exponential trends.
    hist = s.tail(min(len(s), trading_days))
    rets = hist.pct_change(fill_method=None).dropna()
    if len(rets) < 5:
        return {}

    mu_ann = float(rets.mean() * trading_days)
    sigma_ann = float(rets.std(ddof=1) * np.sqrt(trading_days))
    future_idx = pd.bdate_range(start=hist.index[-1], periods=horizon_days + 1)

    paths = simulate_gbm_paths(
        start_price=last_price,
        mu_annual=mu_ann,
        sigma_annual=max(sigma_ann, 1e-6),
        days=horizon_days,
        n_paths=n_paths,
        trading_days=trading_days,
        seed=seed,
    )
    pcts = np.percentile(paths, [5, 50, 95], axis=1)

    x_hist = np.arange(len(hist), dtype=float)
    y_hist = hist.to_numpy(dtype=float)

    slope_lin, intercept_lin = np.polyfit(x_hist, y_hist, 1)
    x_future = np.arange(len(hist) - 1, len(hist) - 1 + horizon_days + 1, dtype=float)
    lin_proj = slope_lin * x_future + intercept_lin
    lin_proj = lin_proj - lin_proj[0] + last_price

    pos_mask = y_hist > 0
    if pos_mask.sum() >= 5:
        slope_log, _ = np.polyfit(x_hist[pos_mask], np.log(y_hist[pos_mask]), 1)
        exp_proj = last_price * np.exp(slope_log * (x_future - x_future[0]))
    else:
        exp_proj = lin_proj.copy()

    return {
        "future_index": future_idx,
        "paths": paths,
        "p05": pcts[0],
        "p50": pcts[1],
        "p95": pcts[2],
        "linear": lin_proj,
        "exponential": exp_proj,
        "last_price": last_price,
        "mu_annual": mu_ann,
        "sigma_annual": sigma_ann,
        "horizon_days": horizon_days,
    }
