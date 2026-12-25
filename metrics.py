"""Core return, drawdown, VaR/CVaR, and annualized summary metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """Compute daily simple or log returns."""
    if prices is None or prices.empty:
        return pd.DataFrame()
    if method == "simple":
        return prices.pct_change(fill_method=None).dropna(how="all")
    if method == "log":
        ratio = prices / prices.shift(1)
        return np.log(ratio.where(ratio > 0)).dropna(how="all")
    raise ValueError("method must be 'simple' or 'log'")


def max_drawdown(prices: pd.DataFrame) -> pd.Series:
    """Worst peak-to-trough percentage drop per ticker."""
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    running_peak = prices.cummax()
    drawdowns = prices / running_peak - 1.0
    return drawdowns.min()


def var_cvar(returns: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical 1-period VaR and CVaR (positive loss magnitudes) at confidence level."""
    r = pd.Series(returns).dropna().astype(float)
    if r.empty:
        return float("nan"), float("nan")
    q = float(r.quantile(1.0 - level))
    tail = r[r <= q]
    var_val = -q
    cvar_val = float(-tail.mean()) if not tail.empty else var_val
    return var_val, cvar_val


def summary_metrics(
    prices: pd.DataFrame,
    rf_annual: float = 0.04,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Return annualized return, volatility, Sharpe, Sortino, and max drawdown."""
    cols_out = ["Ann. Return", "Ann. Volatility", "Sharpe", "Sortino", "Max Drawdown"]
    if prices is None or prices.empty or len(prices.columns) == 0:
        return pd.DataFrame(columns=cols_out).rename_axis("Ticker")

    returns = compute_returns(prices, method="simple")
    rf_daily = (1.0 + rf_annual) ** (1.0 / trading_days) - 1.0
    mdd = max_drawdown(prices)

    rows = []
    for col in prices.columns:
        r = returns[col].dropna() if col in returns.columns else pd.Series(dtype=float)
        if len(r) < 2:
            rows.append(
                {
                    "Ticker": col,
                    "Ann. Return": np.nan,
                    "Ann. Volatility": np.nan,
                    "Sharpe": np.nan,
                    "Sortino": np.nan,
                    "Max Drawdown": float(mdd[col]) if col in mdd and np.isfinite(mdd[col]) else np.nan,
                }
            )
            continue

        excess = r - rf_daily
        ann_return = float(r.mean() * trading_days)
        ann_vol = float(r.std(ddof=1) * np.sqrt(trading_days))

        ex_std = float(excess.std(ddof=1))
        sharpe = float((excess.mean() / ex_std) * np.sqrt(trading_days)) if ex_std > 0 else np.nan

        downside = np.minimum(excess, 0.0)
        downside_dev = float(np.sqrt((downside**2).mean()) * np.sqrt(trading_days))
        sortino = float((excess.mean() * trading_days) / downside_dev) if downside_dev > 0 else np.nan

        rows.append(
            {
                "Ticker": col,
                "Ann. Return": ann_return,
                "Ann. Volatility": ann_vol,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max Drawdown": float(mdd[col]) if col in mdd and np.isfinite(mdd[col]) else np.nan,
            }
        )

    return pd.DataFrame(rows).set_index("Ticker").sort_values("Sharpe", ascending=False, na_position="last")


if __name__ == "__main__":
    from data import fetch_prices

    px = fetch_prices(["AAPL", "MSFT", "SPY"], "2024-01-01", "2026-01-01")
    print(summary_metrics(px).round(3))
