"""Efficient frontier simulation and exact PyPortfolioOpt optimization."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models

from metrics import compute_returns


def portfolio_performance(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf_annual: float = 0.04,
    trading_days: int = 252,
) -> tuple[float, float, float]:
    """Return annualized (return, volatility, Sharpe ratio) for a weight vector."""
    w = np.asarray(weights, dtype=float)
    ann_return = float(np.dot(w, mean_returns.values * trading_days))
    var = float(w.T @ (cov_matrix.values * trading_days) @ w)
    ann_vol = float(np.sqrt(max(var, 0.0)))
    sharpe = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else np.nan
    return ann_return, ann_vol, sharpe


def simulate_portfolios(
    prices: pd.DataFrame,
    n_portfolios: int = 10000,
    rf_annual: float = 0.04,
    trading_days: int = 252,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample random long-only portfolios using a Dirichlet distribution."""
    returns = compute_returns(prices, method="simple").dropna()
    if returns.empty or returns.shape[1] == 0:
        empty_df = pd.DataFrame(columns=["Return", "Volatility", "Sharpe"])
        return empty_df, np.empty((0, len(prices.columns)))

    mean_returns = returns.mean()
    cov_matrix = returns.cov()

    rng = np.random.default_rng(seed)
    n_assets = returns.shape[1]
    weights = rng.dirichlet(np.ones(n_assets), size=int(n_portfolios))

    ann_cov = cov_matrix.values * trading_days
    ann_mu = mean_returns.values * trading_days

    port_returns = weights @ ann_mu
    port_vars = np.sum((weights @ ann_cov) * weights, axis=1)
    port_vols = np.sqrt(np.maximum(port_vars, 0.0))
    port_sharpes = np.full_like(port_vols, np.nan, dtype=float)
    np.divide(port_returns - rf_annual, port_vols, out=port_sharpes, where=port_vols > 0)

    results = pd.DataFrame(
        {
            "Return": port_returns,
            "Volatility": port_vols,
            "Sharpe": port_sharpes,
        }
    )
    return results, weights


def optimal_portfolios(results: pd.DataFrame, weights: np.ndarray, tickers: list[str]) -> dict:
    """Extract Max Sharpe and Min Volatility portfolio summaries."""
    if results is None or results.empty or len(weights) == 0:
        raise ValueError("No simulated portfolios available to rank.")

    valid_sharpe = results["Sharpe"].dropna()
    valid_vol = results["Volatility"].dropna()
    if valid_vol.empty:
        raise ValueError("All simulated portfolio volatilities are NaN.")

    min_vol_idx = int(valid_vol.idxmin())
    max_sharpe_idx = int(valid_sharpe.idxmax()) if not valid_sharpe.empty else min_vol_idx

    def _pack(idx: int) -> dict:
        row = results.loc[idx]
        alloc = {t: float(w) for t, w in zip(tickers, weights[idx])}
        return {
            "Return": float(row["Return"]),
            "Volatility": float(row["Volatility"]),
            "Sharpe": float(row["Sharpe"]),
            "Weights": alloc,
        }

    return {
        "max_sharpe": _pack(max_sharpe_idx),
        "min_vol": _pack(min_vol_idx),
    }


def pypfopt_optimal_portfolios(
    prices: pd.DataFrame,
    rf_annual: float = 0.04,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    use_shrinkage: bool = True,
    compounding: bool = False,
) -> dict:
    """Compute exact Max Sharpe and Min Volatility portfolios via PyPortfolioOpt.

    Uses arithmetic mean historical returns (compounding=False) by default to match
    simulate_portfolios() and metrics.summary_metrics(). Falls back cleanly to Min Vol
    when expected returns cannot support Max Sharpe (e.g., all returns <= rf_annual).
    """
    clean = prices.dropna(how="all").dropna(axis=1, how="all")
    # Align rows cleanly across columns that have overlapping history.
    clean = clean.dropna(how="any")
    if clean.empty or clean.shape[0] < 2 or clean.shape[1] < 2:
        raise ValueError("Need at least 2 tickers and 2 overlapping price rows for optimization.")

    n_assets = clean.shape[1]
    lo, hi = float(weight_bounds[0]), float(weight_bounds[1])
    if n_assets * hi < 1.0 - 1e-9:
        hi = 1.0 / n_assets
    if n_assets * lo > 1.0 + 1e-9:
        lo = 0.0
    bounds = (lo, hi)

    mu = expected_returns.mean_historical_return(clean, frequency=252, compounding=compounding)
    cov = (
        risk_models.CovarianceShrinkage(clean, frequency=252).ledoit_wolf()
        if use_shrinkage
        else risk_models.sample_cov(clean, frequency=252)
    )
    cov = risk_models.fix_nonpositive_semidefinite(cov)

    ef_v = EfficientFrontier(mu, cov, weight_bounds=bounds)
    ef_v.min_volatility()
    w_v = pd.Series(ef_v.clean_weights()).reindex(clean.columns).fillna(0.0)
    ret_v, vol_v, sh_v = ef_v.portfolio_performance(risk_free_rate=rf_annual)

    try:
        ef_s = EfficientFrontier(mu, cov, weight_bounds=bounds)
        ef_s.max_sharpe(risk_free_rate=rf_annual)
        w_s = pd.Series(ef_s.clean_weights()).reindex(clean.columns).fillna(0.0)
        ret_s, vol_s, sh_s = ef_s.portfolio_performance(risk_free_rate=rf_annual)
    except Exception:
        w_s, ret_s, vol_s, sh_s = w_v, ret_v, vol_v, sh_v

    return {
        "max_sharpe": {"Return": float(ret_s), "Volatility": float(vol_s), "Sharpe": float(sh_s), "Weights": w_s.to_dict()},
        "min_vol": {"Return": float(ret_v), "Volatility": float(vol_v), "Sharpe": float(sh_v), "Weights": w_v.to_dict()},
    }


def compute_frontier_curve(
    prices: pd.DataFrame,
    rf_annual: float = 0.04,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    use_shrinkage: bool = True,
    compounding: bool = False,
    n_points: int = 24,
) -> pd.DataFrame:
    """Trace the exact long-only efficient frontier across feasible target returns."""
    clean = prices.dropna(how="all").dropna(axis=1, how="all").dropna(how="any")
    if clean.empty or clean.shape[0] < 2 or clean.shape[1] < 2:
        return pd.DataFrame(columns=["Return", "Volatility", "Sharpe"])

    n_assets = clean.shape[1]
    lo, hi = float(weight_bounds[0]), float(weight_bounds[1])
    if n_assets * hi < 1.0 - 1e-9:
        hi = 1.0 / n_assets
    if n_assets * lo > 1.0 + 1e-9:
        lo = 0.0
    bounds = (lo, hi)

    mu = expected_returns.mean_historical_return(clean, frequency=252, compounding=compounding)
    cov = (
        risk_models.CovarianceShrinkage(clean, frequency=252).ledoit_wolf()
        if use_shrinkage
        else risk_models.sample_cov(clean, frequency=252)
    )
    cov = risk_models.fix_nonpositive_semidefinite(cov)

    try:
        ef_mv = EfficientFrontier(mu, cov, weight_bounds=bounds)
        ef_mv.min_volatility()
        ret_min, _, _ = ef_mv.portfolio_performance(risk_free_rate=rf_annual)
    except Exception:
        return pd.DataFrame(columns=["Return", "Volatility", "Sharpe"])

    ret_max = float(np.nanmax(mu.to_numpy(float)))
    if not np.isfinite(ret_min) or not np.isfinite(ret_max) or ret_max <= ret_min + 1e-6:
        return pd.DataFrame(columns=["Return", "Volatility", "Sharpe"])

    # Shrink upper target slightly so tight weight bounds stay feasible
    targets = np.linspace(ret_min, ret_max - 1e-4, max(6, int(n_points)))
    rows = []
    for tgt in targets:
        try:
            ef_t = EfficientFrontier(mu, cov, weight_bounds=bounds)
            ef_t.efficient_return(target_return=float(tgt))
            r_, v_, s_ = ef_t.portfolio_performance(risk_free_rate=rf_annual)
            if np.isfinite(r_) and np.isfinite(v_):
                rows.append({"Return": float(r_), "Volatility": float(v_), "Sharpe": float(s_)})
        except Exception:
            continue
    return pd.DataFrame(rows)


def solve_target_return_portfolio(
    prices: pd.DataFrame,
    target_return: float,
    rf_annual: float = 0.04,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    use_shrinkage: bool = True,
    compounding: bool = False,
) -> dict | None:
    """Solve minimum-volatility weights for a requested annual target return."""
    clean = prices.dropna(how="all").dropna(axis=1, how="all").dropna(how="any")
    if clean.empty or clean.shape[0] < 2 or clean.shape[1] < 2:
        return None
    n_assets = clean.shape[1]
    lo, hi = float(weight_bounds[0]), float(weight_bounds[1])
    if n_assets * hi < 1.0 - 1e-9:
        hi = 1.0 / n_assets
    if n_assets * lo > 1.0 + 1e-9:
        lo = 0.0
    bounds = (lo, hi)

    mu = expected_returns.mean_historical_return(clean, frequency=252, compounding=compounding)
    cov = (
        risk_models.CovarianceShrinkage(clean, frequency=252).ledoit_wolf()
        if use_shrinkage
        else risk_models.sample_cov(clean, frequency=252)
    )
    cov = risk_models.fix_nonpositive_semidefinite(cov)
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=bounds)
        ef.efficient_return(target_return=float(target_return))
        w = pd.Series(ef.clean_weights()).reindex(clean.columns).fillna(0.0)
        r_, v_, s_ = ef.portfolio_performance(risk_free_rate=rf_annual)
        return {"Return": float(r_), "Volatility": float(v_), "Sharpe": float(s_), "Weights": w.to_dict()}
    except Exception:
        return None


if __name__ == "__main__":
    from data import fetch_prices

    tickers = ["AAPL", "MSFT", "SPY"]
    px = fetch_prices(tickers, "2024-01-01", "2026-01-01")
    sim_df, w_sim = simulate_portfolios(px, n_portfolios=5000)
    best = optimal_portfolios(sim_df, w_sim, list(px.columns))

    for name, info in best.items():
        print(f"\n--- {name} ---")
        print({k: round(v, 3) for k, v in info.items() if k != "Weights"})
        print("Weights:", {k: round(v, 3) for k, v in info["Weights"].items()})
