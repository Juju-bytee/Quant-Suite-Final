"""Geometric Brownian Motion (GBM) Monte Carlo portfolio simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from metrics import compute_returns


def simulate_gbm_paths(
    start_price: float,
    mu_annual: float,
    sigma_annual: float,
    days: int = 252,
    n_paths: int = 2000,
    trading_days: int = 252,
    seed: int = 42,
) -> np.ndarray:
    """Simulate Geometric Brownian Motion price paths. Returns shape (days + 1, n_paths)."""
    if start_price <= 0 or not np.isfinite(start_price):
        raise ValueError("start_price must be a positive finite number.")
    days_i = max(1, int(days))
    n_i = max(1, int(n_paths))
    sigma = max(float(sigma_annual), 0.0)
    mu = float(mu_annual)

    dt = 1.0 / trading_days
    rng = np.random.default_rng(seed)

    # Drift in log-price space accounts for Jensen's inequality (-0.5 * sigma^2).
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    shocks = rng.standard_normal((days_i, n_i))
    log_returns = drift + diffusion * shocks

    paths = np.empty((days_i + 1, n_i), dtype=float)
    paths[0] = float(start_price)
    paths[1:] = float(start_price) * np.exp(np.cumsum(log_returns, axis=0))
    return paths


def portfolio_monte_carlo(
    prices: pd.DataFrame,
    weights: np.ndarray,
    days: int = 252,
    n_paths: int = 2000,
    trading_days: int = 252,
    drift_override_annual: float | None = None,
    seed: int = 42,
    start_value: float = 100.0,
) -> dict:
    """Simulate future portfolio value paths and summary percentiles."""
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0 or not np.isfinite(w_sum):
        raise ValueError("weights must sum to a positive finite number.")
    w = w / w_sum

    returns = compute_returns(prices, method="simple").dropna()
    if returns.empty or len(returns) < 2:
        raise ValueError("Need at least 2 overlapping return rows for Monte Carlo simulation.")

    port_daily = returns.values @ w
    mu_hist = float(port_daily.mean() * trading_days)
    sigma_hist = float(port_daily.std(ddof=1) * np.sqrt(trading_days))
    mu_used = mu_hist if drift_override_annual is None else float(drift_override_annual)

    start_val = float(start_value)
    paths = simulate_gbm_paths(
        start_price=start_val,
        mu_annual=mu_used,
        sigma_annual=sigma_hist,
        days=days,
        n_paths=n_paths,
        trading_days=trading_days,
        seed=seed,
    )

    terminal = paths[-1]
    pcts = np.percentile(paths, [5, 50, 95], axis=1)

    return {
        "paths": paths,
        "p05": pcts[0],
        "p50": pcts[1],
        "p95": pcts[2],
        "terminal_mean": float(terminal.mean()),
        "terminal_median": float(np.median(terminal)),
        "prob_loss": float((terminal < start_val).mean()),
        "mu_used": mu_used,
        "sigma_used": sigma_hist,
    }


def simulate_scenario_paths(
    prices: pd.DataFrame,
    weights: np.ndarray,
    days: int = 252,
    n_paths: int = 2000,
    trading_days: int = 252,
    start_value: float = 100_000.0,
    monthly_contribution: float = 0.0,
    drift_shift_annual: float = 0.0,
    vol_multiplier: float = 1.0,
    inflation_annual: float = 0.0,
    goal_value: float | None = None,
    seed: int = 42,
) -> dict:
    """Interactive GBM simulator with contributions, stress shifts, inflation, and goal odds."""
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0 or not np.isfinite(w_sum):
        raise ValueError("weights must sum to a positive finite number.")
    w = w / w_sum

    returns = compute_returns(prices, method="simple").dropna()
    if returns.empty or len(returns) < 2:
        raise ValueError("Need at least 2 overlapping return rows for Monte Carlo simulation.")

    days_i = max(1, int(days))
    n_i = max(1, int(n_paths))
    port_daily = returns.values @ w
    mu_hist = float(port_daily.mean() * trading_days)
    sigma_hist = float(port_daily.std(ddof=1) * np.sqrt(trading_days))

    mu_used = mu_hist + float(drift_shift_annual)
    sigma_used = max(sigma_hist * float(vol_multiplier), 0.0)
    contrib = max(float(monthly_contribution), 0.0)
    infl = max(float(inflation_annual), 0.0)
    start_val = float(start_value)

    dt = 1.0 / trading_days
    rng = np.random.default_rng(seed)
    drift = (mu_used - 0.5 * sigma_used**2) * dt
    diffusion = sigma_used * np.sqrt(dt)
    shocks = rng.standard_normal((days_i, n_i))
    gross = np.exp(drift + diffusion * shocks)

    paths = np.empty((days_i + 1, n_i), dtype=float)
    paths[0] = start_val
    contributed = np.empty(days_i + 1, dtype=float)
    contributed[0] = start_val

    if contrib <= 0.0:
        paths[1:] = start_val * np.cumprod(gross, axis=0)
        contributed[1:] = start_val
    else:
        for t in range(1, days_i + 1):
            add = contrib if (t % 21 == 0) else 0.0
            paths[t] = paths[t - 1] * gross[t - 1] + add
            contributed[t] = contributed[t - 1] + add

    if infl > 0.0:
        t_years = np.arange(days_i + 1, dtype=float) / trading_days
        deflator = (1.0 + infl) ** t_years
        paths = paths / deflator[:, None]
        contributed = contributed / deflator

    pcts = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    terminal = paths[-1]
    principal_end = float(contributed[-1])
    var95 = float(np.percentile(terminal, 5))
    tail = terminal[terminal <= var95]
    cvar95 = float(tail.mean()) if len(tail) else var95
    prob_loss = float((terminal < principal_end).mean())
    prob_goal = float((terminal >= float(goal_value)).mean()) if (goal_value is not None and goal_value > 0) else None

    return {
        "paths": paths,
        "contributed": contributed,
        "p05": pcts[0],
        "p25": pcts[1],
        "p50": pcts[2],
        "p75": pcts[3],
        "p95": pcts[4],
        "terminal_mean": float(terminal.mean()),
        "terminal_median": float(np.median(terminal)),
        "var95": var95,
        "cvar95": cvar95,
        "principal_end": principal_end,
        "prob_loss": prob_loss,
        "prob_goal": prob_goal,
        "mu_hist": mu_hist,
        "sigma_hist": sigma_hist,
        "mu_used": mu_used,
        "sigma_used": sigma_used,
    }


if __name__ == "__main__":
    from data import fetch_prices
    from frontier import optimal_portfolios, simulate_portfolios

    tickers = ["AAPL", "MSFT", "SPY"]
    px = fetch_prices(tickers, "2024-01-01", "2026-01-01")
    sim_df, w_sim = simulate_portfolios(px, n_portfolios=5000)
    best = optimal_portfolios(sim_df, w_sim, list(px.columns))

    w_max = np.array([best["max_sharpe"]["Weights"][t] for t in px.columns])
    mc = portfolio_monte_carlo(px, w_max, days=252, n_paths=2000)
    print(
        {
            "mu_used": round(mc["mu_used"], 3),
            "sigma_used": round(mc["sigma_used"], 3),
            "terminal_median": round(mc["terminal_median"], 2),
            "prob_loss": round(mc["prob_loss"], 3),
        }
    )
