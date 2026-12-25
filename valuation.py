"""Equity research tearsheet: DCF valuation, comps table, and analyst brief."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from stocks import compute_dividend_yield, safe_href


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def _norm_label(label: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(label).strip().lower())


def _sort_cols_newest_first(df: pd.DataFrame) -> pd.DataFrame:
    """Sort date-like columns newest-first while placing unparseable/NaT headers last."""
    try:
        col_dates = pd.to_datetime(df.columns, errors="coerce")
        if col_dates.notna().any():
            order = pd.Series(col_dates, index=range(len(df.columns))).sort_values(
                ascending=False, na_position="last"
            ).index.tolist()
            return df.iloc[:, order]
    except Exception:
        pass
    return df


def _latest_row_value(df: pd.DataFrame | None, candidates: tuple[str, ...]) -> float | None:
    """Return the latest non-null finite value matching any candidate row alias."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    norm_idx: dict[str, Any] = {}
    for idx_label in df.index:
        norm_idx.setdefault(_norm_label(idx_label), idx_label)

    work = _sort_cols_newest_first(df)
    for name in candidates:
        key = _norm_label(name)
        if key in norm_idx:
            row = work.loc[norm_idx[key]]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for raw in row:
                val = _safe_float(raw)
                if val is not None:
                    return val
    return None


def _sum_recent_quarters(df: pd.DataFrame | None, candidates: tuple[str, ...], n: int = 4) -> float | None:
    """Sum the most recent n contiguous quarterly finite values (TTM)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    norm_idx: dict[str, Any] = {}
    for idx_label in df.index:
        norm_idx.setdefault(_norm_label(idx_label), idx_label)

    work = _sort_cols_newest_first(df)
    col_dates = pd.to_datetime(work.columns, errors="coerce")

    for name in candidates:
        key = _norm_label(name)
        if key in norm_idx:
            row = work.loc[norm_idx[key]]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            picks: list[tuple[pd.Timestamp | None, float]] = []
            for pos, raw in enumerate(row):
                val = _safe_float(raw)
                if val is not None:
                    dt = col_dates[pos] if pos < len(col_dates) and pd.notna(col_dates[pos]) else None
                    picks.append((dt, val))
                if len(picks) == n:
                    break
            if len(picks) < n:
                continue
            # Validate roughly contiguous quarters when dates are available (<=130 days gap).
            dts = [p[0] for p in picks if p[0] is not None]
            if len(dts) == n:
                gaps = [(dts[i] - dts[i + 1]).days for i in range(n - 1)]
                if any(g > 130 or g < 45 for g in gaps):
                    continue
            return float(sum(p[1] for p in picks))
    return None


_FCF_ALIASES = ("Free Cash Flow", "FreeCashFlow")
_OCF_ALIASES = (
    "Operating Cash Flow",
    "Cash Flow From Continuing Operating Activities",
    "Total Cash From Operating Activities",
    "Net Cash Provided By Operating Activities",
    "Cash Flows From Operating Activities",
)
_CAPEX_ALIASES = (
    "Capital Expenditure",
    "Capital Expenditures",
    "Purchase Of PPE",
    "Additions To Property Plant And Equipment",
    "Investments In Property Plant And Equipment",
    "Capital Expenditure Reported",
)
_EQUITY_ALIASES = (
    "Stockholders Equity",
    "Total Stockholder Equity",
    "Total Equity Gross Minority Interest",
    "Common Stock Equity",
)


def _extract_fcf_from_cf(cf: pd.DataFrame | None, quarterly: bool = False) -> float | None:
    getter = _sum_recent_quarters if quarterly else _latest_row_value
    val = getter(cf, _FCF_ALIASES)
    if val is not None:
        return val
    ocf = getter(cf, _OCF_ALIASES)
    capex = getter(cf, _CAPEX_ALIASES)
    if ocf is not None and capex is not None:
        return ocf + capex if capex < 0 else ocf - capex
    return None


def fetch_valuation_snapshot(ticker: str, include_statements: bool = True) -> dict[str, Any]:
    """Fetch profile, multiples, and (optionally) financial statement lines for DCF."""
    sym = str(ticker).strip().upper()
    empty: dict[str, Any] = {
        "ticker": sym,
        "name": sym,
        "quote_type": None,
        "currency": "USD",
        "financial_currency": "USD",
        "sector": None,
        "industry": None,
        "is_etf": False,
        "exchange": None,
        "city": None,
        "state": None,
        "country": None,
        "employees": None,
        "website": "",
        "business_summary": None,
        "enterprise_value": None,
        "dividend_yield": None,
        "week52_high": None,
        "week52_low": None,
        "day_change_pct": None,
        "current_price": None,
        "shares": None,
        "market_cap": None,
        "fcf": None,
        "revenue": None,
        "cash": None,
        "total_debt": None,
        "beta": None,
        "trailing_pe": None,
        "forward_pe": None,
        "ev_ebitda": None,
        "ps": None,
        "pb": None,
        "gross_margin": None,
        "operating_margin": None,
        "net_margin": None,
        "roe": None,
        "debt_to_equity": None,
    }
    if not sym:
        return empty

    try:
        tkr = yf.Ticker(sym)
        info = tkr.info or {}
    except Exception:
        return empty

    quote_type = info.get("quoteType") or ""
    is_etf = quote_type.upper() == "ETF"
    currency = info.get("currency") or "USD"
    fin_currency = info.get("financialCurrency") or currency

    price = _safe_float(info.get("currentPrice"))
    if price is None:
        price = _safe_float(info.get("regularMarketPrice"))
    prev_close = _safe_float(info.get("previousClose"))
    if prev_close is None:
        prev_close = _safe_float(info.get("regularMarketPreviousClose"))

    # Derive day change directly from price / previousClose (avoid magnitude-guessing heuristics).
    day_chg_pct: float | None = None
    if price is not None and prev_close is not None and prev_close > 0:
        day_chg_pct = (price / prev_close) - 1.0
    else:
        chg_raw = _safe_float(info.get("regularMarketChangePercent"))
        if chg_raw is not None:
            day_chg_pct = chg_raw / 100.0

    div_yield = compute_dividend_yield(info, price)

    fcf = _safe_float(info.get("freeCashflow"))
    revenue = _safe_float(info.get("totalRevenue"))
    cash = _safe_float(info.get("totalCash"))
    debt = _safe_float(info.get("totalDebt"))
    de_ratio: float | None = None

    if include_statements and not is_etf:
        cf = bs = fin = None
        if fcf is None:
            try:
                cf = tkr.cashflow
            except Exception:
                cf = None
            fcf = _extract_fcf_from_cf(cf, quarterly=False)
        if fcf is None:
            try:
                ttm_cf = tkr.ttm_cashflow
            except Exception:
                ttm_cf = None
            fcf = _extract_fcf_from_cf(ttm_cf, quarterly=False)
        if fcf is None:
            try:
                q_cf = tkr.quarterly_cashflow
            except Exception:
                q_cf = None
            fcf = _extract_fcf_from_cf(q_cf, quarterly=True)

        if revenue is None:
            try:
                fin = tkr.financials
            except Exception:
                fin = None
            revenue = _latest_row_value(fin, ("Total Revenue", "Revenue"))

        if cash is None or debt is None or info.get("debtToEquity") is None:
            try:
                bs = tkr.balance_sheet
            except Exception:
                bs = None
            if cash is None:
                cash = _latest_row_value(bs, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"))
            if debt is None:
                debt = _latest_row_value(bs, ("Total Debt", "Long Term Debt"))
            if debt is not None and bs is not None:
                eq = _latest_row_value(bs, _EQUITY_ALIASES)
                if eq is not None and eq != 0:
                    de_ratio = debt / eq

    if de_ratio is None:
        de_raw = _safe_float(info.get("debtToEquity"))
        if de_raw is not None:
            # yfinance debtToEquity is reported as a percentage (e.g., 145.2 for 1.45x).
            de_ratio = de_raw / 100.0

    mcap = _safe_float(info.get("marketCap"))
    shares = _safe_float(info.get("sharesOutstanding"))
    if shares is None:
        shares = _safe_float(info.get("impliedSharesOutstanding"))
    if shares is None and mcap is not None and price is not None and price > 0:
        shares = mcap / price

    emp_raw = _safe_float(info.get("fullTimeEmployees"))
    employees = int(emp_raw) if emp_raw is not None and emp_raw > 0 else None

    return {
        "ticker": sym,
        "name": info.get("shortName") or info.get("longName") or sym,
        "quote_type": quote_type or None,
        "currency": currency,
        "financial_currency": fin_currency,
        "sector": info.get("sector") or ("ETF / Index" if is_etf else None),
        "industry": info.get("industry") or None,
        "is_etf": is_etf,
        "exchange": info.get("fullExchangeName") or info.get("exchange") or None,
        "city": info.get("city") or None,
        "state": info.get("state") or None,
        "country": info.get("country") or None,
        "employees": employees,
        "website": safe_href(info.get("website") or ""),
        "business_summary": info.get("longBusinessSummary") or None,
        "enterprise_value": _safe_float(info.get("enterpriseValue")),
        "dividend_yield": div_yield,
        "week52_high": _safe_float(info.get("fiftyTwoWeekHigh")),
        "week52_low": _safe_float(info.get("fiftyTwoWeekLow")),
        "day_change_pct": day_chg_pct,
        "current_price": price,
        "shares": shares,
        "market_cap": mcap,
        "fcf": fcf,
        "revenue": revenue,
        "cash": cash,
        "total_debt": debt,
        "beta": _safe_float(info.get("beta")),
        "trailing_pe": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "ev_ebitda": _safe_float(info.get("enterpriseToEbitda")),
        "ps": _safe_float(info.get("priceToSalesTrailing12Months")),
        "pb": _safe_float(info.get("priceToBook")),
        "gross_margin": _safe_float(info.get("grossMargins")),
        "operating_margin": _safe_float(info.get("operatingMargins")),
        "net_margin": _safe_float(info.get("profitMargins")),
        "roe": _safe_float(info.get("returnOnEquity")),
        "debt_to_equity": de_ratio,
    }


def estimate_capm_wacc(
    rf_annual: float,
    beta: float | None,
    equity_risk_premium: float = 0.05,
    floor: float = 0.04,
    cap: float = 0.18,
) -> float:
    """Estimate discount rate (cost of equity proxy) via CAPM clamped to sensible bounds."""
    b = 1.0 if beta is None or not np.isfinite(beta) else float(beta)
    est = float(rf_annual) + b * float(equity_risk_premium)
    return max(floor, min(cap, est))


def compute_dcf(
    fcf: float | None,
    cash: float | None,
    total_debt: float | None,
    shares: float | None,
    current_price: float | None,
    growth_rate: float = 0.08,
    terminal_growth: float = 0.025,
    wacc: float = 0.09,
    years: int = 5,
    currency: str | None = None,
    financial_currency: str | None = None,
) -> dict[str, Any]:
    """Single-stage DCF valuation with Gordon Growth terminal value."""
    if currency and financial_currency and currency.upper() != financial_currency.upper():
        return {
            "ok": False,
            "reason": (
                f"Currency mismatch: statements are reported in {financial_currency} "
                f"while shares trade in {currency}. FX conversion required before running DCF."
            ),
        }
    if fcf is None or not np.isfinite(fcf) or fcf <= 0:
        return {"ok": False, "reason": "Free Cash Flow is missing or non-positive; DCF requires positive FCF."}
    if shares is None or not np.isfinite(shares) or shares <= 0:
        return {"ok": False, "reason": "Shares outstanding unavailable for per-share valuation."}
    if not all(np.isfinite(x) for x in (growth_rate, terminal_growth, wacc)):
        return {"ok": False, "reason": "Growth rate, terminal growth, and WACC must be finite numbers."}
    if wacc <= terminal_growth + 0.005:
        return {"ok": False, "reason": "WACC must exceed Terminal Growth Rate by at least 0.5%."}

    cash_v = float(cash) if cash is not None and np.isfinite(cash) else 0.0
    debt_v = float(total_debt) if total_debt is not None and np.isfinite(total_debt) else 0.0
    yrs = max(1, int(years))

    projected_fcfs = [float(fcf) * ((1.0 + float(growth_rate)) ** t) for t in range(1, yrs + 1)]
    pv_fcfs = [cf / ((1.0 + float(wacc)) ** t) for t, cf in enumerate(projected_fcfs, start=1)]
    terminal_val = projected_fcfs[-1] * (1.0 + float(terminal_growth)) / (float(wacc) - float(terminal_growth))
    pv_terminal = terminal_val / ((1.0 + float(wacc)) ** yrs)

    ev = float(sum(pv_fcfs) + pv_terminal)
    equity_value = ev + cash_v - debt_v
    fair_value = equity_value / float(shares)
    valid_px = current_price is not None and np.isfinite(current_price) and current_price > 0
    upside = (fair_value / float(current_price) - 1.0) if valid_px else np.nan
    tv_share = (pv_terminal / ev * 100.0) if ev > 0 else np.nan

    return {
        "ok": True,
        "enterprise_value": ev,
        "equity_value": equity_value,
        "pv_fcfs": pv_fcfs,
        "projected_fcfs": projected_fcfs,
        "pv_terminal": pv_terminal,
        "terminal_value": terminal_val,
        "tv_share_pct": float(tv_share) if np.isfinite(tv_share) else None,
        "fair_value": fair_value,
        "current_price": float(current_price) if valid_px else None,
        "upside": float(upside) if np.isfinite(upside) else None,
        "wacc": float(wacc),
        "growth_rate": float(growth_rate),
        "terminal_growth": float(terminal_growth),
        "years": yrs,
    }


def dcf_sensitivity_matrix(
    fcf: float,
    cash: float,
    total_debt: float,
    shares: float,
    growth_rate: float,
    base_wacc: float,
    base_tgr: float,
    years: int = 5,
    wacc_steps: tuple[float, ...] = (-0.02, -0.01, 0.0, 0.01, 0.02),
    tgr_steps: tuple[float, ...] = (-0.01, -0.005, 0.0, 0.005, 0.01),
) -> pd.DataFrame:
    """Return a deduplicated WACC (rows) x Terminal Growth (cols) implied fair value matrix."""
    waccs = sorted({round(max(0.03, base_wacc + d), 4) for d in wacc_steps})
    tgrs = sorted({round(max(0.0, base_tgr + d), 4) for d in tgr_steps})

    grid = []
    for w in waccs:
        row = []
        for g in tgrs:
            res = compute_dcf(
                fcf=fcf,
                cash=cash,
                total_debt=total_debt,
                shares=shares,
                current_price=None,
                growth_rate=growth_rate,
                terminal_growth=g,
                wacc=w,
                years=years,
            )
            row.append(round(res["fair_value"], 2) if res.get("ok") else np.nan)
        grid.append(row)

    return pd.DataFrame(
        grid,
        index=[f"{w * 100:.1f}%" for w in waccs],
        columns=[f"{g * 100:.1f}%" for g in tgrs],
    )


def build_comps_table(snapshots: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a watchlist multiples and profitability comps DataFrame."""
    rows = []
    for s in snapshots:
        rows.append(
            {
                "Ticker": s.get("ticker", "—"),
                "Sector": s.get("sector") or "—",
                "Trailing P/E": s.get("trailing_pe"),
                "Forward P/E": s.get("forward_pe"),
                "EV/EBITDA": s.get("ev_ebitda"),
                "P/S": s.get("ps"),
                "P/B": s.get("pb"),
                "Gross Margin": s.get("gross_margin"),
                "Op Margin": s.get("operating_margin"),
                "Net Margin": s.get("net_margin"),
                "ROE": s.get("roe"),
                "Debt/Equity": s.get("debt_to_equity"),
            }
        )
    return pd.DataFrame(rows).set_index("Ticker") if rows else pd.DataFrame()


def generate_analyst_brief(
    ticker: str,
    dcf: dict[str, Any],
    snapshot: dict[str, Any],
    metrics_row: dict[str, Any] | None = None,
    rsi_last: float | None = None,
    vs_ma50: float | None = None,
    vs_ma200: float | None = None,
    sharpe_rank: int | None = None,
    peer_count: int | None = None,
    max_sharpe_weight: float | None = None,
    min_vol_weight: float | None = None,
    corr_map: dict[str, float] | None = None,
    var95: float | None = None,
    cvar95: float | None = None,
    news_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic Analyst Research Brief synthesizing all terminal signals."""
    if dcf.get("ok") and dcf.get("upside") is not None and dcf.get("current_price") is not None:
        up = float(dcf["upside"])
        if up >= 0.15:
            verdict, v_color = "UNDERVALUED", "UP"
        elif up <= -0.15:
            verdict, v_color = "OVERVALUED", "DOWN"
        else:
            verdict, v_color = "FAIRLY VALUED", "AMBER"
        val_text = (
            f"DCF fair value ${dcf['fair_value']:,.2f} vs spot "
            f"${dcf['current_price']:,.2f} ({up * 100:+.1f}% implied upside)."
        )
    elif snapshot.get("is_etf"):
        verdict, v_color = "ETF / N/A", "MUTED"
        val_text = "Intrinsic DCF is not applicable to ETFs; use peer multiples, flow, and risk metrics."
    else:
        verdict, v_color = "INSUFFICIENT DATA", "MUTED"
        val_text = dcf.get("reason") or "DCF valuation unavailable for this ticker."

    parts = []
    if vs_ma50 is not None and np.isfinite(vs_ma50):
        parts.append(f"{vs_ma50 * 100:+.1f}% vs 50D MA")
    if vs_ma200 is not None and np.isfinite(vs_ma200):
        parts.append(f"{vs_ma200 * 100:+.1f}% vs 200D MA")
    if rsi_last is not None and np.isfinite(rsi_last):
        zone = "overbought" if rsi_last >= 70 else "oversold" if rsi_last <= 30 else "neutral"
        parts.append(f"RSI {rsi_last:.0f} ({zone})")
    if sharpe_rank is not None and peer_count:
        parts.append(f"Sharpe rank #{sharpe_rank}/{peer_count}")
    mom_text = " · ".join(parts) if parts else "Insufficient price history for trend signals."

    fit_parts = []
    if max_sharpe_weight is not None and np.isfinite(max_sharpe_weight):
        fit_parts.append(f"Max Sharpe wt {max_sharpe_weight * 100:.1f}%")
    if min_vol_weight is not None and np.isfinite(min_vol_weight):
        fit_parts.append(f"Min Vol wt {min_vol_weight * 100:.1f}%")
    if corr_map:
        c_str = ", ".join(f"ρ({k}) {v:+.2f}" for k, v in corr_map.items() if v is not None and np.isfinite(v))
        if c_str:
            fit_parts.append(c_str)
    fit_text = " · ".join(fit_parts) if fit_parts else "Run with ≥2 assets for optimization fit."

    risk_parts = []
    if metrics_row:
        av = _safe_float(metrics_row.get("Ann. Volatility"))
        if av is not None:
            regime = "high-vol" if av >= 0.35 else "moderate-vol" if av >= 0.20 else "low-vol"
            risk_parts.append(f"Ann. Vol {av * 100:.1f}% ({regime})")
        mdd = _safe_float(metrics_row.get("Max Drawdown"))
        if mdd is not None:
            risk_parts.append(f"Max DD {mdd * 100:.1f}%")
    if var95 is not None and np.isfinite(var95):
        risk_parts.append(f"VaR 95% {var95 * 100:.2f}%")
    if cvar95 is not None and np.isfinite(cvar95):
        risk_parts.append(f"CVaR 95% {cvar95 * 100:.2f}%")
    risk_text = " · ".join(risk_parts) if risk_parts else "Risk metrics unavailable."

    items = news_items or []
    bull = sum(1 for x in items if x.get("sentiment") == "Bullish")
    bear = sum(1 for x in items if x.get("sentiment") == "Bearish")
    neut = len(items) - bull - bear
    catalysts = [x.get("title", "") for x in items[:3] if x.get("title")]
    news_text = (
        f"{bull} Bullish · {neut} Neutral · {bear} Bearish across {len(items)} recent headlines."
        if items
        else "No recent headlines available for sentiment scoring."
    )

    return {
        "ticker": ticker,
        "name": snapshot.get("name") or ticker,
        "verdict": verdict,
        "verdict_tone": v_color,
        "valuation": val_text,
        "momentum": mom_text,
        "portfolio_fit": fit_text,
        "risk_profile": risk_text,
        "news_pulse": news_text,
        "news_counts": {"Bullish": bull, "Neutral": neut, "Bearish": bear},
        "catalysts": catalysts,
    }


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def brief_to_markdown(brief: dict[str, Any], dcf: dict[str, Any]) -> str:
    """Serialize Analyst Research Brief + DCF assumptions as Markdown."""
    lines = [
        f"# Equity Research Brief — {brief['ticker']} ({brief['name']})",
        "",
        f"**Valuation Verdict:** {brief['verdict']}",
        "",
        "## Executive Summary",
        f"- **Valuation:** {brief['valuation']}",
        f"- **Momentum & Trend:** {brief['momentum']}",
        f"- **Portfolio Fit:** {brief['portfolio_fit']}",
        f"- **Risk Profile:** {brief['risk_profile']}",
        f"- **News Pulse:** {brief['news_pulse']}",
    ]
    if brief.get("catalysts"):
        lines.extend(["", "## Top Catalysts"])
        for c in brief["catalysts"]:
            lines.append(f"- {c}")
    if dcf.get("ok"):
        lines.extend(
            [
                "",
                "## DCF Assumptions & Outputs",
                f"- Growth Rate (Yr 1–{dcf['years']}): {dcf['growth_rate'] * 100:.2f}%",
                f"- Terminal Growth Rate: {dcf['terminal_growth'] * 100:.2f}%",
                f"- Discount Rate (CAPM Proxy): {dcf['wacc'] * 100:.2f}%",
                f"- Enterprise Value: ${dcf['enterprise_value']:,.0f}",
                f"- Equity Value: ${dcf['equity_value']:,.0f}",
                f"- Implied Fair Value / Share: ${dcf['fair_value']:,.2f}",
            ]
        )
        if dcf.get("current_price") is not None:
            lines.append(f"- Current Price: ${dcf['current_price']:,.2f}")
        if dcf.get("upside") is not None:
            lines.append(f"- Implied Upside / Downside: {dcf['upside'] * 100:+.1f}%")
    return "\n".join(lines) + "\n"


def brief_to_json(brief: dict[str, Any], dcf: dict[str, Any]) -> str:
    """Serialize Analyst Research Brief + DCF assumptions as strict RFC-8259 JSON."""
    payload = _sanitize_for_json({"brief": brief, "dcf": dcf})
    return json.dumps(payload, indent=2, allow_nan=False, default=str)
