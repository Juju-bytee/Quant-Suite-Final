"""Curated index and live README fetcher for wilsonfreitas/awesome-quant."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import urllib.request
from typing import Any

from stocks import safe_href

AWESOME_QUANT_URL = "https://raw.githubusercontent.com/wilsonfreitas/awesome-quant/master/README.md"
MAX_README_BYTES = 3_000_000

TARGET_CATEGORIES: tuple[str, ...] = (
    "Portfolio Optimization",
    "Risk",
    "Factor Models",
    "Backtesting",
    "Data Sources",
    "Valuation",
)

_IMPORT_ALIASES: dict[str, tuple[str, ...]] = {
    "pyportfolioopt": ("pypfopt",),
    "scikit-learn": ("sklearn",),
    "quantlib": ("QuantLib",),
    "openbb": ("openbb",),
    "pandas-datareader": ("pandas_datareader",),
    "yfinance": ("yfinance",),
    "riskfolio-lib": ("riskfolio",),
    "skfolio": ("skfolio",),
    "cvxpy": ("cvxpy",),
    "empyrical": ("empyrical",),
    "quantstats": ("quantstats",),
    "zipline-reloaded": ("zipline",),
    "alphalens-reloaded": ("alphalens",),
    "backtrader": ("backtrader",),
    "vectorbt": ("vectorbt",),
    "bt": ("bt",),
    "ffn": ("ffn",),
    "statsmodels": ("statsmodels",),
    "scipy": ("scipy",),
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "plotly": ("plotly",),
    "streamlit": ("streamlit",),
    "alpha-vantage": ("alpha_vantage",),
    "fredapi": ("fredapi",),
    "arch": ("arch",),
}

OFFLINE_CATALOG: list[dict[str, str]] = [
    {"category": "Portfolio Optimization", "name": "PyPortfolioOpt", "pip": "PyPortfolioOpt", "url": "https://github.com/robertmartin8/PyPortfolioOpt", "description": "Classical mean-variance optimization, Black-Litterman, HRP, and Ledoit-Wolf shrinkage."},
    {"category": "Portfolio Optimization", "name": "Riskfolio-Lib", "pip": "Riskfolio-Lib", "url": "https://github.com/dcajasn/Riskfolio-Lib", "description": "Portfolio optimization including CVaR, CDaR, and risk parity."},
    {"category": "Portfolio Optimization", "name": "skfolio", "pip": "skfolio", "url": "https://github.com/skfolio/skfolio", "description": "Scikit-learn compatible portfolio optimization and cross-validation."},
    {"category": "Portfolio Optimization", "name": "cvxpy", "pip": "cvxpy", "url": "https://github.com/cvxpy/cvxpy", "description": "Python-embedded modeling language for convex optimization."},
    {"category": "Risk", "name": "QuantStats", "pip": "quantstats", "url": "https://github.com/ranaroussi/quantstats", "description": "Portfolio profiling, tear sheets, VaR/CVaR, drawdowns, and rolling risk metrics."},
    {"category": "Risk", "name": "empyrical", "pip": "empyrical", "url": "https://github.com/quantopian/empyrical", "description": "Financial risk and performance metrics (Sharpe, Sortino, Calmar, omega)."},
    {"category": "Risk", "name": "arch", "pip": "arch", "url": "https://github.com/bashtage/arch", "description": "GARCH volatility modeling, unit root tests, and bootstrapping."},
    {"category": "Risk", "name": "SciPy", "pip": "scipy", "url": "https://github.com/scipy/scipy", "description": "Statistical distributions, optimization, and numerical linear algebra."},
    {"category": "Factor Models", "name": "statsmodels", "pip": "statsmodels", "url": "https://github.com/statsmodels/statsmodels", "description": "OLS/Fama-French factor regressions, time-series models (ARIMA/VAR), and diagnostics."},
    {"category": "Factor Models", "name": "scikit-learn", "pip": "scikit-learn", "url": "https://github.com/scikit-learn/scikit-learn", "description": "PCA eigen-portfolios, shrinkage covariance (Ledoit-Wolf), and ML factor models."},
    {"category": "Factor Models", "name": "alphalens-reloaded", "pip": "alphalens-reloaded", "url": "https://github.com/stefan-jansen/alphalens-reloaded", "description": "Performance analysis of predictive alpha factors and quantile returns."},
    {"category": "Factor Models", "name": "ffn", "pip": "ffn", "url": "https://github.com/pmorissette/ffn", "description": "Financial functions library for return/correlation/factor analytics."},
    {"category": "Backtesting", "name": "vectorbt", "pip": "vectorbt", "url": "https://github.com/polakowo/vectorbt", "description": "Fast vectorized backtesting engine built on NumPy, Pandas, and Numba."},
    {"category": "Backtesting", "name": "bt", "pip": "bt", "url": "https://github.com/pmorissette/bt", "description": "Flexible portfolio backtesting framework with composable algo trees."},
    {"category": "Backtesting", "name": "Backtrader", "pip": "backtrader", "url": "https://github.com/mementum/backtrader", "description": "Event-driven backtesting and live trading framework."},
    {"category": "Backtesting", "name": "zipline-reloaded", "pip": "zipline-reloaded", "url": "https://github.com/stefan-jansen/zipline-reloaded", "description": "Event-driven algorithmic trading backtester maintained for modern Python."},
    {"category": "Data Sources", "name": "yfinance", "pip": "yfinance", "url": "https://github.com/ranaroussi/yfinance", "description": "Free market data, OHLCV, financial statements, fundamentals, and news from Yahoo Finance."},
    {"category": "Data Sources", "name": "OpenBB", "pip": "openbb", "url": "https://github.com/OpenBB-finance/OpenBB", "description": "Open-source investment research platform unifying equity, macro, and derivatives data."},
    {"category": "Data Sources", "name": "fredapi", "pip": "fredapi", "url": "https://github.com/mortada/fredapi", "description": "Python API for Federal Reserve Economic Data (FRED) macro and Treasury series."},
    {"category": "Data Sources", "name": "pandas-datareader", "pip": "pandas-datareader", "url": "https://github.com/pydata/pandas-datareader", "description": "Remote data access to Fama-French factors, FRED, Stooq, and World Bank datasets."},
    {"category": "Valuation", "name": "QuantLib", "pip": "QuantLib", "url": "https://github.com/lballabio/QuantLib", "description": "Institutional derivatives pricing, yield curves, fixed income, and DCF discounting."},
    {"category": "Valuation", "name": "PyFinance", "pip": "pyfinance", "url": "https://github.com/bsolomon1124/pyfinance", "description": "Security returns, rolling OLS regressions, and investment analytics."},
]

_CAT_EXACT_MAP: dict[str, tuple[str, ...]] = {
    "Portfolio Optimization": ("portfolio optimization", "portfolio management", "asset allocation"),
    "Risk": ("risk analysis", "risk management", "volatility", "statistics"),
    "Factor Models": ("factor", "econometrics", "time series"),
    "Backtesting": ("trading & backtesting", "backtesting", "algorithmic trading"),
    "Data Sources": ("data sources", "market data"),
    "Valuation": ("valuation", "pricing", "fixed income", "derivatives"),
}


def _match_category(heading: str) -> str | None:
    low = heading.strip().lower()
    for cat, phrases in _CAT_EXACT_MAP.items():
        if any(p in low for p in phrases):
            return cat
    return None


def _is_installed(pkg_name: str) -> tuple[bool, str]:
    if not pkg_name:
        return False, ""
    key = pkg_name.lower().strip()
    candidates = [key, key.replace("-", "_")]
    for alias in _IMPORT_ALIASES.get(key, ()):
        candidates.append(alias)

    for cand in candidates:
        try:
            ver = importlib.metadata.version(cand)
            return True, ver
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue

    for cand in candidates:
        try:
            if importlib.util.find_spec(cand) is not None:
                return True, "installed"
        except Exception:
            continue
    return False, ""


def parse_awesome_quant_readme(md_text: str, max_per_category: int = 8) -> list[dict[str, str]]:
    """Extract curated entries from awesome-quant README markdown without inventing pip slugs."""
    items: list[dict[str, str]] = []
    counts: dict[str, int] = {c: 0 for c in TARGET_CATEGORIES}
    seen_names: set[str] = set()
    current_cat: str | None = None

    bullet_re = re.compile(r"^\s*[-*]\s+\[([^\]]+)\]\((https?://[^)]+)\)\s*[-–:]?\s*(.*)$")
    for line in md_text.splitlines():
        if line.startswith("#"):
            current_cat = _match_category(line.lstrip("#").strip())
            continue
        if not current_cat or counts[current_cat] >= max_per_category:
            continue
        m = bullet_re.match(line)
        if not m:
            continue
        name, raw_url, desc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        url = safe_href(raw_url)
        if not name or not url or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        counts[current_cat] += 1
        items.append(
            {
                "category": current_cat,
                "name": name,
                "pip": "",  # Unverified from raw README; UI shows repo link instead of bogus pip cmd.
                "url": url,
                "description": desc or "Referenced in wilsonfreitas/awesome-quant.",
            }
        )
    return items


def load_awesome_quant_catalog(timeout: float = 4.0) -> dict[str, Any]:
    """Fetch live awesome-quant README (capped read) with fallback to curated offline snapshot."""
    source = "offline"
    entries: list[dict[str, str]] = list(OFFLINE_CATALOG)

    try:
        req = urllib.request.Request(
            AWESOME_QUANT_URL,
            headers={"User-Agent": "QuantSuite/1.0 (local research terminal)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read(MAX_README_BYTES).decode("utf-8", errors="ignore")
        parsed = parse_awesome_quant_readme(text)
        if len(parsed) >= 6:
            seen = {e["name"].lower() for e in entries}
            for item in parsed:
                if item["name"].lower() not in seen:
                    entries.append(item)
                    seen.add(item["name"].lower())
            source = "live"
    except Exception:
        source = "offline"

    enriched = []
    for item in entries:
        pip_pkg = item.get("pip", "")
        installed, version = _is_installed(pip_pkg or item["name"])
        row = dict(item)
        row["installed"] = installed
        row["version"] = version
        enriched.append(row)

    return {
        "source": source,
        "categories": list(TARGET_CATEGORIES),
        "items": enriched,
        "installed_count": sum(1 for r in enriched if r["installed"]),
        "total_count": len(enriched),
    }
