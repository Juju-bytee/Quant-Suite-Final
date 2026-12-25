"""Quant Suite: black / red / green institutional quantitative finance terminal.

Public API of data.py / metrics.py / frontier.py / montecarlo.py / stocks.py /
commodities.py / valuation.py / news_feed.py / awesome_quant.py / shipping.py is preserved.
"""
from __future__ import annotations

import json
import os
import platform
from datetime import date, timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data import fetch_prices
from metrics import compute_returns, summary_metrics, var_cvar
from frontier import (
    compute_frontier_curve,
    optimal_portfolios,
    pypfopt_optimal_portfolios,
    simulate_portfolios,
    solve_target_return_portfolio,
)
from montecarlo import portfolio_monte_carlo, simulate_scenario_paths
from stocks import (
    WATCHLIST_PRESETS,
    add_indicators,
    all_preset_tickers,
    fetch_fundamentals,
    fetch_news,
    fetch_ohlcv,
    fetch_sector_map,
    safe_href,
)
from news_feed import fetch_ticker_news_live
from commodities import (
    ALL_COMMODITY_TICKERS,
    commodity_close_panel,
    commodity_equity_correlation,
    compute_commodity_risk_table,
    compute_spreads_and_ratios,
    fetch_commodities_ohlcv,
    project_commodity_prices,
)
from valuation import (
    brief_to_json,
    brief_to_markdown,
    build_comps_table,
    compute_dcf,
    dcf_sensitivity_matrix,
    estimate_capm_wacc,
    fetch_valuation_snapshot,
    generate_analyst_brief,
)

# ───────────────────────── DESIGN TOKENS (BLACK / RED / GREEN) ─────────────────────────
BG = "#050505"
PANEL = "#0E0E0E"
PANEL_ALT = "#141414"
LINE = "#222222"
LINE_HOVER = "#2E2E2E"
GRID = "#1A1A1A"

TEXT = "#F5F5F5"
MUTED = "#A3A3A3"
DIM = "#7D7D7D"

UP = "#22C55E"        # Positive / Bullish / Active accent
UP_HI = "#4ADE80"     # Hover / luminous highlight green
DOWN = "#EF4444"      # Negative / Bearish / Drawdown / Overvalued
DOWN_HI = "#F87171"   # Readable hover highlight red
NEUTRAL = "#A3A3A3"   # Flat / Fair value / Secondary neutral
ACCENT = UP
ACCENT_RGB = "34, 197, 94"
DOWN_RGB = "239, 68, 68"

FONT_DISPLAY = "Plus Jakarta Sans, Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
FONT_UI = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
FONT_MONO = "JetBrains Mono, SF Mono, Menlo, ui-monospace, monospace"

# Data series palette strictly aligned to black / green / red / crisp neutrals
SERIES = [
    "#22C55E", "#F5F5F5", "#EF4444", "#A3A3A3", "#86EFAC",
    "#FCA5A5", "#D4D4D4", "#16A34A", "#DC2626", "#737373",
]

# Top navigation views
MARKETS_VIEWS = ["Terminal (Overview)", "Stocks & Commodities"]
PORTFOLIO_VIEWS = ["Efficient Frontier", "Monte Carlo", "Risk"]
EQUITY_RESEARCH_VIEW = "Equity Research"
SIDEBAR_VIEWS = {"Terminal (Overview)"}

st.set_page_config(
    page_title="Quant Suite",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
  --bg: #050505;
  --panel: #0E0E0E;
  --panel-alt: #141414;
  --line: #222222;
  --line-hi: #2E2E2E;
  --text: #F5F5F5;
  --muted: #A3A3A3;
  --dim: #7D7D7D;
  --up: #22C55E;
  --up-hi: #4ADE80;
  --down: #EF4444;
  --down-hi: #F87171;
  --up-rgb: 34, 197, 94;
  --down-rgb: 239, 68, 68;
}

html, body, [class*="css"], .stApp, button, input, textarea, select, label, p {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
.stApp {
  color: var(--text);
  font-size: 13px;
  background:
    radial-gradient(1100px 560px at 88% -6%, rgba(var(--up-rgb), 0.14), transparent 66%),
    radial-gradient(840px 480px at 8% 12%, rgba(var(--up-rgb), 0.065), transparent 70%),
    radial-gradient(900px 420px at 50% 105%, rgba(var(--up-rgb), 0.055), transparent 72%),
    linear-gradient(180deg, #060D08 0%, #050706 42%, #050505 100%);
  background-attachment: fixed;
}
code, pre, .mono {
  font-family: 'JetBrains Mono', 'SF Mono', Menlo, ui-monospace, monospace !important;
  font-variant-numeric: tabular-nums;
}
::selection { background: rgba(var(--up-rgb), 0.38); color: #FFFFFF; }

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton {
  display: none !important; visibility: hidden;
}

.block-container { padding: 1.15rem 1.6rem 2.6rem !important; max-width: 100% !important; }

/* ── Motion Primitives ── */
@keyframes qs-rise {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes qs-fade {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes qs-grow {
  from { transform: scaleX(0); }
  to   { transform: scaleX(1); }
}
@keyframes qs-pop {
  from { opacity: 0; transform: translateY(-4px) scale(0.985); }
  to   { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes qs-sweep {
  from { background-position: 140% 0; }
  to   { background-position: -40% 0; }
}
@keyframes qs-sheen {
  0%   { transform: translateX(-125%) skewX(-18deg); }
  100% { transform: translateX(225%) skewX(-18deg); }
}
@keyframes qs-live {
  0%, 100% { box-shadow: 0 0 0 0 rgba(var(--up-rgb), 0.55), 0 0 10px rgba(var(--up-rgb), 0.72); }
  50%      { box-shadow: 0 0 0 5px rgba(var(--up-rgb), 0), 0 0 15px rgba(var(--up-rgb), 0.95); }
}
@keyframes qs-slide-in {
  from { opacity: 0; transform: translateX(30px); }
  to   { opacity: 1; transform: translateX(0); }
}
@keyframes qs-page-in {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0); }
}
.block-container [data-testid="element-container"] {
  animation: qs-page-in 320ms cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
}

/* ── Slide-in Beginner Guide Drawer ── */
.qs-guide-slide {
  background: linear-gradient(135deg, rgba(var(--up-rgb), 0.10) 0%, #0D120E 42%, #0B0B0B 100%);
  border: 1px solid rgba(var(--up-rgb), 0.34);
  border-left: 3px solid var(--up);
  border-radius: 11px;
  padding: 15px 18px;
  margin-bottom: 14px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 16px 36px -22px rgba(var(--up-rgb), 0.45);
  animation: qs-slide-in 360ms cubic-bezier(0.16, 1, 0.3, 1) backwards;
}
.qs-guide-slide .gt {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 14px; font-weight: 700; color: var(--text); margin-bottom: 5px;
  display: flex; align-items: center; gap: 8px;
}
.qs-guide-slide .gd { font-size: 13px; color: #D4D4D4; line-height: 1.55; margin-bottom: 10px; }
.qs-guide-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(265px, 1fr)); gap: 10px;
}
.qs-guide-item {
  background: rgba(5, 5, 5, 0.58); border: 1px solid #222222; border-radius: 8px;
  padding: 10px 13px; font-size: 12.5px; color: #CCCCCC; line-height: 1.5;
  transition: border-color 180ms ease, background-color 180ms ease;
}
.qs-guide-item:hover { border-color: rgba(var(--up-rgb), 0.45); background: rgba(12, 18, 14, 0.72); }
.qs-guide-item b { color: var(--up-hi); display: block; margin-bottom: 3px; font-size: 12px; letter-spacing: 0.01em; }

/* ── Live Scrolling Market Tape (All Stocks) ── */
@keyframes qs-marquee {
  0%   { transform: translateX(0%); }
  100% { transform: translateX(-50%); }
}
.qs-tape-wrap {
  display: flex; align-items: stretch; overflow: hidden;
  border: 1px solid var(--line); border-radius: 10px;
  background: linear-gradient(180deg, #111111 0%, #090909 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045), 0 8px 24px -18px rgba(0, 0, 0, 0.9);
  margin-bottom: 14px;
}
.qs-tape-badge {
  display: inline-flex; align-items: center; gap: 7px; flex-shrink: 0;
  padding: 9px 14px; border-right: 1px solid var(--line);
  background: rgba(var(--up-rgb), 0.08);
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 10.5px; font-weight: 700; color: var(--up-hi);
  letter-spacing: 0.07em; text-transform: uppercase;
}
.qs-tape-badge i {
  width: 6px; height: 6px; border-radius: 999px; background: var(--up);
  animation: qs-live 2.2s ease-in-out infinite;
}
.qs-tape-viewport {
  flex: 1; overflow: hidden; position: relative;
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 2.5%, #000 97.5%, transparent 100%);
  mask-image: linear-gradient(90deg, transparent 0%, #000 2.5%, #000 97.5%, transparent 100%);
}
.qs-tape-track {
  display: flex; width: max-content;
  animation: qs-marquee 85s linear infinite;
}
.qs-tape-wrap:hover .qs-tape-track { animation-play-state: paused; }
.qs-tape-group { display: inline-flex; align-items: center; flex-shrink: 0; }

/* ── Scrollbars ── */
*::-webkit-scrollbar { width: 8px; height: 8px; }
*::-webkit-scrollbar-track { background: transparent; }
*::-webkit-scrollbar-thumb {
  background: #262626; border-radius: 999px;
  transition: background-color 160ms ease;
}
*::-webkit-scrollbar-thumb:hover { background: var(--up); }

/* ── Focus Ring ── */
:focus-visible {
  outline: 2px solid rgba(var(--up-rgb), 0.72) !important;
  outline-offset: 2px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0D0D0D 0%, #080808 100%);
  border-right: 1px solid var(--line);
  box-shadow: 8px 0 32px -24px rgba(0, 0, 0, 0.9);
}
[data-testid="stSidebar"] .block-container { padding: 1.3rem 1rem 1.5rem !important; }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {
  font-size: 12.5px !important; color: var(--muted) !important; font-weight: 500; letter-spacing: 0.01em;
}
[data-testid="stSidebar"] hr { border-color: var(--line) !important; margin: 0.9rem 0 !important; }

/* ── Form Controls ── */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background: #070707 !important; border: 1px solid var(--line) !important; border-radius: 8px !important;
  color: var(--text) !important; font-size: 13px !important;
  transition: border-color 180ms ease, box-shadow 180ms ease, background-color 180ms ease;
}
[data-baseweb="select"] > div:hover, [data-baseweb="input"]:hover {
  border-color: rgba(var(--up-rgb), 0.32) !important;
  background: #0B0B0B !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--up) !important;
  box-shadow: 0 0 0 3px rgba(var(--up-rgb), 0.16), 0 0 18px -6px rgba(var(--up-rgb), 0.45) !important;
}
.stNumberInput input, .stTextInput input, .stDateInput input {
  font-family: 'JetBrains Mono', 'SF Mono', Menlo, ui-monospace, monospace !important;
  font-variant-numeric: tabular-nums; font-size: 13px !important; color: var(--text) !important;
}
.stSlider [role="slider"] {
  background: var(--up) !important;
  box-shadow: 0 0 0 4px rgba(var(--up-rgb), 0.2), 0 0 12px rgba(var(--up-rgb), 0.55) !important;
  transition: box-shadow 160ms ease, transform 160ms ease;
}
.stSlider [role="slider"]:hover, .stSlider [role="slider"]:active {
  box-shadow: 0 0 0 7px rgba(var(--up-rgb), 0.24), 0 0 16px rgba(var(--up-rgb), 0.72) !important;
  transform: scale(1.1);
}
.stSlider [data-testid="stThumbValue"] {
  color: var(--text) !important; font-family: 'JetBrains Mono', monospace !important;
}
.stCheckbox label span { font-size: 13px !important; color: #D4D4D4 !important; transition: color 140ms ease; }
.stCheckbox label:hover span { color: var(--text) !important; }
.stRadio label span { font-size: 12.5px !important; color: #D4D4D4 !important; transition: color 140ms ease; }
.stRadio label:hover span { color: var(--text) !important; }

/* ── Dropdown Popovers & Calendar ── */
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {
  background: #0C0C0C !important; border: 1px solid var(--line-hi) !important; border-radius: 10px !important;
  box-shadow: 0 22px 48px -14px rgba(0, 0, 0, 0.96), 0 0 0 1px rgba(var(--up-rgb), 0.08) !important;
  animation: qs-pop 160ms cubic-bezier(0.2, 0.8, 0.2, 1);
}
[data-baseweb="popover"] li, [role="option"] {
  transition: background-color 120ms ease, color 120ms ease;
}
[data-baseweb="popover"] li:hover, [role="option"]:hover,
[role="option"][aria-selected="true"], [data-baseweb="popover"] li[aria-selected="true"] {
  background: rgba(var(--up-rgb), 0.14) !important; color: #FFFFFF !important;
}
[data-baseweb="calendar"] { background: #0C0C0C !important; border-radius: 10px; }
[data-baseweb="calendar"] [aria-selected="true"],
[data-baseweb="calendar"] [aria-selected="true"] > div {
  background: var(--up) !important; color: #050505 !important; font-weight: 600 !important;
}

/* ── Alerts & Spinner ── */
[data-testid="stAlert"] {
  background: linear-gradient(180deg, #111111 0%, #0B0B0B 100%) !important;
  border: 1px solid var(--line) !important;
  border-left: 3px solid var(--up) !important;
  border-radius: 9px !important;
  box-shadow: 0 10px 26px -18px rgba(0, 0, 0, 0.85) !important;
  animation: qs-rise 300ms ease backwards;
}
[data-testid="stSpinnerIcon"] {
  border-color: rgba(var(--up-rgb), 0.22) !important; border-top-color: var(--up) !important;
}
[data-testid="stSpinner"] { color: var(--muted) !important; }

/* ── Buttons ── */
button[kind="secondary"] {
  background: linear-gradient(180deg, #141414 0%, #0D0D0D 100%) !important;
  border: 1px solid var(--line) !important; border-radius: 8px !important;
  color: #D4D4D4 !important; font-size: 13px !important; font-weight: 500 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
  transition: border-color 180ms ease, background-color 180ms ease, color 180ms ease, box-shadow 180ms ease, transform 120ms ease !important;
}
button[kind="secondary"]:hover {
  background: linear-gradient(180deg, #191919 0%, #121212 100%) !important;
  border-color: rgba(var(--up-rgb), 0.5) !important;
  color: #FFFFFF !important;
  box-shadow: 0 0 18px -8px rgba(var(--up-rgb), 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
}
button[kind="secondary"]:active, button[kind="primary"]:active { transform: scale(0.97) !important; }
button[kind="primary"] {
  background: linear-gradient(180deg, #2AD668 0%, #22C55E 56%, #16A34A 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important; border-radius: 8px !important;
  color: #04130A !important; font-size: 13px !important; font-weight: 700 !important;
  letter-spacing: 0.01em;
  box-shadow: 0 8px 24px -8px rgba(var(--up-rgb), 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
  transition: box-shadow 200ms ease, filter 200ms ease, transform 120ms ease !important;
}
button[kind="primary"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 12px 30px -8px rgba(var(--up-rgb), 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
}
.stDownloadButton button {
  background: linear-gradient(180deg, #161616 0%, #101010 100%) !important;
  border: 1px solid var(--line) !important; border-radius: 8px !important;
  color: #D4D4D4 !important; font-size: 12.5px !important; font-weight: 500 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
  transition: border-color 180ms ease, color 180ms ease, box-shadow 180ms ease, transform 120ms ease !important;
}
.stDownloadButton button:hover {
  border-color: rgba(var(--up-rgb), 0.58) !important;
  color: #FFFFFF !important;
  box-shadow: 0 0 16px -6px rgba(var(--up-rgb), 0.5) !important;
}

/* ── Elevated Panels / Containers ── */
[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid var(--line) !important; border-radius: 11px !important;
  background: linear-gradient(180deg, #101010 0%, #0A0A0A 100%) !important;
  padding: 0 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045), 0 10px 28px -22px rgba(0, 0, 0, 0.9) !important;
  animation: qs-rise 400ms cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
  transition: border-color 220ms ease, box-shadow 220ms ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(var(--up-rgb), 0.3) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 16px 38px -24px rgba(var(--up-rgb), 0.42) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] { gap: 0 !important; }
[data-testid="stPlotlyChart"] { padding: 0 10px 10px; }

/* ── Expanders (Explainers & Collapsed Tools) ── */
details {
  border: 1px solid var(--line) !important; border-radius: 8px !important;
  background: linear-gradient(180deg, #0C0C0C 0%, #080808 100%) !important;
  box-shadow: none !important;
  margin: 4px 10px 12px !important;
  transition: border-color 200ms ease, background-color 200ms ease, box-shadow 200ms ease;
}
details:hover, details[open] {
  border-color: rgba(var(--up-rgb), 0.3) !important;
  box-shadow: 0 8px 22px -18px rgba(var(--up-rgb), 0.45) !important;
}
details summary {
  font-size: 12.5px !important; font-weight: 500 !important; color: var(--muted) !important;
  transition: color 160ms ease;
}
details summary:hover { color: var(--text) !important; }
details[open] > :not(summary) { animation: qs-fade 240ms ease; }

/* ── Top Header ── */
.qs-top {
  position: relative; display: flex; justify-content: space-between; align-items: center;
  padding: 2px 0 13px; margin-bottom: 13px; border-bottom: 1px solid var(--line);
}
.qs-top::after {
  content: ""; position: absolute; left: 0; right: 0; bottom: -1px; height: 1px;
  background: linear-gradient(90deg, transparent 0%, rgba(var(--up-rgb), 0.9) 18%, rgba(var(--up-rgb), 0.15) 45%, transparent 70%);
  background-size: 200% 100%;
  animation: qs-sweep 1.6s cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
}
.qs-brand {
  display: inline-flex; align-items: center;
  font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  font-size: 17px; font-weight: 800; color: var(--text); letter-spacing: 0.055em;
}
.qs-brand i {
  display: inline-block; width: 8px; height: 8px; margin: 0 8px; border-radius: 2px;
  background: var(--up); font-size: 0; line-height: 0; color: transparent;
  animation: qs-live 2.8s ease-in-out infinite;
}
.qs-status { font-size: 12.5px; color: var(--dim); letter-spacing: 0.01em; }
.qs-status b { color: #D4D4D4; font-weight: 600; }
.qs-status .mono { color: var(--muted); }

/* ── Navigation Bar Labels ── */
.qs-nav-label {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 10.5px; font-weight: 700; color: var(--dim); letter-spacing: 0.07em;
  text-transform: uppercase; margin-bottom: 4px; display: block;
}
.qs-nav-active {
  font-size: 12.5px; color: var(--muted); text-align: right; padding-top: 20px; white-space: nowrap;
}
.qs-nav-active b {
  color: var(--up-hi); font-weight: 600;
  text-shadow: 0 0 14px rgba(var(--up-rgb), 0.35);
}

/* ── Static Quote Strip ── */
.qs-quotes {
  display: flex; flex-wrap: wrap; align-items: center; gap: 0;
  border: 1px solid var(--line); border-radius: 10px;
  background: linear-gradient(180deg, #101010 0%, #0A0A0A 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  margin-bottom: 14px; overflow: hidden;
}
.qs-quote {
  display: inline-flex; align-items: baseline; gap: 8px;
  padding: 9px 16px; border-right: 1px solid #1C1C1C; font-size: 12.5px;
  transition: background-color 160ms ease, box-shadow 160ms ease;
}
.qs-quote:hover {
  background: rgba(var(--up-rgb), 0.07);
  box-shadow: inset 0 -1px 0 rgba(var(--up-rgb), 0.45);
}
.qs-quote:last-child { border-right: none; }
.qs-quote .sym {
  font-family: 'JetBrains Mono', monospace; font-weight: 600; color: var(--text); font-size: 12.5px;
}
.qs-quote .px {
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
  color: #D4D4D4; font-size: 12.5px;
}
.qs-quote .chg {
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
  font-size: 12px; font-weight: 600;
}

/* ── Glowing KPI Cards with Hover Shine ── */
.qs-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(176px, 1fr));
  gap: 11px; margin-bottom: 14px;
}
.qs-kpi {
  position: relative; overflow: hidden;
  background: linear-gradient(180deg, #131313 0%, #0B0B0B 100%);
  border: 1px solid var(--line); border-radius: 11px; padding: 13px 15px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 8px 24px -20px rgba(0, 0, 0, 0.9);
  transition: border-color 220ms ease, transform 220ms cubic-bezier(0.2, 0.8, 0.2, 1), box-shadow 220ms ease;
  animation: qs-rise 460ms cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
}
.qs-kpi::after {
  content: ""; position: absolute; top: 0; bottom: 0; left: -35%; width: 45%;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.055), transparent);
  transform: translateX(-125%) skewX(-18deg);
  pointer-events: none;
}
.qs-kpi:hover::after { animation: qs-sheen 700ms cubic-bezier(0.2, 0.8, 0.2, 1); }
.qs-kpi:nth-child(2) { animation-delay: 45ms; }
.qs-kpi:nth-child(3) { animation-delay: 90ms; }
.qs-kpi:nth-child(4) { animation-delay: 135ms; }
.qs-kpi:nth-child(5) { animation-delay: 180ms; }
.qs-kpi:nth-child(6) { animation-delay: 225ms; }
.qs-kpi:nth-child(n+7) { animation-delay: 270ms; }
.qs-kpi:hover {
  border-color: rgba(var(--up-rgb), 0.45);
  transform: translateY(-2px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.09), 0 16px 32px -18px rgba(var(--up-rgb), 0.55);
}
.qs-kpi .t {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 11.5px; font-weight: 600; color: var(--muted); letter-spacing: 0.02em;
  display: flex; justify-content: space-between; align-items: center;
}
.qs-kpi .t .sym {
  font-family: 'JetBrains Mono', monospace; font-weight: 600; color: var(--text); font-size: 12px;
}
.qs-kpi .v {
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
  font-size: 22px; font-weight: 600; color: var(--text); line-height: 1.25;
  margin: 5px 0 6px; letter-spacing: -0.02em;
}
.qs-kpi .v.text-val {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 15.5px; font-weight: 700; letter-spacing: -0.01em;
}
.qs-kpi .s { font-size: 12px; color: var(--dim); display: flex; gap: 12px; flex-wrap: wrap; }
.qs-kpi .s b {
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; font-weight: 600;
}
.qs-kpi .sp { position: absolute; right: 12px; top: 35px; }

/* ── Panel Headers ── */
.qs-ph {
  display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  padding: 13px 16px 9px; border-bottom: 1px solid #1A1A1A; margin-bottom: 4px;
}
.qs-ph .h {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 13.5px; font-weight: 700; color: var(--text); letter-spacing: -0.005em;
}
.qs-ph .h::before {
  content: ""; display: inline-block; width: 3px; height: 12px; margin-right: 9px; vertical-align: -1px;
  background: var(--up); border-radius: 2px;
  box-shadow: 0 0 10px rgba(var(--up-rgb), 0.72);
}
.qs-ph .n { font-size: 12px; color: var(--dim); }

/* ── Data Tables ── */
.qs-tbl { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.qs-tbl th {
  text-align: right; color: var(--dim); font-weight: 600; font-size: 11px;
  letter-spacing: 0.04em; text-transform: uppercase; padding: 10px 14px;
  border-bottom: 1px solid var(--line);
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
}
.qs-tbl td {
  text-align: right; padding: 10px 14px; border-bottom: 1px solid #171717; color: var(--text);
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
  transition: background-color 140ms ease, box-shadow 140ms ease;
}
.qs-tbl td.txt {
  font-family: 'Inter', sans-serif !important; color: var(--muted); text-align: left;
}
.qs-tbl td.tk {
  font-family: 'JetBrains Mono', monospace; font-weight: 600; text-align: left; white-space: nowrap;
}
.qs-tbl th:first-child, .qs-tbl td:first-child { text-align: left; }
.qs-tbl tr:last-child td { border-bottom: none; }
.qs-tbl tr:hover td { background: rgba(var(--up-rgb), 0.055); }
.qs-tbl tr:hover td:first-child { box-shadow: inset 2px 0 0 var(--up); }
.qs-tbl tr.hi-row td { background: rgba(var(--up-rgb), 0.09); }
.qs-tbl tr.hi-row td:first-child { box-shadow: inset 2px 0 0 var(--up); }
.qs-tbl.sm th, .qs-tbl.sm td { padding: 9px 10px; font-size: 12.5px; }

/* ── Weight Bars ── */
.qs-w {
  display: grid; grid-template-columns: 72px 1fr 56px; align-items: center;
  gap: 10px; padding: 5px 16px; font-size: 12.5px;
}
.qs-w .lbl { font-family: 'JetBrains Mono', monospace; color: var(--text); font-weight: 500; }
.qs-w .bar { height: 6px; background: #181818; border-radius: 999px; overflow: hidden; }
.qs-w .bar div {
  height: 100%; background: var(--c); border-radius: 999px;
  transform-origin: left center;
  box-shadow: 0 0 10px -2px var(--c);
  animation: qs-grow 680ms cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
}
.qs-w .p {
  text-align: right; color: #D4D4D4;
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
}

/* ── Crisp Tinted Badges ── */
.pill {
  display: inline-block; padding: 2px 9px; font-size: 11px; font-weight: 600;
  letter-spacing: 0.02em; border: 1px solid; border-radius: 999px; white-space: nowrap;
  font-family: 'Inter', sans-serif;
  transition: filter 140ms ease;
}
.pill:hover { filter: brightness(1.12); }

/* ── 52-Week Range Bar ── */
.qs-range { margin-top: 6px; }
.qs-range .track { position: relative; height: 5px; background: #181818; border-radius: 999px; margin: 5px 0; }
.qs-range .fill {
  position: absolute; top: 0; bottom: 0; left: 0; border-radius: 999px;
  background: linear-gradient(90deg, rgba(var(--up-rgb), 0.25), var(--up));
  box-shadow: 0 0 10px rgba(var(--up-rgb), 0.4);
  transform-origin: left center;
  animation: qs-grow 760ms cubic-bezier(0.2, 0.8, 0.2, 1) backwards;
}
.qs-range .dot {
  position: absolute; top: -3px; width: 3px; height: 11px; background: #FFFFFF;
  border-radius: 1px; transform: translateX(-50%);
  box-shadow: 0 0 8px rgba(255, 255, 255, 0.72);
}
.qs-range .lbls {
  display: flex; justify-content: space-between; font-size: 11.5px; color: var(--dim);
  font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
}

/* ── News List ── */
.qs-news { padding: 2px 0 4px; }
.qs-news-item {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 18px;
  padding: 13px 16px; border-bottom: 1px solid #171717;
  transition: background-color 160ms ease, box-shadow 160ms ease;
}
.qs-news-item:hover {
  background: rgba(var(--up-rgb), 0.05);
  box-shadow: inset 2px 0 0 var(--up);
}
.qs-news-item:last-child { border-bottom: none; }
.qs-news-body { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.qs-news-badges { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.qs-news-item a {
  color: var(--text); text-decoration: none; font-size: 14px; font-weight: 500; line-height: 1.45;
  font-family: 'Inter', sans-serif;
  transition: color 140ms ease;
}
.qs-news-item a:hover { color: var(--up-hi); }
.qs-news-title-plain { color: var(--text); font-size: 14px; font-weight: 500; line-height: 1.45; }
.qs-news-meta {
  font-size: 12px; color: var(--dim); white-space: nowrap; flex-shrink: 0; padding-top: 2px;
  font-family: 'Inter', sans-serif;
}

/* ── Key Dates ── */
.qs-date-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 11px 16px; border-bottom: 1px solid #171717; font-size: 13px;
  transition: background-color 140ms ease;
}
.qs-date-row:hover { background: rgba(var(--up-rgb), 0.045); }
.qs-date-row:last-child { border-bottom: none; }
.qs-date-row .k { color: var(--muted); font-size: 12.5px; font-weight: 500; }
.qs-date-row .v { color: var(--text); font-weight: 500; }

/* ── Equity Research Tearsheet ── */
.qs-profile-head {
  display: flex; justify-content: space-between; align-items: flex-start;
  flex-wrap: wrap; gap: 14px; padding: 16px 16px 10px;
}
.qs-profile-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 22px; font-weight: 700; color: var(--text); line-height: 1.2; letter-spacing: -0.02em;
}
.qs-profile-meta {
  font-size: 12.5px; color: var(--muted); margin-top: 6px; display: flex; flex-wrap: wrap;
  gap: 10px; align-items: center;
}
.qs-profile-meta a { color: var(--up-hi); text-decoration: none; transition: color 140ms ease; }
.qs-profile-meta a:hover { text-decoration: underline; }
.qs-profile-summary {
  padding: 0 16px 16px; font-size: 13px; color: #D4D4D4; line-height: 1.65; max-width: 110ch;
}

/* ── Equity Research 2x2 Brief Grid ── */
.qs-brief-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px; margin-top: 12px;
}
@media (max-width: 820px) { .qs-brief-grid { grid-template-columns: 1fr; } }
.qs-brief-cell {
  background: linear-gradient(180deg, #151515 0%, #101010 100%);
  border: 1px solid var(--line); border-radius: 9px;
  padding: 13px 15px; line-height: 1.55;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.035);
  transition: border-color 200ms ease, background-color 200ms ease, box-shadow 200ms ease;
}
.qs-brief-cell:hover {
  border-color: rgba(var(--up-rgb), 0.36);
  box-shadow: 0 10px 24px -18px rgba(var(--up-rgb), 0.45);
}
.qs-brief-cell .bk {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 11px; font-weight: 700; color: var(--muted); letter-spacing: 0.06em;
  text-transform: uppercase; margin-bottom: 5px; display: block;
}
.qs-brief-cell .bv { font-size: 13px; color: var(--text); line-height: 1.55; }
.qs-brief-cat { margin-top: 12px; padding-top: 10px; border-top: 1px solid #1A1A1A; }
.qs-brief-cat .ct {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 11px; font-weight: 700; color: var(--dim); letter-spacing: 0.06em;
  text-transform: uppercase; margin-bottom: 5px; display: block;
}
.qs-brief-cat ul { margin: 0; padding-left: 18px; }
.qs-brief-cat li { font-size: 13px; color: #D4D4D4; line-height: 1.5; margin: 3px 0; }
.qs-brief-cat li::marker { color: var(--up); }

/* ── Beginner Explainer Body ── */
.qs-exp-sec { font-size: 12.5px; color: #D4D4D4; line-height: 1.6; margin: 4px 0 8px; }
.qs-exp-sec b { color: var(--text); }
.qs-exp-list { margin: 4px 0 8px; padding-left: 18px; }
.qs-exp-list li { font-size: 12.5px; color: var(--muted); line-height: 1.55; margin: 3px 0; }
.qs-exp-list li::marker { color: var(--up); }
.qs-exp-list li b { color: var(--text); }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
</style>
"""

HIDE_SIDEBAR_CSS = """
<style>
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
  display: none !important;
  width: 0 !important;
  min-width: 0 !important;
}
.block-container { max-width: 100% !important; }
</style>
"""

st.markdown(BASE_CSS, unsafe_allow_html=True)


# ───────────────────────── HELPERS ─────────────────────────
def rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"


def tone(x: float) -> str:
    if x is None or not np.isfinite(x):
        return NEUTRAL
    return UP if x > 0 else DOWN if x < 0 else NEUTRAL


def panel_head(title: str, note: str = "") -> None:
    note_html = f'<span class="n">{escape(str(note))}</span>' if note else ""
    st.markdown(
        f'<div class="qs-ph"><span class="h">{escape(str(title))}</span>{note_html}</div>',
        unsafe_allow_html=True,
    )


def explainer(
    what: str,
    terms: list[tuple[str, str]],
    formulas: list[tuple[str, str]] | None = None,
    label: str = "How to read this & formulas",
) -> None:
    """Collapsible plain-English guide with glossary and LaTeX formulas."""
    with st.expander(label, expanded=False):
        st.markdown(
            f'<div class="qs-exp-sec"><b>What you\'re looking at:</b> {escape(what)}</div>',
            unsafe_allow_html=True,
        )
        if terms:
            li_html = "".join(
                f"<li><b>{escape(k)}:</b> {escape(v)}</li>" for k, v in terms
            )
            st.markdown(
                f'<div class="qs-exp-sec"><b>Key terms explained</b>'
                f'<ul class="qs-exp-list">{li_html}</ul></div>',
                unsafe_allow_html=True,
            )
        if formulas:
            st.markdown('<div class="qs-exp-sec"><b>Formula(s)</b></div>', unsafe_allow_html=True)
            for caption, latex_expr in formulas:
                st.caption(caption)
                st.latex(latex_expr)


def style(
    fig: go.Figure,
    height: int = 340,
    yfmt: str | None = None,
    ysuffix: str = "",
    xsuffix: str = "",
    legend: bool = True,
) -> go.Figure:
    axis = dict(
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        linecolor=LINE,
        ticks="outside",
        tickcolor=LINE,
        ticklen=3,
        tickfont=dict(family=FONT_MONO, size=11, color=DIM),
        showspikes=True,
        spikecolor=rgba(ACCENT, 0.5),
        spikethickness=1,
        spikedash="dot",
        spikemode="across",
    )
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=34 if legend else 14, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_UI, color=MUTED, size=12),
        hovermode="x unified",
        showlegend=legend,
        legend=dict(
            orientation="h",
            y=1.03,
            yanchor="bottom",
            x=0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_UI, size=11.5, color=MUTED),
        ),
        hoverlabel=dict(
            bgcolor=PANEL,
            bordercolor=rgba(ACCENT, 0.45),
            font=dict(family=FONT_MONO, size=11.5, color=TEXT),
        ),
        xaxis=dict(**axis, ticksuffix=xsuffix),
        yaxis=dict(**axis, ticksuffix=ysuffix, tickformat=yfmt),
    )
    return fig


def glow_line(fig, x, y, color, name, hover, width=1.75, fill=False, group=None):
    """Crisp Plotly line trace with subtle luminous under-glow halo."""
    line_w = 1.85 if width < 1.85 else width
    grp = group or name
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=name,
            legendgroup=grp,
            showlegend=False,
            hoverinfo="skip",
            line=dict(color=rgba(color, 0.16), width=line_w * 2.9),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=name,
            legendgroup=grp,
            line=dict(color=color, width=line_w),
            hovertemplate=hover,
            fill="tozeroy" if fill else None,
            fillcolor=rgba(color, 0.085) if fill else None,
        )
    )


def plot(fig):
    st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False))


def fmt_mcap(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    if val >= 1e12:
        return f"${val / 1e12:.2f}T"
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.1f}M"
    return f"${val:,.0f}"


def spark(s: pd.Series, color: str, uid: str, w: int = 84, h: int = 28) -> str:
    v = s.dropna().to_numpy(float)
    if len(v) < 2:
        return ""
    lo, rng = v.min(), (v.max() - v.min()) or 1.0
    xs, ys = np.linspace(0, w, len(v)), h - 2 - (v - lo) / rng * (h - 4)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (
        f'<svg class="sp" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="filter:drop-shadow(0 0 5px {rgba(color, 0.38)})">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def pill(text: str, color: str) -> str:
    return (
        f'<span class="pill" style="color:{color};'
        f'border-color:{rgba(color, 0.32)};background:{rgba(color, 0.12)}">{escape(str(text))}</span>'
    )


def _get_finnhub_key() -> str:
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("FINNHUB_API_KEY", "")).strip()
    except Exception:
        return ""


def slide_guide(key: str, title: str, summary: str, points: list[tuple[str, str]]) -> None:
    """Mandatory comprehensive beginner explanation panel rendered smoothly on every page."""
    items = "".join(
        f'<div class="qs-guide-item"><b>{escape(k)}</b>{escape(v)}</div>'
        for k, v in points
    )
    st.markdown(
        f'<div class="qs-guide-slide" data-guide="{escape(key)}">'
        f'<div class="gt"><span style="color:{UP}">▸</span> {escape(title)}</div>'
        f'<div class="gd">{escape(summary)}</div>'
        f'<div class="qs-guide-grid">{items}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _flip_widget(html_body: str, height: int) -> None:
    st.iframe(html_body, width="stretch", height=height)


def live_flip_dcf_cards(
    dcf_base: dict,
    dcf_bull: dict,
    dcf_bear: dict,
    spot_price: float | None,
) -> None:
    """Render live-flipping DCF valuation boxes cycling Base / Bull / Conservative every ~2.8s."""
    frames = []
    for label, res in (("Base Case", dcf_base), ("Bull (-0.5% WACC)", dcf_bull), ("Conservative (+0.5% WACC)", dcf_bear)):
        if not res or not res.get("ok"):
            continue
        fv = float(res["fair_value"])
        up_v = res.get("upside")
        up_txt = f"{up_v * 100:+.1f}%" if up_v is not None else "—"
        up_col = UP if (up_v or 0) >= 0 else DOWN
        frames.append({
            "mode": label,
            "ev": fmt_mcap(res["enterprise_value"]),
            "eq": fmt_mcap(res["equity_value"]),
            "fv": f"${fv:,.2f}",
            "up": up_txt,
            "up_col": up_col,
            "sub": f"WACC {res['wacc']*100:.2f}% · g {res['terminal_growth']*100:.2f}%",
            "spot": f"spot ${spot_price:,.2f}" if spot_price else "spot n/a",
            "yrs": f"{res['years']}y explicit + TV",
        })
    if not frames:
        return
    payload = json.dumps(frames)
    uid = "dcf_flip"
    html = f"""
    <!doctype html><html><head><style>
      body {{ margin:0; padding:2px 0; background:transparent; font-family:'Inter',-apple-system,sans-serif; color:{TEXT}; overflow:hidden; }}
      .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:11px; color:{DIM}; }}
      .badge {{ display:inline-flex; align-items:center; gap:6px; color:{UP}; font-weight:600; letter-spacing:0.04em; text-transform:uppercase; }}
      .dot {{ width:6px; height:6px; border-radius:99px; background:{UP}; box-shadow:0 0 8px {UP}; animation:pulse 1.6s infinite; }}
      @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:.35}} }}
      .grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
      @media (max-width:740px) {{ .grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
      .card {{
        background:linear-gradient(180deg,#131313 0%,#0B0B0B 100%);
        border:1px solid {LINE}; border-radius:10px; padding:12px 14px;
        transition:border-color 280ms ease, box-shadow 280ms ease;
      }}
      .card.flash {{ border-color:rgba(34,197,94,0.65); box-shadow:0 0 18px -8px rgba(34,197,94,0.6); }}
      .t {{ font-size:11px; font-weight:600; color:{MUTED}; letter-spacing:0.02em; }}
      .v {{ font-family:'JetBrains Mono',ui-monospace,monospace; font-size:21px; font-weight:600; margin:4px 0 4px;
            transition:transform 220ms ease, opacity 220ms ease; }}
      .v.flip {{ transform:translateY(-3px); opacity:0.45; }}
      .s {{ font-size:11.5px; color:{DIM}; }}
    </style></head><body>
      <div class="hdr">
        <span class="badge"><span class="dot"></span> LIVE DCF SCENARIO TICKER · <span id="{uid}_mode">Base Case</span></span>
        <span>Flipping scenarios every 2.8s</span>
      </div>
      <div class="grid">
        <div class="card"><div class="t">Enterprise Value</div><div class="v" id="{uid}_ev">{frames[0]['ev']}</div><div class="s" id="{uid}_yrs">{frames[0]['yrs']}</div></div>
        <div class="card"><div class="t">Equity Value</div><div class="v" id="{uid}_eq">{frames[0]['eq']}</div><div class="s">EV + Cash − Debt</div></div>
        <div class="card"><div class="t">Implied Fair Value</div><div class="v" id="{uid}_fv" style="color:{frames[0]['up_col']}">{frames[0]['fv']}</div><div class="s">{frames[0]['spot']}</div></div>
        <div class="card"><div class="t">Upside / Downside</div><div class="v" id="{uid}_up" style="color:{frames[0]['up_col']}">{frames[0]['up']}</div><div class="s" id="{uid}_sub">{frames[0]['sub']}</div></div>
      </div>
      <script>
        const frames = {payload};
        let idx = 0;
        const cards = document.querySelectorAll('.card');
        setInterval(() => {{
          if (frames.length <= 1) return;
          idx = (idx + 1) % frames.length;
          const f = frames[idx];
          const vals = document.querySelectorAll('.v');
          vals.forEach(v => v.classList.add('flip'));
          cards.forEach(c => c.classList.add('flash'));
          setTimeout(() => {{
            document.getElementById('{uid}_mode').textContent = f.mode;
            document.getElementById('{uid}_ev').textContent = f.ev;
            document.getElementById('{uid}_eq').textContent = f.eq;
            const fv = document.getElementById('{uid}_fv');
            fv.textContent = f.fv; fv.style.color = f.up_col;
            const up = document.getElementById('{uid}_up');
            up.textContent = f.up; up.style.color = f.up_col;
            document.getElementById('{uid}_sub').textContent = f.sub;
            vals.forEach(v => v.classList.remove('flip'));
          }}, 170);
          setTimeout(() => cards.forEach(c => c.classList.remove('flash')), 520);
        }}, 2800);
      </script>
    </body></html>
    """
    _flip_widget(html, height=132)


def live_flip_milestones(
    paths: np.ndarray,
    contributed: np.ndarray,
    p05: np.ndarray,
    p25: np.ndarray,
    p50: np.ndarray,
    p75: np.ndarray,
    p95: np.ndarray,
    goal_val: float,
    mc_years: int,
    basis_lbl: str,
) -> None:
    """Render live-flipping Yearly Milestones table cycling percentiles & simulated path draws."""
    rows_data = []
    # Build 4 real views of the simulated distribution to cycle every 2.5s
    rng_local = np.random.default_rng(7)
    n_p = paths.shape[1]
    sample_idx_a = int(rng_local.integers(0, n_p))
    sample_idx_b = int(rng_local.integers(0, n_p))
    for yr in range(1, mc_years + 1):
        idx_y = min(yr * 252, len(p50) - 1)
        slice_y = paths[idx_y]
        prin_y = float(contributed[idx_y])
        loss_y = float((slice_y < prin_y).mean()) * 100.0
        goal_y = float((slice_y >= float(goal_val)).mean()) * 100.0
        rows_data.append({
            "yr": f"Y{yr}",
            "p05": f"${p05[idx_y]:,.0f}",
            "p25": f"${p25[idx_y]:,.0f}",
            "p50": f"${p50[idx_y]:,.0f}",
            "p75": f"${p75[idx_y]:,.0f}",
            "p95": f"${p95[idx_y]:,.0f}",
            "sim_a": f"${float(slice_y[sample_idx_a]):,.0f}",
            "sim_b": f"${float(slice_y[sample_idx_b]):,.0f}",
            "loss": f"{loss_y:.0f}%",
            "goal": f"{goal_y:.0f}%",
            "loss_hi": loss_y > 25,
            "goal_hi": goal_y >= 50,
        })
    payload = json.dumps(rows_data)
    h_px = max(210, 48 + 38 * len(rows_data))
    html = f"""
    <!doctype html><html><head><style>
      body {{ margin:0; padding:0; background:transparent; font-family:'Inter',-apple-system,sans-serif; color:{TEXT}; overflow:hidden; }}
      .bar {{ display:flex; justify-content:space-between; align-items:center; padding:6px 12px 8px; font-size:11px; color:{DIM}; }}
      .live {{ display:inline-flex; align-items:center; gap:6px; color:{UP}; font-weight:600; text-transform:uppercase; letter-spacing:0.04em; }}
      .dot {{ width:6px; height:6px; border-radius:99px; background:{UP}; box-shadow:0 0 8px {UP}; animation:pulse 1.5s infinite; }}
      @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:.35}} }}
      table {{ width:100%; border-collapse:collapse; font-size:12px; }}
      th {{ text-align:right; color:{DIM}; font-size:10.5px; text-transform:uppercase; letter-spacing:0.04em; padding:7px 10px; border-bottom:1px solid {LINE}; }}
      th:first-child, td:first-child {{ text-align:left; }}
      td {{ text-align:right; padding:8px 10px; border-bottom:1px solid #181818; font-family:'JetBrains Mono',ui-monospace,monospace; transition:background-color 240ms ease, color 200ms ease, opacity 180ms ease; }}
      tr:last-child td {{ border-bottom:none; }}
      .flip {{ opacity:0.4; }}
      .flash td {{ background:rgba(34,197,94,0.08); }}
    </style></head><body>
      <div class="bar">
        <span class="live"><span class="dot"></span> LIVE TAPE · <span id="mode_lbl">Median &amp; Range ({escape(basis_lbl)})</span></span>
        <span>Cycling every 2.5s</span>
      </div>
      <table>
        <thead><tr><th>Yr</th><th>P05</th><th id="col_mid">P50 Median</th><th>P95</th><th>Loss</th><th>Goal</th></tr></thead>
        <tbody id="tbody"></tbody>
      </table>
      <script>
        const rows = {payload};
        const modes = [
          {{ name: "Median & Range ({escape(basis_lbl)})", hdr: "P50 Median", field: "p50", col: "{TEXT}" }},
          {{ name: "Conservative Band (P25)", hdr: "P25 Lower", field: "p25", col: "{MUTED}" }},
          {{ name: "Optimistic Band (P75)", hdr: "P75 Upper", field: "p75", col: "{UP}" }},
          {{ name: "Live Simulated Path #A", hdr: "Path #A", field: "sim_a", col: "{UP_HI}" }},
          {{ name: "Live Simulated Path #B", hdr: "Path #B", field: "sim_b", col: "{UP_HI}" }},
        ];
        let mIdx = 0;
        const tbody = document.getElementById("tbody");
        function render(flash) {{
          const m = modes[mIdx];
          document.getElementById("mode_lbl").textContent = m.name;
          document.getElementById("col_mid").textContent = m.hdr;
          tbody.innerHTML = rows.map(r => `
            <tr class="${{flash ? 'flash' : ''}}">
              <td style="font-weight:600">${{r.yr}}</td>
              <td style="color:{DOWN}">${{r.p05}}</td>
              <td style="color:${{m.col}};font-weight:600">${{r[m.field]}}</td>
              <td style="color:{UP}">${{r.p95}}</td>
              <td style="color:${{r.loss_hi ? '{DOWN}' : '{MUTED}'}}">${{r.loss}}</td>
              <td style="color:${{r.goal_hi ? '{UP}' : '{MUTED}'}}">${{r.goal}}</td>
            </tr>
          `).join("");
        }}
        render(false);
        setInterval(() => {{
          mIdx = (mIdx + 1) % modes.length;
          tbody.classList.add("flip");
          setTimeout(() => {{
            render(true);
            tbody.classList.remove("flip");
          }}, 160);
          setTimeout(() => {{
            document.querySelectorAll("tr.flash").forEach(tr => tr.classList.remove("flash"));
          }}, 520);
        }}, 2500);
      </script>
    </body></html>
    """
    _flip_widget(html, height=h_px)


# ───────────────────────── CACHED ADAPTERS ─────────────────────────
@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def load_prices(tickers: tuple, start, end) -> pd.DataFrame:
    return fetch_prices(list(tickers), start, end)


@st.cache_data(show_spinner=False, ttl=900, max_entries=8)
def load_tape_quotes(tickers: tuple) -> pd.DataFrame:
    """Fetch recent closing prices across the full stock universe for the scrolling market tape."""
    end_d = date.today() + timedelta(days=1)
    start_d = end_d - timedelta(days=14)
    return fetch_prices(list(tickers), start_d, end_d)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def load_ohlcv(ticker: str, start, end) -> pd.DataFrame:
    return fetch_ohlcv(ticker, start, end)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=128)
def load_fundamentals(ticker: str) -> dict:
    return fetch_fundamentals(ticker)


@st.cache_data(show_spinner=False, ttl=1800, max_entries=128)
def load_news(ticker: str, limit: int = 8) -> list[dict]:
    return fetch_news(ticker, limit=limit)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def load_sector_map(tickers: tuple) -> dict[str, str]:
    return fetch_sector_map(tickers)


@st.cache_data(show_spinner=False, ttl=600, max_entries=64)
def load_ticker_live_news(ticker: str, asset_name: str = "", finnhub_key: str = "") -> dict:
    return fetch_ticker_news_live(ticker, asset_name=asset_name, finnhub_key=finnhub_key, timeout=4.0, max_items=12)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def load_commodities(start, end) -> dict:
    return fetch_commodities_ohlcv(start, end)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=128)
def load_val_snapshot(ticker: str, include_statements: bool = True) -> dict:
    return fetch_valuation_snapshot(ticker, include_statements=include_statements)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def run_frontier(prices: pd.DataFrame, n: int, rf: float, seed: int):
    return simulate_portfolios(prices, n_portfolios=n, rf_annual=rf, trading_days=252, seed=seed)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def run_pypfopt_cached(prices: pd.DataFrame, rf: float, max_w: float, use_shrinkage: bool) -> dict:
    return pypfopt_optimal_portfolios(
        prices,
        rf_annual=rf,
        weight_bounds=(0.0, max_w),
        use_shrinkage=use_shrinkage,
        compounding=False,
    )


def port_stats(w: pd.Series, rets: pd.DataFrame, rf: float) -> tuple[float, float, float]:
    aligned = rets[w.index].dropna(how="any")
    if aligned.empty:
        return np.nan, np.nan, np.nan
    mu, cov = aligned.mean() * 252, aligned.cov() * 252
    wv = w.to_numpy(dtype=float)
    r = float(wv @ mu.to_numpy(dtype=float))
    var = float(wv @ cov.to_numpy(dtype=float) @ wv)
    v = float(np.sqrt(max(var, 0.0)))
    return r, v, (r - rf) / v if v > 0 else np.nan


def solve_optimal_weights(
    prices: pd.DataFrame,
    cols: list[str],
    n_port: int,
    rf: float,
    ef_engine: str,
    ef_shrinkage: bool,
    ef_max_weight: float,
) -> tuple[pd.Series | None, pd.Series | None, str, str, float]:
    """Single shared optimizer used by Efficient Frontier, Monte Carlo, Risk, and Equity Research."""
    if len(cols) < 2:
        w1 = pd.Series([1.0], index=cols) if len(cols) == 1 else None
        return w1, w1, "Single Asset", "", 1.0

    results, wmat = run_frontier(prices, n_port, rf, 42)
    cap = max(float(ef_max_weight), 1.0 / len(cols))
    note = f"Max weight raised to {cap:.2f} so weights sum to 100%." if cap > float(ef_max_weight) + 1e-6 else ""

    if ef_engine == "PyPortfolioOpt (Exact)":
        try:
            opt_exact = run_pypfopt_cached(prices, rf, cap, ef_shrinkage)
            w_ms = pd.Series(opt_exact["max_sharpe"]["Weights"]).reindex(cols).fillna(0.0)
            w_mv = pd.Series(opt_exact["min_vol"]["Weights"]).reindex(cols).fillna(0.0)
            return w_ms, w_mv, "PyPortfolioOpt (Exact)", note, cap
        except Exception as exc:
            opt = optimal_portfolios(results, wmat, cols)
            w_ms = pd.Series(opt["max_sharpe"]["Weights"]).reindex(cols).fillna(0.0)
            w_mv = pd.Series(opt["min_vol"]["Weights"]).reindex(cols).fillna(0.0)
            return w_ms, w_mv, "Monte Carlo Sampling (fallback)", f"Exact optimizer fell back ({type(exc).__name__}: {exc}). Weights uncapped.", 1.0

    opt = optimal_portfolios(results, wmat, cols)
    w_ms = pd.Series(opt["max_sharpe"]["Weights"]).reindex(cols).fillna(0.0)
    w_mv = pd.Series(opt["min_vol"]["Weights"]).reindex(cols).fillna(0.0)
    return w_ms, w_mv, "Monte Carlo Sampling", "Dirichlet sampling does not enforce the max-weight cap.", 1.0


def selected_portfolio_weights(
    prices: pd.DataFrame,
    cols: list[str],
    n_port: int,
    rf: float,
    mc_choice: str,
    ef_engine: str,
    ef_shrinkage: bool,
    ef_max_weight: float,
) -> pd.Series:
    k = len(cols)
    w_eq = pd.Series(np.ones(k) / k, index=cols)
    if k <= 1 or mc_choice == "Equal weight":
        return w_eq
    try:
        w_ms, w_mv, _, _, _ = solve_optimal_weights(prices, cols, n_port, rf, ef_engine, ef_shrinkage, ef_max_weight)
        picked = w_ms if mc_choice == "Max Sharpe" else w_mv
        return picked if picked is not None and picked.sum() > 0 else w_eq
    except Exception:
        return w_eq


def fmt_currency(val: float | None, currency: str = "USD") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    sym = "$" if currency == "USD" else f"{currency} "
    return f"{sym}{val:,.2f}"


def fmt_href(url: str | None, text: str) -> str:
    clean = safe_href(url)
    if clean:
        return f'<a href="{escape(clean)}" target="_blank" rel="noopener noreferrer">{escape(text)}</a>'
    return f'<span class="qs-news-title-plain">{escape(text)}</span>'


# ───────────────────────── PERSISTENT WORKSPACE STATE ─────────────────────────
_DEFAULTS = {
    "active_view": "Terminal (Overview)",
    "nav_markets": "Terminal (Overview)",
    "nav_portfolio": None,
    "ws_preset": "Mega-Cap Tech",
    "ws_tickers": "AAPL, MSFT, NVDA, GOOGL, SPY",
    "ws_start": date.today() - timedelta(days=365 * 3),
    "ws_end": date.today(),
    "ws_rf": 0.04,
    "ws_n_port": 10000,
    "ws_roll": 63,
    "ws_mc_choice": "Max Sharpe",
    "ws_mc_years": 3,
    "ws_mc_paths": 1000,
    "ws_mc_start": 100_000,
    "ws_ef_engine": "PyPortfolioOpt (Exact)",
    "ws_ef_shrinkage": True,
    "ws_ef_max_weight": 0.60,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _sync(src: str, dst: str) -> None:
    st.session_state[dst] = st.session_state[src]


def _apply_preset() -> None:
    choice = st.session_state.get("sb_preset")
    if choice in WATCHLIST_PRESETS:
        st.session_state["ws_preset"] = choice
        st.session_state["ws_tickers"] = WATCHLIST_PRESETS[choice]
        st.session_state["sb_tickers"] = WATCHLIST_PRESETS[choice]


def _append_preset() -> None:
    choice = st.session_state.get("sb_preset")
    if choice in WATCHLIST_PRESETS:
        cur = [t.strip().upper() for t in str(st.session_state.get("ws_tickers", "")).replace(";", ",").split(",") if t.strip()]
        add = [t.strip().upper() for t in WATCHLIST_PRESETS[choice].replace(";", ",").split(",") if t.strip()]
        merged = list(dict.fromkeys(cur + add))[:45]
        joined = ", ".join(merged)
        st.session_state["ws_preset"] = choice
        st.session_state["ws_tickers"] = joined
        st.session_state["sb_tickers"] = joined


def _on_markets_change() -> None:
    val = st.session_state.get("nav_markets")
    if val in MARKETS_VIEWS:
        st.session_state["active_view"] = val
        st.session_state["nav_portfolio"] = None


def _on_portfolio_change() -> None:
    val = st.session_state.get("nav_portfolio")
    if val in PORTFOLIO_VIEWS:
        st.session_state["active_view"] = val
        st.session_state["nav_markets"] = None


def _select_equity_research() -> None:
    st.session_state["active_view"] = EQUITY_RESEARCH_VIEW
    st.session_state["nav_markets"] = None
    st.session_state["nav_portfolio"] = None


active_view = st.session_state["active_view"]

# ───────────────────────── CONTEXT-AWARE SIDEBAR ─────────────────────────
if active_view not in SIDEBAR_VIEWS:
    st.markdown(HIDE_SIDEBAR_CSS, unsafe_allow_html=True)
else:
    st.session_state["sb_preset"] = st.session_state["ws_preset"]
    st.session_state["sb_tickers"] = st.session_state["ws_tickers"]
    st.session_state["sb_start"] = st.session_state["ws_start"]
    st.session_state["sb_end"] = st.session_state["ws_end"]
    st.session_state["sb_rf"] = float(st.session_state["ws_rf"])
    st.session_state["sb_roll"] = st.session_state["ws_roll"]

    with st.sidebar:
        st.markdown('<div class="qs-brand" style="margin-bottom:14px">QUANT<i>▪</i>SUITE</div>', unsafe_allow_html=True)
        preset_col, btn_col, add_col = st.columns([2.0, 0.9, 0.85], vertical_alignment="bottom")
        preset_col.selectbox(
            "Watchlist presets",
            list(WATCHLIST_PRESETS.keys()),
            key="sb_preset",
            on_change=_sync,
            args=("sb_preset", "ws_preset"),
        )
        btn_col.button("Apply", on_click=_apply_preset, width="stretch")
        add_col.button("+ Add", on_click=_append_preset, width="stretch")

        st.text_input("Tickers", key="sb_tickers", on_change=_sync, args=("sb_tickers", "ws_tickers"))
        c1, c2 = st.columns(2)
        c1.date_input("From", key="sb_start", on_change=_sync, args=("sb_start", "ws_start"))
        c2.date_input("To", key="sb_end", on_change=_sync, args=("sb_end", "ws_end"))
        st.slider(
            "Risk-free rate (annual)", 0.0, 0.10, step=0.0025, format="%.4f",
            key="sb_rf", on_change=_sync, args=("sb_rf", "ws_rf"),
        )
        st.markdown("---")
        st.select_slider(
            "Rolling Sharpe window (days)", [21, 42, 63, 126, 252],
            key="sb_roll", on_change=_sync, args=("sb_roll", "ws_roll"),
        )

# Read active parameters from persistent workspace state
raw = st.session_state["ws_tickers"]
start = st.session_state["ws_start"]
end = st.session_state["ws_end"]
rf = float(st.session_state["ws_rf"])
n_port = int(st.session_state["ws_n_port"])
roll = int(st.session_state["ws_roll"])
mc_choice = st.session_state["ws_mc_choice"]
mc_years = int(st.session_state["ws_mc_years"])
mc_paths = int(st.session_state["ws_mc_paths"])
mc_start = float(st.session_state["ws_mc_start"])
ef_engine = st.session_state["ws_ef_engine"]
ef_shrinkage = bool(st.session_state["ws_ef_shrinkage"])
ef_max_weight = float(st.session_state["ws_ef_max_weight"])

tickers = tuple(dict.fromkeys(t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()))[:45]

# Render header + navigation bar BEFORE any data gate so users are never locked out
# when a sidebar-hidden view hits an empty/failed ticker lookup.
st.markdown(
    f'<div class="qs-top"><span class="qs-brand">QUANT<i>▪</i>SUITE</span>'
    f'<span class="qs-status"><span class="mono">{start:%Y-%m-%d} → {end:%Y-%m-%d}</span> &nbsp;·&nbsp; '
    f'rf <span class="mono">{rf*100:.2f}%</span></span></div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown('<div style="padding:10px 14px 4px">', unsafe_allow_html=True)
    nav_c1, nav_c2, nav_c3, nav_c4, nav_c5 = st.columns([1.4, 1.5, 1.1, 0.75, 1.6], vertical_alignment="bottom")
    with nav_c1:
        nav_c1.markdown('<span class="qs-nav-label">Markets</span>', unsafe_allow_html=True)
        nav_c1.selectbox(
            "Markets", MARKETS_VIEWS, placeholder="Select view…",
            label_visibility="collapsed", key="nav_markets", on_change=_on_markets_change,
        )
    with nav_c2:
        nav_c2.markdown('<span class="qs-nav-label">Portfolio &amp; Research</span>', unsafe_allow_html=True)
        nav_c2.selectbox(
            "Portfolio & Research", PORTFOLIO_VIEWS, placeholder="Select view…",
            label_visibility="collapsed", key="nav_portfolio", on_change=_on_portfolio_change,
        )
    with nav_c3:
        nav_c3.markdown('<span class="qs-nav-label">Standalone View</span>', unsafe_allow_html=True)
        nav_c3.button(
            "Equity Research", key="nav_equity_research_btn",
            type="primary" if active_view == EQUITY_RESEARCH_VIEW else "secondary",
            on_click=_select_equity_research, width="stretch",
        )
    with nav_c4:
        nav_c4.markdown('<span class="qs-nav-label">Cache</span>', unsafe_allow_html=True)
        if nav_c4.button("Refresh", key="nav_refresh_cache", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    with nav_c5:
        nav_c5.markdown(
            f'<div class="qs-nav-active">Active view: <b>{escape(active_view)}</b></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

if not tickers:
    st.info("Enter at least one ticker on Terminal (Overview) or Portfolio views.")
    st.stop()

with st.spinner("Loading market data"):
    prices = load_prices(tickers, start, end)
if prices is None or prices.empty:
    st.error("No price data returned. Check the tickers/date range or click Refresh.")
    st.stop()

cols = list(prices.columns)
color_of = {t: SERIES[i % len(SERIES)] for i, t in enumerate(cols)}
metrics_df = summary_metrics(prices, rf_annual=rf, trading_days=252)
rets = compute_returns(prices, method="simple").dropna(how="all")
missing = [t for t in tickers if t not in cols]
if missing:
    st.caption(f"No data returned for: {', '.join(missing)}")

# ───────────────────────── LIVE SCROLLING STOCK TAPE (ALL AVAILABLE STOCKS) ─────────────────────────
tape_syms = tuple(dict.fromkeys(list(cols) + all_preset_tickers()))
tape_px = load_tape_quotes(tape_syms)
tape_items = []
for t in tape_syms:
    s_t = None
    if tape_px is not None and not tape_px.empty and t in tape_px.columns:
        s_t = tape_px[t].dropna()
    if (s_t is None or s_t.empty) and t in prices.columns:
        s_t = prices[t].dropna()
    if s_t is None or s_t.empty:
        continue
    lv = float(s_t.iloc[-1])
    if not np.isfinite(lv):
        continue
    pv = float(s_t.iloc[-2]) if len(s_t) > 1 and np.isfinite(s_t.iloc[-2]) and s_t.iloc[-2] != 0 else np.nan
    chg_v = (lv / pv - 1.0) if np.isfinite(pv) else np.nan
    px_txt = f"${lv:,.2f}"
    chg_txt = f'{"+" if chg_v >= 0 else ""}{chg_v*100:.2f}%' if np.isfinite(chg_v) else "—"
    tape_items.append(
        f'<span class="qs-quote"><span class="sym">{escape(t)}</span>'
        f'<span class="px">{px_txt}</span>'
        f'<span class="chg" style="color:{tone(chg_v)}">{chg_txt}</span></span>'
    )

if tape_items:
    track_html = "".join(tape_items)
    dur_s = max(35, int(len(tape_items) * 1.45))
    st.markdown(
        f'<div class="qs-tape-wrap">'
        f'<span class="qs-tape-badge"><i></i>LIVE MARKETS ({len(tape_items)})</span>'
        f'<div class="qs-tape-viewport">'
        f'<div class="qs-tape-track" style="animation-duration:{dur_s}s">'
        f'<div class="qs-tape-group">{track_html}</div>'
        f'<div class="qs-tape-group" aria-hidden="true">{track_html}</div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

# ───────────────────────── VIEW: TERMINAL (OVERVIEW) ─────────────────────────
if active_view == "Terminal (Overview)":
    slide_guide(
        "term",
        "Terminal Overview — How Your Selected Stocks Are Performing Side-by-Side",
        "This home dashboard compares every stock in your sidebar watchlist over the date range you chose. Use it as your morning scoreboard to see which stocks grew fastest, which dropped the hardest, and which ones are moving smoothly vs. swinging wildly.",
        [
            ("Top KPI Cards & Mini Sparklines", "Each box summarizes one stock. The big number is its Sharpe Ratio (reward vs. bumpiness — above 1.0 is solid, above 2.0 is strong). Ret shows average yearly gain; Vol shows how bumpy the ride was; the mini line shows the last 60 days."),
            ("Normalized Performance (Left Chart)", "Rebases every stock to 0% on Day 1 so a $50 stock and a $500 stock compete on an equal playing field. Higher lines gained more percentage growth from the starting date."),
            ("Drawdown Chart (Right Chart)", "Shows how far each stock fell below its previous all-time high inside this window. Shallow drops mean steadier holding; deep valleys mean steeper temporary losses to stomach."),
            ("Sharpe & Sortino Ranking Table", "Sorts your stocks from best to worst risk-adjusted payoff. Sortino is like Sharpe except it only punishes painful downward drops—not upward rallies."),
            ("Performance Matrix & Technical Signals", "Performance Matrix shows total return over 1 Day up to 1 Year + YTD. RSI (0–100) flags hot rallies (≥70 Overbought) or oversold dips (≤30), while 50D/200D moving averages show Uptrend vs. Downtrend."),
            ("Rolling Sharpe, Distribution & Sharpe Map", "Rolling Sharpe shows if a stock's reward-to-risk is improving recently. The Histogram shows how wide daily moves get, and the Sharpe Map colors top performers bright green."),
        ],
    )
    cards = ""
    for t in cols:
        m = metrics_df.loc[t]
        cards += (
            f'<div class="qs-kpi">'
            f'<div class="t"><span class="sym">{escape(t)}</span><span>Sharpe</span></div>'
            f'<div class="v">{m["Sharpe"]:.2f}</div>'
            f'{spark(prices[t].tail(60), tone(m["Ann. Return"]), t)}'
            f'<div class="s">'
            f'<span>Ret <b style="color:{tone(m["Ann. Return"])}">{pct(m["Ann. Return"], 1, True)}</b></span>'
            f'<span>Vol <b style="color:{TEXT}">{pct(m["Ann. Volatility"])}</b></span>'
            f'</div></div>'
        )
    st.markdown(f'<div class="qs-kpis">{cards}</div>', unsafe_allow_html=True)

    a, b = st.columns(2, gap="small")
    with a, st.container(border=True):
        panel_head("Normalized Performance", "% change since start")
        fig = go.Figure()
        norm = (prices / prices.iloc[0] - 1) * 100
        for t in cols:
            glow_line(fig, norm.index, norm[t], color_of[t], t, f"{t}  %{{y:+.2f}}%<extra></extra>")
        fig.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
        y_min, y_max = float(np.nanmin(norm.to_numpy())), float(np.nanmax(norm.to_numpy()))
        y_span = max(y_max - y_min, 10.0)
        fig.update_yaxes(range=[y_min - y_span * 0.08, y_max + y_span * 0.16])
        plot(style(fig, 355, ysuffix="%"))
        explainer(
            "Tracks how every asset grew or shrank relative to the same starting date (all rebased to 0%), so you can compare winners and laggards fairly regardless of share price.",
            [
                ("Normalized Return", "Percentage gain or loss from day 1 of the selected date range."),
                ("0% Baseline", "Dotted line separating overall gains (above) from losses (below)."),
            ],
            [("Normalized Return (%)", r"R_{\text{norm}}(t) = \left(\frac{P_t}{P_0} - 1\right) \times 100")],
        )

    with b, st.container(border=True):
        panel_head("Drawdown", "% below running peak")
        fig = go.Figure()
        dd = (prices / prices.cummax() - 1) * 100
        for t in cols:
            glow_line(fig, dd.index, dd[t], color_of[t], t, f"{t}  %{{y:.2f}}%<extra></extra>", fill=True)
        fig.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
        dd_min = float(np.nanmin(dd.to_numpy()))
        dd_span = max(abs(dd_min), 5.0)
        fig.update_yaxes(range=[dd_min - dd_span * 0.08, dd_span * 0.05])
        plot(style(fig, 355, ysuffix="%"))
        explainer(
            "Shows how far each asset fell below its previous all-time high during this period. Deeper troughs mean tougher losses to sit through.",
            [
                ("Running Peak", "The highest price the asset had reached up to that date."),
                ("Max Drawdown (MDD)", "The single worst peak-to-trough percentage drop."),
            ],
            [("Drawdown & Max Drawdown", r"DD_t = \frac{P_t}{\max_{s \le t} P_s} - 1, \quad \mathrm{MDD} = \min_t DD_t")],
        )

    with st.container(border=True):
        panel_head("Sharpe Ranking", "sorted descending")
        rk = metrics_df.sort_values("Sharpe", ascending=False)
        rows = ""
        for i, (t, m) in enumerate(rk.iterrows(), 1):
            s = m["Sharpe"]
            rows += (
                f'<tr><td style="color:{DIM};font-family:{FONT_MONO}">{i}</td>'
                f'<td class="tk"><span style="color:{color_of.get(t, TEXT)}">▪</span> {escape(t)}</td>'
                f'<td style="color:{tone(m["Ann. Return"])}">{pct(m["Ann. Return"], 2, True)}</td>'
                f'<td>{pct(m["Ann. Volatility"], 2)}</td>'
                f'<td style="color:{tone(s)};font-weight:600">{s:.2f}</td>'
                f'<td style="color:{tone(m["Sortino"])}">{m["Sortino"]:.2f}</td>'
                f'<td style="color:{DOWN}">{pct(m["Max Drawdown"], 1)}</td></tr>'
            )
        st.markdown(
            '<table class="qs-tbl"><tr><th>#</th><th>Ticker</th><th>Ann. Return</th><th>Ann. Vol</th>'
            f'<th>Sharpe</th><th>Sortino</th><th>Max DD</th></tr>{rows}</table><div style="height:6px"></div>',
            unsafe_allow_html=True,
        )
        explainer(
            "Ranks your watchlist by risk-adjusted return (Sharpe Ratio), helping spot assets that reward you well for the volatility you take.",
            [
                ("Ann. Return", "Average daily return scaled to 252 trading days per year."),
                ("Ann. Vol", "Yearly price swing size; higher means bumpier returns."),
                ("Sharpe Ratio", "Excess return earned per unit of total volatility (higher is better)."),
                ("Sortino Ratio", "Like Sharpe, except it only penalizes downside (losing) volatility."),
                ("Max DD", "Largest peak-to-trough drop recorded in the selected window."),
            ],
            [
                ("Sharpe Ratio", r"S = \frac{R_p - R_f}{\sigma_p}"),
                ("Sortino Ratio", r"\text{Sortino} = \frac{R_p - R_f}{\sigma_d}"),
            ],
        )

    def _cell(v, cap):
        if v is None or not np.isfinite(v):
            return f'<td style="color:{DIM}">—</td>'
        return f'<td style="background:{rgba(tone(v), min(abs(v) / cap, 1) * 0.24)};color:{tone(v)}">{v*100:+.1f}%</td>'

    def _txt(v):
        return f'<td style="color:{DIM}">—</td>' if not np.isfinite(v) else f'<td style="color:{tone(v)}">{v*100:+.1f}%</td>'

    a, b = st.columns([1.15, 1], gap="small")
    with a, st.container(border=True):
        panel_head("Performance Matrix", "total return by horizon")
        periods = [("1D", 1, 0.03), ("1W", 5, 0.06), ("1M", 21, 0.12), ("3M", 63, 0.2), ("6M", 126, 0.3), ("1Y", 252, 0.5)]
        rows = ""
        for t in cols:
            p = prices[t].dropna()
            cells = "".join(_cell(p.iloc[-1] / p.iloc[-1 - n] - 1 if len(p) > n else np.nan, cap) for _, n, cap in periods)
            prev = p[p.index.year < p.index[-1].year]
            cells += _cell(p.iloc[-1] / (prev.iloc[-1] if len(prev) else p.iloc[0]) - 1, 0.4)
            rows += f'<tr><td class="tk"><span style="color:{color_of[t]}">▪</span> {escape(t)}</td>{cells}</tr>'
        heads = "".join(f"<th>{n}</th>" for n, _, _ in periods)
        st.markdown(
            f'<table class="qs-tbl sm"><tr><th>Ticker</th>{heads}<th>YTD</th></tr>{rows}</table><div style="height:6px"></div>',
            unsafe_allow_html=True,
        )
    with b, st.container(border=True):
        panel_head("Technical Signals", "RSI 14 · moving averages")
        rows = ""
        for t in cols:
            p = prices[t].dropna()
            ind_t = add_indicators(pd.DataFrame({"Close": p}))
            rsi_s = ind_t["RSI14"].dropna()
            rsi = float(rsi_s.iloc[-1]) if not rsi_s.empty else np.nan
            if np.isfinite(rsi):
                rs_pill = pill("Overbought", DOWN) if rsi >= 70 else pill("Oversold", UP) if rsi <= 30 else pill("Neutral", MUTED)
                rsi_cell = f"{rsi:.0f} {rs_pill}"
            else:
                rsi_cell = f"— {pill('N/A', MUTED)}"
            last_p = float(p.iloc[-1])
            ma50 = float(ind_t["SMA50"].iloc[-1]) if pd.notna(ind_t["SMA50"].iloc[-1]) else np.nan
            ma200 = float(ind_t["SMA200"].iloc[-1]) if pd.notna(ind_t["SMA200"].iloc[-1]) else np.nan
            v50 = (last_p / ma50 - 1.0) if (np.isfinite(ma50) and ma50 > 0) else np.nan
            v200 = (last_p / ma200 - 1.0) if (np.isfinite(ma200) and ma200 > 0) else np.nan
            hi252 = float(p.tail(252).max()) if not p.empty else np.nan
            from_hi = (last_p / hi252 - 1.0) if (np.isfinite(hi252) and hi252 > 0) else np.nan
            if np.isfinite(ma50) and np.isfinite(ma200):
                tr = pill("Uptrend", UP) if last_p > ma50 > ma200 else pill("Downtrend", DOWN) if last_p < ma50 < ma200 else pill("Mixed", NEUTRAL)
            elif np.isfinite(ma50):
                tr = pill("Above 50D", UP) if last_p > ma50 else pill("Below 50D", DOWN)
            else:
                tr = pill("N/A", MUTED)
            rows += (
                f'<tr><td class="tk"><span style="color:{color_of[t]}">▪</span> {escape(t)}</td>'
                f'<td>{rsi_cell}</td>{_txt(v50)}{_txt(v200)}{_txt(from_hi)}<td>{tr}</td></tr>'
            )
        st.markdown(
            '<table class="qs-tbl sm"><tr><th>Ticker</th><th>RSI</th><th>vs 50D</th><th>vs 200D</th><th>vs 52W Hi</th><th>Trend</th></tr>'
            f'{rows}</table><div style="height:6px"></div>',
            unsafe_allow_html=True,
        )

    a, b, c = st.columns([1.25, 1, 1], gap="small")
    with a, st.container(border=True):
        panel_head("Rolling Sharpe", f"{roll}-day window")
        fig = go.Figure()
        rs = ((rets.rolling(roll).mean() * 252 - rf) / (rets.rolling(roll).std() * np.sqrt(252))).dropna(how="all")
        for t in cols:
            glow_line(fig, rs.index, rs[t], color_of[t], t, f"{t}  %{{y:.2f}}<extra></extra>")
        fig.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
        plot(style(fig, 315, yfmt=".1f"))
        explainer(
            "Tracks how each asset's Sharpe Ratio evolved over time using a sliding window of trading days.",
            [
                ("Rolling Window", f"Looks at the most recent {roll} trading days at every point on the chart."),
                ("Above 0", "Returns beat the risk-free rate over that recent window."),
            ],
            [("Rolling Sharpe", r"S_{t,w} = \frac{\bar{r}_{t,w} \cdot 252 - R_f}{\sigma_{t,w} \cdot \sqrt{252}}")],
        )
    with b, st.container(border=True):
        panel_head("Daily Return Distribution", "frequency")
        fig = go.Figure()
        for t in cols:
            fig.add_trace(
                go.Histogram(
                    x=rets[t].dropna() * 100, name=t, nbinsx=55, opacity=0.55,
                    marker=dict(color=color_of[t], line=dict(width=0)),
                    hovertemplate=f"{t}<br>%{{x:.2f}}%  n=%{{y}}<extra></extra>",
                )
            )
        fig.update_layout(barmode="overlay", bargap=0.04)
        plot(style(fig, 315, xsuffix="%", legend=False).update_layout(hovermode="closest"))
        explainer(
            "A histogram of daily percentage moves. Wider spreads mean bigger day-to-day swings and higher tail risk.",
            [
                ("Fat Tails", "More extreme winning or losing days than a smooth bell curve predicts."),
                ("Correlation (ρ)", "Measures how closely two assets move together, from -1 (opposite) to +1 (in lockstep)."),
            ],
            [("Pearson Correlation", r"\rho_{X,Y} = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}")],
        )
    with c, st.container(border=True):
        panel_head("Sharpe Map", "green = higher · red = negative")
        sh = metrics_df["Sharpe"].dropna()
        if sh.empty:
            st.info("Insufficient history to compute Sharpe ratios.")
        else:
            lim = max(float(sh.abs().max()), 0.5)
            fig = go.Figure(
                go.Treemap(
                    labels=list(sh.index), parents=[""] * len(sh), values=(sh.abs() + 0.05).tolist(),
                    customdata=sh.to_numpy(), texttemplate="<b>%{label}</b><br>%{customdata:.2f}",
                    hovertemplate="<b>%{label}</b><br>Sharpe %{customdata:.2f}<extra></extra>",
                    marker=dict(
                        colors=sh.to_numpy(), cmin=-lim, cmax=lim, cmid=0, showscale=False,
                        colorscale=[[0, "#7F1D1D"], [0.5, "#1A1A1A"], [1, "#14532D"]],
                        line=dict(color=BG, width=2),
                    ),
                    textfont=dict(family=FONT_MONO, color=TEXT, size=12),
                    tiling=dict(pad=0),
                )
            )
            plot(style(fig, 315, legend=False).update_layout(margin=dict(l=8, r=8, t=6, b=8)))
        explainer(
            "Visual map where brighter green means stronger positive Sharpe and red means negative risk-adjusted return.",
            [("Tile Size", "Proportional to the absolute magnitude of each asset's Sharpe Ratio.")],
        )

# ───────────────────────── VIEW: EFFICIENT FRONTIER ─────────────────────────
elif active_view == "Efficient Frontier":
    if len(cols) < 2:
        st.info("The efficient frontier needs at least two assets.")
    else:
        slide_guide(
            "ef",
            "Efficient Frontier — How to Combine Stocks for Maximum Reward & Minimum Stress",
            "Never put all your eggs in one basket—but don't guess the percentages blindly either. This page tests thousands of ways to split your money across your selected stocks, helping you find the smartest blend for your comfort level.",
            [
                ("How to Read the Map (Up = Return, Left = Calm)", "Every tiny dot is one possible recipe for splitting 100% of your cash. Dots higher up made more money per year; dots further left had a smoother ride with smaller swings. The green outer curve marks the absolute best recipes mathematically possible."),
                ("Green Star (Max Sharpe) vs White Diamond (Min Vol)", "The Green Star is the 'best bang-for-your-buck' portfolio—highest return per unit of risk taken. The White Diamond is the calmest, lowest-volatility mix if protecting against big drops matters most."),
                ("Capital Allocation Line (Dashed CAL)", "Connects risk-free cash (Treasury bills) to the Green Star. Keeping part of your money in cash and the rest in the Max Sharpe mix puts you right on that dashed line—often beating risky stocks at lower stress."),
                ("Right-Side Controls & Weight Caps", "Lower 'Max weight per stock' so no single company dominates your savings. Raise 'Min weight floor' to force every stock to get at least a small slice. Pin 'Target annual return' to find the calmest portfolio that reaches a specific yearly return goal."),
                ("Custom Weight Mixer & Dollar Allocation", "Open 'Build & compare your own custom weights' to test your gut instinct against the math—then use the Dollar Allocation table below to convert percentages directly into exact dollar buy amounts."),
                ("Effective Assets & Sector Exposure", "'Spread Across' (Effective Assets) tells you whether your money is truly diversified or secretly concentrated in 1–2 bets. The Sector Exposure chart below prevents accidental over-exposure to just one industry like Tech."),
            ],
        )

        mu_a, vol_a = rets.mean() * 252, rets.std() * np.sqrt(252)
        min_asset_ret = float(np.nanmin(mu_a.to_numpy(float)))
        max_asset_ret = float(np.nanmax(mu_a.to_numpy(float)))
        tgt_lo = round(min_asset_ret * 100.0, 1)
        tgt_hi = round(max(max_asset_ret * 100.0, tgt_lo + 1.0), 1)
        tgt_default = round(float(np.clip(np.nanmean(mu_a.to_numpy(float)) * 100.0, tgt_lo, tgt_hi)), 1)

        left, right = st.columns([2.15, 1.15], gap="small")
        with right:
            with st.container(border=True):
                panel_head("Interactive Controls", "adjust to update graph")
                st.markdown('<div style="padding:8px 14px 12px">', unsafe_allow_html=True)
                ef_engine = st.selectbox(
                    "Optimizer engine",
                    ["PyPortfolioOpt (Exact)", "Monte Carlo Sampling"],
                    index=0 if st.session_state["ws_ef_engine"] == "PyPortfolioOpt (Exact)" else 1,
                    key="ef_ctrl_engine",
                )
                st.session_state["ws_ef_engine"] = ef_engine
                ef_shrinkage = st.checkbox(
                    "Smooth noisy spikes (Ledoit-Wolf)",
                    value=bool(st.session_state["ws_ef_shrinkage"]),
                    key="ef_ctrl_shrinkage",
                )
                st.session_state["ws_ef_shrinkage"] = ef_shrinkage
                ef_max_weight = st.slider(
                    "Max weight per stock (%)", 15, 100, int(round(float(st.session_state["ws_ef_max_weight"]) * 100)), 5,
                    key="ef_ctrl_max_w",
                ) / 100.0
                st.session_state["ws_ef_max_weight"] = ef_max_weight
                ef_min_w = st.slider("Min weight floor (%)", 0.0, 15.0, 0.0, 0.5, key="ef_min_weight_pct") / 100.0
                n_port_ef = st.select_slider(
                    "Random portfolios sampled", [2000, 5000, 10000, 20000, 50000],
                    value=int(st.session_state["ws_n_port"]),
                    key="ef_ctrl_nport",
                )
                st.session_state["ws_n_port"] = int(n_port_ef)
                use_target = st.checkbox("Pin a target return", value=False, key="ef_use_target")
                target_ret_pct = st.slider(
                    "Target annual return (%)",
                    min_value=float(tgt_lo),
                    max_value=float(tgt_hi),
                    value=float(tgt_default),
                    step=0.25,
                    disabled=not use_target,
                    key="ef_target_ret_pct",
                )
                c_ov1, c_ov2 = st.columns(2)
                show_curve = c_ov1.checkbox("Frontier line", value=True, key="ef_show_curve")
                show_cal = c_ov2.checkbox("CAL line", value=True, key="ef_show_cal")
                st.markdown('</div>', unsafe_allow_html=True)

        # Solve optimizations after right-hand controls are read
        max_feasible_lo = (1.0 / len(cols)) * 0.99
        lo_eff = min(ef_min_w, max_feasible_lo)
        hi_eff = max(ef_max_weight, 1.0 / len(cols))
        floor_note = f"Min weight floor capped at {lo_eff*100:.1f}% for {len(cols)} assets." if ef_min_w > max_feasible_lo + 1e-6 else ""

        with st.spinner("Optimizing portfolios"):
            results, _ = run_frontier(prices, n_port_ef, rf, 42)
            if lo_eff > 0.0 and ef_engine == "PyPortfolioOpt (Exact)":
                try:
                    opt_exact = pypfopt_optimal_portfolios(
                        prices, rf_annual=rf, weight_bounds=(lo_eff, hi_eff), use_shrinkage=ef_shrinkage, compounding=False
                    )
                    w_ms = pd.Series(opt_exact["max_sharpe"]["Weights"]).reindex(cols).fillna(0.0)
                    w_mv = pd.Series(opt_exact["min_vol"]["Weights"]).reindex(cols).fillna(0.0)
                    used_engine, fallback_note, active_cap = "PyPortfolioOpt (Exact)", floor_note, hi_eff
                except Exception:
                    w_ms, w_mv, used_engine, fallback_note, active_cap = solve_optimal_weights(
                        prices, cols, n_port_ef, rf, ef_engine, ef_shrinkage, ef_max_weight
                    )
            else:
                w_ms, w_mv, used_engine, fallback_note, active_cap = solve_optimal_weights(
                    prices, cols, n_port_ef, rf, ef_engine, ef_shrinkage, ef_max_weight
                )
                if floor_note:
                    fallback_note = f"{fallback_note} {floor_note}".strip()

            curve_df = (
                compute_frontier_curve(
                    prices,
                    rf_annual=rf,
                    weight_bounds=(lo_eff, active_cap),
                    use_shrinkage=ef_shrinkage,
                    compounding=False,
                    n_points=24,
                )
                if show_curve
                else pd.DataFrame()
            )
            w_tgt = None
            if use_target:
                tgt_res = solve_target_return_portfolio(
                    prices,
                    target_return=target_ret_pct / 100.0,
                    rf_annual=rf,
                    weight_bounds=(lo_eff, active_cap),
                    use_shrinkage=ef_shrinkage,
                    compounding=False,
                )
                if tgt_res is not None:
                    w_tgt = pd.Series(tgt_res["Weights"]).reindex(cols).fillna(0.0)
                else:
                    fallback_note = f"{fallback_note} Target return {target_ret_pct:.1f}% is infeasible under current weight bounds.".strip()

        w_eq = pd.Series(np.ones(len(cols)) / len(cols), index=cols)

        # Optional custom portfolio mixer
        w_custom = None
        with st.expander("Build & compare your own custom weights", expanded=False):
            st.caption("Adjust relative weights below — they automatically normalize to 100% and plot onto the frontier as 'Your Mix'.")
            custom_raw = {}
            c_cols = st.columns(min(4, len(cols)))
            for i_t, t in enumerate(cols):
                custom_raw[t] = c_cols[i_t % len(c_cols)].slider(
                    t, 0.0, 100.0, round(100.0 / len(cols), 1), 1.0, key=f"ef_cust_{t}"
                )
            tot_c = sum(custom_raw.values())
            if tot_c > 0:
                w_custom = pd.Series({t: v / tot_c for t, v in custom_raw.items()}).reindex(cols).fillna(0.0)

        ff = results.rename(columns={"Volatility": "vol", "Return": "ret", "Sharpe": "sharpe"})
        if fallback_note:
            st.caption(fallback_note)

        def _eff_n(w_s: pd.Series) -> float:
            denom = float(np.sum(np.square(w_s.to_numpy(float))))
            return 1.0 / denom if denom > 0 else 0.0

        r_ms, v_ms, s_ms = port_stats(w_ms, rets, rf) if w_ms is not None else (np.nan, np.nan, np.nan)
        r_mv, v_mv, s_mv = port_stats(w_mv, rets, rf) if w_mv is not None else (np.nan, np.nan, np.nan)
        r_eq, v_eq, s_eq = port_stats(w_eq, rets, rf)

        with left:
            ef_kpis = [
                ("Best Sweet Spot", f"{s_ms:.2f}" if np.isfinite(s_ms) else "—", f"Sharpe · Ret {pct(r_ms,1,True)} · Vol {pct(v_ms,1)}", UP),
                ("Calmest Mix", f"{pct(v_mv,1)}", f"Min Vol · Ret {pct(r_mv,1,True)}", TEXT),
                ("Equal Split", f"{s_eq:.2f}" if np.isfinite(s_eq) else "—", f"Ret {pct(r_eq,1,True)} · Vol {pct(v_eq,1)}", MUTED),
                ("Spread Across", f"{_eff_n(w_ms):.1f} / {len(cols)}" if w_ms is not None else "—", "effective stocks", UP),
            ]
            if w_tgt is not None:
                r_tg, v_tg, s_tg = port_stats(w_tgt, rets, rf)
                ef_kpis.append(("Your Goal Mix", f"{pct(r_tg,1,True)}", f"Vol {pct(v_tg,1)} · Sharpe {s_tg:.2f}" if np.isfinite(s_tg) else "—", UP_HI))
            st.markdown(
                '<div class="qs-kpis">'
                + "".join(
                    f'<div class="qs-kpi"><div class="t"><span>{t}</span></div>'
                    f'<div class="v" style="color:{vc}">{v}</div><div class="s"><span>{s}</span></div></div>'
                    for t, v, s, vc in ef_kpis
                )
                + "</div>",
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                shrink_lbl = "Ledoit-Wolf" if (ef_shrinkage and used_engine == "PyPortfolioOpt (Exact)") else "Sample Cov"
                cap_lbl = f"bounds {lo_eff*100:.0f}–{active_cap*100:.0f}%" if used_engine == "PyPortfolioOpt (Exact)" else "uncapped"
                panel_head("Efficient Frontier", f"{used_engine} · {shrink_lbl} · {cap_lbl} · {len(ff):,} mixes")
                fig = go.Figure()
                fig.add_trace(
                    go.Scattergl(
                        x=ff["vol"] * 100, y=ff["ret"] * 100, mode="markers", name="Portfolios",
                        marker=dict(
                            size=4, opacity=0.68, color=ff["sharpe"],
                            colorscale=[[0, "#7F1D1D"], [0.5, "#3F3F46"], [1, UP]],
                            colorbar=dict(
                                title=dict(text="Sharpe", font=dict(family=FONT_UI, size=11, color=MUTED)),
                                thickness=8, len=0.6, outlinewidth=0,
                                tickfont=dict(family=FONT_MONO, size=10.5, color=DIM),
                            ),
                        ),
                        customdata=ff["sharpe"],
                        hovertemplate="Risk (Vol) %{x:.2f}%<br>Return %{y:.2f}%<br>Sharpe %{customdata:.2f}<extra></extra>",
                    )
                )
                if show_curve and not curve_df.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=curve_df["Volatility"] * 100, y=curve_df["Return"] * 100,
                            mode="lines", name="Exact Frontier",
                            line=dict(color=UP, width=2.2),
                            hovertemplate="Frontier<br>Vol %{x:.2f}%<br>Ret %{y:.2f}%<extra></extra>",
                        )
                    )
                if show_cal and w_ms is not None and np.isfinite(v_ms) and v_ms > 0:
                    cal_x_max = max(float(np.nanmax(vol_a.to_numpy(float))) * 1.15, v_ms * 1.8)
                    cal_y_max = rf + s_ms * cal_x_max
                    fig.add_trace(
                        go.Scatter(
                            x=[0.0, cal_x_max * 100.0], y=[rf * 100.0, cal_y_max * 100.0],
                            mode="lines", name="CAL (Tangency)",
                            line=dict(color=rgba(TEXT, 0.55), width=1.4, dash="dash"),
                            hovertemplate="CAL<br>Vol %{x:.2f}%<br>Ret %{y:.2f}%<extra></extra>",
                        )
                    )
                fig.add_trace(
                    go.Scatter(
                        x=vol_a * 100, y=mu_a * 100,
                        mode="markers+text" if len(cols) <= 18 else "markers",
                        text=cols, textposition="top center",
                        name="Assets", textfont=dict(family=FONT_MONO, size=10, color=MUTED),
                        marker=dict(size=8, color="rgba(0,0,0,0)", line=dict(color=TEXT, width=1.2)),
                        hovertemplate="<b>%{text}</b><br>Vol %{x:.2f}%<br>Ret %{y:.2f}%<extra></extra>",
                    )
                )
                markers = [
                    (w_ms, "Max Sharpe", UP, "star", 16),
                    (w_mv, "Min Vol", TEXT, "diamond", 13),
                    (w_eq, "Equal Wt", MUTED, "circle", 10),
                ]
                if w_tgt is not None:
                    markers.append((w_tgt, "Target Ret", UP_HI, "cross", 13))
                if w_custom is not None:
                    markers.append((w_custom, "Your Mix", DOWN, "triangle-up", 13))
                for w, nm, col, sym, sz in markers:
                    if w is None:
                        continue
                    r_, v_, s_ = port_stats(w, rets, rf)
                    fig.add_trace(
                        go.Scatter(
                            x=[v_ * 100], y=[r_ * 100], mode="markers", name=nm,
                            marker=dict(size=sz, symbol=sym, color=col, line=dict(color=BG, width=1.2)),
                            hovertemplate=f"<b>{nm}</b><br>Vol {v_*100:.2f}%<br>Ret {r_*100:.2f}%<br>Sharpe {s_:.2f}<extra></extra>",
                        )
                    )
                plot(
                    style(fig, 500, xsuffix="%", ysuffix="%")
                    .update_layout(hovermode="closest")
                    .update_xaxes(title_text="Risk / Bumpiness (Annualized Volatility)")
                    .update_yaxes(title_text="Expected Annual Return")
                )
                if w_ms is not None and np.isfinite(s_ms) and np.isfinite(s_eq):
                    d_sh = s_ms - s_eq
                    d_vol = (v_ms - v_eq) * 100.0
                    top_tk = w_ms.idxmax()
                    top_wt = float(w_ms.max()) * 100.0
                    st.markdown(
                        f'<div class="qs-exp-sec" style="padding:2px 16px 10px">'
                        f'<b>In plain English:</b> The Max Sharpe recipe scores <b>{d_sh:+.2f}</b> higher on reward-per-risk than splitting evenly '
                        f'({d_vol:+.1f}% volatility difference). Its biggest holding is <b>{escape(top_tk)}</b> ({top_wt:.1f}%), '
                        f'behaving like <b>{_eff_n(w_ms):.1f}</b> equal-sized stocks out of {len(cols)}.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                explainer(
                    "Plots thousands of possible portfolios comparing risk (horizontal axis) vs. expected return (vertical axis). The green curve is the exact mathematical upper-left boundary.",
                    [
                        ("Max Sharpe (Star)", "Portfolio blend giving the highest excess return per unit of risk."),
                        ("Capital Allocation Line (CAL)", "Dashed line connecting cash (risk-free rate) to Max Sharpe."),
                        ("Ledoit-Wolf Shrinkage", "Gently smooths past correlation spikes so the optimizer avoids extreme bets."),
                    ],
                    [
                        ("Portfolio Return & Vol", r"\mathbb{E}[R_p] = w^\top \mu, \quad \sigma_p = \sqrt{w^\top \Sigma w}"),
                        ("Effective N", r"N_{\text{eff}} = \frac{1}{\sum_i w_i^2}"),
                    ],
                )

        with right:
            bar_groups = [(w_ms, "Max Sharpe Weights", UP), (w_mv, "Min Vol Weights", MUTED)]
            if w_tgt is not None:
                bar_groups.append((w_tgt, "Target Return Weights", UP_HI))
            for w, nm, col in bar_groups:
                if w is None:
                    continue
                r_, v_, s_ = port_stats(w, rets, rf)
                top_items = w.sort_values(ascending=False)
                top_items = top_items[top_items > 0.002].head(10) if len(cols) > 10 else top_items
                with st.container(border=True):
                    panel_head(nm, f"Sharpe {s_:.2f} · Ret {pct(r_)} · Vol {pct(v_)}")
                    bars = "".join(
                        f'<div class="qs-w" style="--c:{col}"><span class="lbl">{escape(t)}</span>'
                        f'<div class="bar"><div style="width:{max(v, 0)*100:.1f}%"></div></div>'
                        f'<span class="p">{v*100:.1f}%</span></div>'
                        for t, v in top_items.items()
                    )
                    st.markdown(bars + '<div style="height:10px"></div>', unsafe_allow_html=True)
            with st.expander("Raw weights (JSON)"):
                st.json({
                    "max_sharpe": None if w_ms is None else w_ms.round(4).to_dict(),
                    "min_vol": None if w_mv is None else w_mv.round(4).to_dict(),
                    "target_return": None if w_tgt is None else w_tgt.round(4).to_dict(),
                    "custom_mix": None if w_custom is None else w_custom.round(4).to_dict(),
                })

        # ── Portfolio Comparison Table & Dollar Allocation Calculator ──
        cmp_col, reb_col = st.columns([1.35, 1.0], gap="small")
        with cmp_col, st.container(border=True):
            panel_head("Portfolio Comparison", "return, risk & concentration")
            cmp_list = [("Max Sharpe", w_ms), ("Min Vol", w_mv), ("Equal Weight", w_eq)]
            if w_tgt is not None:
                cmp_list.append(("Target Return", w_tgt))
            if w_custom is not None:
                cmp_list.append(("Your Mix", w_custom))
            c_rows = ""
            r0_ef = rets.fillna(0.0)
            for nm, w_s in cmp_list:
                if w_s is None:
                    continue
                r_, v_, s_ = port_stats(w_s, rets, rf)
                pr_s = r0_ef @ w_s
                dn_std = pr_s[pr_s < 0].std() * np.sqrt(252) if (pr_s < 0).any() else np.nan
                sort_v = (r_ - rf) / dn_std if (np.isfinite(dn_std) and dn_std > 0) else np.nan
                eq_curve = (1.0 + pr_s).cumprod()
                mdd_v = float((eq_curve / eq_curve.cummax() - 1.0).min())
                c_rows += (
                    f'<tr><td class="tk">{escape(nm)}</td>'
                    f'<td style="color:{tone(r_)}">{pct(r_,1,True)}</td>'
                    f'<td>{pct(v_,1)}</td>'
                    f'<td style="color:{tone(s_)};font-weight:600">{s_:.2f}</td>'
                    f'<td>{f"{sort_v:.2f}" if np.isfinite(sort_v) else "—"}</td>'
                    f'<td style="color:{DOWN}">{pct(mdd_v,1)}</td>'
                    f'<td>{_eff_n(w_s):.1f}</td>'
                    f'<td>{float(w_s.max())*100:.1f}%</td></tr>'
                )
            st.markdown(
                '<div style="overflow-x:auto"><table class="qs-tbl sm">'
                '<tr><th>Strategy</th><th>Ret</th><th>Vol</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>Eff N</th><th>Max Wt</th></tr>'
                f'{c_rows}</table></div><div style="height:8px"></div>',
                unsafe_allow_html=True,
            )

        with reb_col, st.container(border=True):
            panel_head("Dollar Allocation", "translate weights into trade amounts")
            st.markdown('<div style="padding:6px 14px 4px">', unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            alloc_opts = [nm for nm, w_s in cmp_list if w_s is not None]
            alloc_choice = a1.selectbox("Strategy", alloc_opts, key="ef_alloc_choice")
            alloc_amt = a2.number_input("Capital ($)", 1000, 50_000_000, 100_000, 5000, key="ef_alloc_amt")
            st.markdown('</div>', unsafe_allow_html=True)
            w_alloc = dict(cmp_list).get(alloc_choice)
            if w_alloc is not None:
                al_rows = "".join(
                    f'<tr><td class="tk">{escape(t)}</td>'
                    f'<td>{float(w)*100:.1f}%</td>'
                    f'<td style="color:{UP if w > 0 else DIM}">${float(w)*alloc_amt:,.0f}</td></tr>'
                    for t, w in w_alloc.sort_values(ascending=False).items()
                    if float(w) >= 0.001
                )
                st.markdown(
                    '<div style="max-height:220px;overflow-y:auto"><table class="qs-tbl sm">'
                    '<tr><th>Ticker</th><th>Weight</th><th>Amount ($)</th></tr>'
                    f'{al_rows}</table></div><div style="height:6px"></div>',
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            panel_head("Sector Exposure", "active optimal weights mapped to yfinance sectors")
            st.markdown('<div style="padding:4px 14px 0">', unsafe_allow_html=True)
            sec_mode = st.radio(
                "Portfolio", ["Max Sharpe", "Min Vol", "Equal Weight"],
                horizontal=True, label_visibility="collapsed", key="sector_exp_mode",
            )
            st.markdown('</div>', unsafe_allow_html=True)
            w_sec = w_ms if sec_mode == "Max Sharpe" else w_mv if sec_mode == "Min Vol" else w_eq
            if w_sec is None or w_sec.empty:
                st.info("No optimal weights available for sector mapping.")
            else:
                sector_map = load_sector_map(tuple(cols))
                sec_df = (
                    pd.DataFrame({"Ticker": w_sec.index, "Weight": w_sec.values})
                    .assign(Sector=lambda d: d["Ticker"].map(lambda x: sector_map.get(x, "Unknown")))
                    .groupby("Sector", as_index=False)["Weight"]
                    .sum()
                    .sort_values("Weight", ascending=True)
                )
                bar_colors = [UP if i == len(sec_df) - 1 else MUTED for i in range(len(sec_df))]
                fig_sec = go.Figure(
                    go.Bar(
                        x=sec_df["Weight"] * 100, y=sec_df["Sector"], orientation="h",
                        marker=dict(color=bar_colors, line=dict(width=0)),
                        text=[f"{w * 100:.1f}%" for w in sec_df["Weight"]],
                        textposition="outside",
                        textfont=dict(family=FONT_MONO, size=11, color=TEXT),
                        hovertemplate="<b>%{y}</b><br>Weight %{x:.2f}%<extra></extra>",
                    )
                )
                h_sec = max(210, 44 * len(sec_df) + 70)
                fig_sec.update_xaxes(range=[0, max(float(sec_df["Weight"].max()) * 118, 10)], ticksuffix="%", title_text="")
                fig_sec.update_yaxes(showgrid=False, showspikes=False, tickfont=dict(family=FONT_UI, size=12, color=MUTED))
                plot(style(fig_sec, height=h_sec, xsuffix="%", legend=False).update_layout(hovermode="closest"))
                explainer(
                    "Shows how much of your optimized portfolio sits in each economic sector so you can spot hidden concentration risk.",
                    [("Sector Concentration", "If one sector exceeds ~40–50%, a single industry downturn can pull the whole portfolio down.")],
                )

# ───────────────────────── VIEW: EQUITY RESEARCH (FULL-WIDTH TEARSHEET) ─────────────────────────
elif active_view == EQUITY_RESEARCH_VIEW:
    slide_guide(
        "er",
        "Equity Research Tearsheet — Is This Stock Cheap, Fair, or Overpriced?",
        "Instead of just looking at whether a stock went up yesterday, Wall Street analysts study the actual business behind the ticker. This tearsheet gathers the company's story, financial report card, peer comparison, and intrinsic Fair Value estimate on one clean page.",
        [
            ("Company Profile & Key Report Card", "At the top, read what the business actually sells, check its size (Market Cap), 52-week price bar (whether it sits near yearly lows or highs), yearly sales (Total Revenue), and profit margin (cents kept per dollar sold)."),
            ("Beginner-Friendly Valuation Ratios", "Price vs Profit (P/E) shows how many years of current profits you're paying for—lower can mean cheaper, high means investors expect rapid growth. ROE measures how efficiently management turns shareholder cash into profit."),
            ("Live-Flipping Fair Value (DCF) Boxes", "Discounted Cash Flow estimates what one share is truly worth today based on all future cash the business could generate. The live card flips every 2.8s between Base, Bull (-0.5% discount rate), and Conservative (+0.5%) cases."),
            ("Discount Rate (WACC) & Terminal Growth", "WACC is the yearly return investors demand for holding this company's risk (higher for jumpy high-Beta stocks). Terminal Growth is the steady forever growth rate once the company matures (~2–3%, near inflation)."),
            ("Analyst Summary & Sensitivity Heatmap", "The Analyst Research Brief combines valuation, price trend, portfolio fit, risk, and live headlines into a clear verdict. Below it, the Sensitivity Heatmap turns green where the stock is undervalued across WACC/growth combinations and red where it looks expensive."),
            ("Multiples & Comps Table", "Compares your picked stock line-by-line against peers in your watchlist (P/E, EV/EBITDA, margins, ROE, and debt load) so you can see immediately whether it stands out as stronger or cheaper than rivals."),
        ],
    )

    universe = list(dict.fromkeys(list(cols) + all_preset_tickers()))
    top_l, top_c, top_r = st.columns([1.6, 1.0, 2.2], vertical_alignment="bottom")
    pick_tkr = top_l.selectbox(f"Choose from {len(universe)} stocks & ETFs", universe, key="eq_research_ticker")
    custom_eq = top_c.text_input("Or custom ticker", "", placeholder="e.g. PLTR", key="eq_custom_ticker").strip().upper()
    eq_tkr = custom_eq if custom_eq else pick_tkr
    top_r.markdown(
        f'<div class="qs-status" style="text-align:right;padding-bottom:10px">'
        f'Catalog: <b>{len(universe)}</b> symbols &nbsp;·&nbsp; Researching <b style="color:{UP}">{escape(eq_tkr)}</b></div>',
        unsafe_allow_html=True,
    )

    with st.spinner(f"Loading tearsheet for {eq_tkr}"):
        snap = load_val_snapshot(eq_tkr)
        eq_ohlcv = load_ohlcv(eq_tkr, start, end)
        eq_wire = load_ticker_live_news(eq_tkr, snap.get("name") or "", _get_finnhub_key())

    # Fallback spot, returns & 52W range (supports stocks outside sidebar watchlist too)
    if eq_tkr in prices.columns:
        px_col = prices[eq_tkr].dropna()
    elif eq_ohlcv is not None and not eq_ohlcv.empty and "Close" in eq_ohlcv.columns:
        px_col = eq_ohlcv["Close"].dropna()
    else:
        px_col = pd.Series(dtype=float)

    spot_price = snap.get("current_price")
    if spot_price is None and not px_col.empty:
        spot_price = float(px_col.iloc[-1])
    day_chg = snap.get("day_change_pct")
    if day_chg is None and len(px_col) >= 2:
        day_chg = float(px_col.pct_change().iloc[-1])
    w52_lo = snap.get("week52_low")
    w52_hi = snap.get("week52_high")
    if (w52_lo is None or w52_hi is None) and not px_col.empty:
        t252 = px_col.tail(252)
        w52_lo = w52_lo if w52_lo is not None else float(t252.min())
        w52_hi = w52_hi if w52_hi is not None else float(t252.max())

    # ── 1. Company Header & Profile Card ──
    with st.container(border=True):
        hq_parts = [p for p in (snap.get("city"), snap.get("state"), snap.get("country")) if p]
        hq_str = ", ".join(hq_parts) if hq_parts else None
        emp_str = f"{snap['employees']:,} employees" if snap.get("employees") else None
        exch_str = snap.get("exchange") or None
        web = safe_href(snap.get("website"))
        web_html = f'<a href="{escape(web)}" target="_blank" rel="noopener noreferrer">{escape(web.replace("https://","").replace("http://","").rstrip("/"))}</a>' if web else ""
        sec_pill = pill(snap["sector"], UP if not snap.get("is_etf") else MUTED) if snap.get("sector") else ""
        ind_pill = pill(snap["industry"], MUTED) if snap.get("industry") else ""
        type_pill = pill("ETF", NEUTRAL) if snap.get("is_etf") else pill("Equity", MUTED)

        meta_bits = [x for x in (exch_str, hq_str, emp_str) if x]
        meta_html = " &nbsp;·&nbsp; ".join(escape(x) for x in meta_bits)
        if web_html:
            meta_html = (meta_html + " &nbsp;·&nbsp; " if meta_html else "") + web_html

        price_block = (
            f'<div style="text-align:right">'
            f'<div class="mono" style="font-size:24px;font-weight:700;color:{TEXT}">${spot_price:,.2f}</div>'
            + (f'<div class="mono" style="font-size:13px;color:{tone(day_chg)}">{day_chg*100:+.2f}% today</div>' if day_chg is not None and np.isfinite(day_chg) else "")
            + '</div>'
            if spot_price is not None
            else ""
        )

        st.markdown(
            f'<div class="qs-profile-head">'
            f'<div>'
            f'<div class="qs-profile-title">{escape(snap.get("name") or eq_tkr)} '
            f'<span class="mono" style="color:{MUTED};font-size:15px;font-weight:500">{escape(eq_tkr)}</span></div>'
            f'<div class="qs-profile-meta">{type_pill} {sec_pill} {ind_pill} {meta_html}</div>'
            f'</div>{price_block}</div>',
            unsafe_allow_html=True,
        )
        summary_txt = snap.get("business_summary")
        if summary_txt:
            trimmed = summary_txt if len(summary_txt) <= 680 else summary_txt[:677].rsplit(" ", 1)[0] + "…"
            st.markdown(f'<div class="qs-profile-summary">{escape(trimmed)}</div>', unsafe_allow_html=True)
        elif snap.get("is_etf"):
            st.markdown(
                f'<div class="qs-profile-summary" style="color:{MUTED}">'
                f'{escape(eq_tkr)} is an exchange-traded fund (ETF). Single-company financial statements and intrinsic DCF valuation do not apply — use the price, risk, and peer metrics below.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="qs-profile-summary" style="color:{MUTED}">Company business summary unavailable from yfinance.</div>',
                unsafe_allow_html=True,
            )

    # ── 2. Key Company Facts KPI Grid (12 facts) ──
    def _pe(v):
        return f"{v:.1f}×" if v is not None and np.isfinite(v) else "—"

    def _fpct(v):
        return f"{float(v)*100:.1f}%" if v is not None and np.isfinite(v) else "—"

    div_y = snap.get("dividend_yield")
    beta_val = snap.get("beta")

    if w52_lo is not None and w52_hi is not None and w52_hi > w52_lo and spot_price is not None:
        pos_pct = max(0.0, min(100.0, (spot_price - w52_lo) / (w52_hi - w52_lo) * 100.0))
        range_sub = (
            f'<div class="qs-range">'
            f'<div class="track"><div class="fill" style="width:{pos_pct:.1f}%"></div>'
            f'<div class="dot" style="left:{pos_pct:.1f}%"></div></div>'
            f'<div class="lbls"><span>${w52_lo:,.2f}</span><span>${w52_hi:,.2f}</span></div></div>'
        )
        range_main = f"{pos_pct:.0f}% of range"
    else:
        range_sub = '<div class="s"><span>range unavailable</span></div>'
        range_main = "—"

    ev_disp = snap.get("enterprise_value")
    if ev_disp is None and snap.get("market_cap") is not None:
        ev_disp = snap["market_cap"] + (snap.get("total_debt") or 0.0) - (snap.get("cash") or 0.0)

    fact_cards = (
        f'<div class="qs-kpi"><div class="t"><span>Company Size (MCap)</span></div><div class="v">{fmt_mcap(snap.get("market_cap"))}</div><div class="s"><span>total stock value</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Total Tag (EV)</span></div><div class="v">{fmt_mcap(ev_disp)}</div><div class="s"><span>MCap + Debt − Cash</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Share Price</span></div><div class="v">{f"${spot_price:,.2f}" if spot_price is not None else "—"}</div><div class="s"><span style="color:{tone(day_chg)}">{f"{day_chg*100:+.2f}% today" if day_chg is not None and np.isfinite(day_chg) else "—"}</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>52-Week Range</span></div><div class="v" style="font-size:15px">{range_main}</div>{range_sub}</div>'
        f'<div class="qs-kpi"><div class="t"><span>Price vs Profit (P/E)</span></div><div class="v">{_pe(snap.get("trailing_pe"))}</div><div class="s"><span>last 12m earnings</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Future P/E</span></div><div class="v">{_pe(snap.get("forward_pe"))}</div><div class="s"><span>analyst estimate</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Dividend Yield</span></div><div class="v">{f"{div_y*100:.2f}%" if div_y is not None and np.isfinite(div_y) else "—"}</div><div class="s"><span>yearly cash payout</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Jumpiness (Beta)</span></div><div class="v">{f"{beta_val:.2f}" if beta_val is not None and np.isfinite(beta_val) else "—"}</div><div class="s"><span>1.0 = moves with market</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Total Revenue</span></div><div class="v">{fmt_mcap(snap.get("revenue"))}</div><div class="s"><span>annual sales</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Profit Margin</span></div><div class="v">{_fpct(snap.get("net_margin"))}</div><div class="s"><span>kept out of $1 sales</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Efficiency (ROE)</span></div><div class="v">{_fpct(snap.get("roe"))}</div><div class="s"><span>return on equity</span></div></div>'
        f'<div class="qs-kpi"><div class="t"><span>Debt Load (D/E)</span></div><div class="v">{_pe(snap.get("debt_to_equity"))}</div><div class="s"><span>debt vs equity</span></div></div>'
    )
    st.markdown(f'<div class="qs-kpis">{fact_cards}</div>', unsafe_allow_html=True)

    # ── 3. Interactive DCF Assumptions (keyed per ticker so WACC resets accurately) ──
    raw_capm = estimate_capm_wacc(rf, beta_val) * 100.0
    default_wacc = round(round(raw_capm * 4.0) / 4.0, 2)  # snap to 0.25% slider step
    with st.container(border=True):
        panel_head(
            "DCF Assumptions",
            f"CAPM Cost of Equity {default_wacc:.2f}% (rf {rf*100:.2f}%, β {beta_val:.2f})"
            if (beta_val is not None and np.isfinite(beta_val))
            else f"CAPM Cost of Equity {default_wacc:.2f}% (β unavailable, using 1.0)",
        )
        st.markdown('<div style="padding:8px 16px 12px">', unsafe_allow_html=True)
        dc1, dc2, dc3, dc4 = st.columns(4)
        dcf_growth = dc1.slider("FCF Growth Rate (%/yr)", -5.0, 35.0, 8.0, 0.5, key=f"dcf_growth_{eq_tkr}") / 100.0
        dcf_tgr = dc2.slider("Terminal Growth (%)", 0.0, 5.0, 2.5, 0.25, key=f"dcf_tgr_{eq_tkr}") / 100.0
        dcf_wacc = dc3.slider("Discount Rate / WACC (%)", 4.0, 18.0, float(default_wacc), 0.25, key=f"dcf_wacc_{eq_tkr}") / 100.0
        dcf_years = dc4.select_slider("Forecast Years", [3, 5, 7, 10], 5, key=f"dcf_years_{eq_tkr}")
        st.markdown('</div>', unsafe_allow_html=True)

    dcf_res = compute_dcf(
        fcf=snap.get("fcf"),
        cash=snap.get("cash"),
        total_debt=snap.get("total_debt"),
        shares=snap.get("shares"),
        current_price=spot_price,
        growth_rate=dcf_growth,
        terminal_growth=dcf_tgr,
        wacc=dcf_wacc,
        years=int(dcf_years),
        currency=snap.get("currency"),
        financial_currency=snap.get("financial_currency"),
    )

    # Portfolio fit via shared cached optimizer honoring sidebar settings
    w_ms_fit, w_mv_fit = None, None
    if len(cols) >= 2:
        try:
            _wms, _wmv, _, _, _ = solve_optimal_weights(prices, cols, n_port, rf, ef_engine, ef_shrinkage, ef_max_weight)
            w_ms_fit = float(_wms.get(eq_tkr, 0.0)) if _wms is not None else None
            w_mv_fit = float(_wmv.get(eq_tkr, 0.0)) if _wmv is not None else None
        except Exception:
            pass

    rsi_last_eq = v50_eq = v200_eq = None
    if eq_ohlcv is not None and not eq_ohlcv.empty:
        _ind = add_indicators(eq_ohlcv)
        _rsi = _ind["RSI14"].dropna()
        if not _rsi.empty:
            rsi_last_eq = float(_rsi.iloc[-1])
        _last_p = float(_ind["Close"].iloc[-1])
        _m50, _m200 = _ind["SMA50"].iloc[-1], _ind["SMA200"].iloc[-1]
        if np.isfinite(_m50) and _m50 > 0:
            v50_eq = _last_p / float(_m50) - 1.0
        if np.isfinite(_m200) and _m200 > 0:
            v200_eq = _last_p / float(_m200) - 1.0

    rk_eq = metrics_df.sort_values("Sharpe", ascending=False)
    sh_rank = int(list(rk_eq.index).index(eq_tkr)) + 1 if eq_tkr in rk_eq.index else None
    if eq_tkr in metrics_df.index:
        m_row_eq = metrics_df.loc[eq_tkr].to_dict()
    elif len(px_col) >= 2:
        m_single = summary_metrics(px_col.to_frame(name=eq_tkr), rf_annual=rf, trading_days=252)
        m_row_eq = m_single.loc[eq_tkr].to_dict() if eq_tkr in m_single.index else None
    else:
        m_row_eq = None

    if eq_tkr in rets.columns:
        r_eq = rets[eq_tkr].dropna()
    elif len(px_col) >= 2:
        r_eq = compute_returns(px_col.to_frame(name=eq_tkr), method="simple")[eq_tkr].dropna()
    else:
        r_eq = pd.Series(dtype=float)
    var95_eq = float(-r_eq.quantile(0.05)) if len(r_eq) >= 5 else None
    cvar95_eq = float(-r_eq[r_eq <= r_eq.quantile(0.05)].mean()) if len(r_eq) >= 5 else None

    corr_brief = {}
    if "SPY" in rets.columns and eq_tkr != "SPY" and not r_eq.empty:
        corr_brief["SPY"] = float(r_eq.corr(rets["SPY"]))
    _comm_brief = load_commodities(start, end)
    _comm_close_brief = commodity_close_panel(_comm_brief)
    if not _comm_close_brief.empty and not px_col.empty:
        _c_corr = commodity_equity_correlation(_comm_close_brief, px_col.to_frame(name=eq_tkr))
        if not _c_corr.empty and eq_tkr in _c_corr.columns:
            for c_sym, lbl in (("GC=F", "Gold"), ("CL=F", "Oil")):
                if c_sym in _c_corr.index:
                    corr_brief[lbl] = float(_c_corr.loc[c_sym, eq_tkr])

    brief = generate_analyst_brief(
        ticker=eq_tkr,
        dcf=dcf_res,
        snapshot=snap,
        metrics_row=m_row_eq,
        rsi_last=rsi_last_eq,
        vs_ma50=v50_eq,
        vs_ma200=v200_eq,
        sharpe_rank=sh_rank,
        peer_count=len(cols),
        max_sharpe_weight=w_ms_fit,
        min_vol_weight=w_mv_fit,
        corr_map=corr_brief,
        var95=var95_eq,
        cvar95=cvar95_eq,
        news_items=eq_wire.get("items", []),
    )

    # ── 4. Analyst Research Brief + Price vs DCF Fair Value Visual ──
    v_color = {"UP": UP, "DOWN": DOWN, "AMBER": NEUTRAL, "MUTED": MUTED}.get(brief["verdict_tone"], MUTED)
    mom_clr = UP if (v50_eq or 0) > 0 else DOWN if (v50_eq or 0) < 0 else TEXT
    news_c = brief["news_counts"]
    nw_clr = UP if news_c["Bullish"] > news_c["Bearish"] else DOWN if news_c["Bearish"] > news_c["Bullish"] else TEXT

    with st.container(border=True):
        panel_head(f"Analyst Research Brief · {eq_tkr} ({brief['name']})", "Summary & Valuation")
        cat_html = "".join(f"<li>{escape(c)}</li>" for c in brief["catalysts"])
        st.markdown(
            f'<div style="padding:10px 16px 12px">'
            f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
            f'{pill(brief["verdict"], v_color)}'
            f'<span style="color:{TEXT};font-size:13.5px;line-height:1.45">{escape(brief["valuation"])}</span>'
            f'</div>'
            f'<div class="qs-brief-grid">'
            f'<div class="qs-brief-cell"><span class="bk" style="color:{mom_clr}">Momentum</span>'
            f'<div class="bv">{escape(brief["momentum"])}</div></div>'
            f'<div class="qs-brief-cell"><span class="bk" style="color:{UP}">Portfolio Fit</span>'
            f'<div class="bv">{escape(brief["portfolio_fit"])}</div></div>'
            f'<div class="qs-brief-cell"><span class="bk" style="color:{DOWN}">Risk Profile</span>'
            f'<div class="bv">{escape(brief["risk_profile"])}</div></div>'
            f'<div class="qs-brief-cell"><span class="bk" style="color:{nw_clr}">News Pulse</span>'
            f'<div class="bv">{escape(brief["news_pulse"])}</div></div>'
            f'</div>'
            + (f'<div class="qs-brief-cat"><span class="ct">Top Catalysts</span><ul>{cat_html}</ul></div>' if cat_html else "")
            + '</div>',
            unsafe_allow_html=True,
        )

        if dcf_res.get("ok") and spot_price is not None:
            fv = float(dcf_res["fair_value"])
            fig_vs = go.Figure(
                go.Bar(
                    x=[spot_price, fv],
                    y=["Current Price", "DCF Fair Value"],
                    orientation="h",
                    marker=dict(color=[MUTED, UP if fv >= spot_price else DOWN], line=dict(width=0)),
                    text=[f"${spot_price:,.2f}", f"${fv:,.2f}"],
                    textposition="outside",
                    textfont=dict(family=FONT_MONO, size=12, color=TEXT),
                    hovertemplate="%{y}: $%{x:,.2f}<extra></extra>",
                )
            )
            min_x = min(0.0, spot_price, fv)
            max_x = max(0.0, spot_price, fv)
            x_pad = max((max_x - min_x) * 0.22, 10.0)
            fig_vs.update_xaxes(range=[min_x - (x_pad if min_x < 0 else 0.0), max_x + x_pad], tickprefix="$", title_text="")
            fig_vs.update_yaxes(showgrid=False, showspikes=False, tickfont=dict(family=FONT_UI, size=12, color=TEXT))
            plot(style(fig_vs, height=165, legend=False).update_layout(margin=dict(l=8, r=16, t=12, b=10), hovermode="closest"))

        st.markdown('<div style="padding:0 16px 12px">', unsafe_allow_html=True)
        dl1, dl2, _ = st.columns([1.05, 0.9, 4.05])
        dl1.download_button(
            "Export Markdown",
            data=brief_to_markdown(brief, dcf_res),
            file_name=f"{eq_tkr}_research_brief.md",
            mime="text/markdown",
            key="dl_brief_md",
            width="stretch",
        )
        dl2.download_button(
            "Export JSON",
            data=brief_to_json(brief, dcf_res),
            file_name=f"{eq_tkr}_research_brief.json",
            mime="application/json",
            key="dl_brief_json",
            width="stretch",
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # ── 5. Live-Flipping DCF Output KPIs & Red/Green Sensitivity Heatmap ──
    if not dcf_res.get("ok"):
        st.info(f"DCF unavailable for {eq_tkr}: {dcf_res.get('reason', 'missing financial data.')}")
    else:
        dcf_bull = compute_dcf(
            fcf=snap.get("fcf"), cash=snap.get("cash"), total_debt=snap.get("total_debt"),
            shares=snap.get("shares"), current_price=spot_price, growth_rate=dcf_growth,
            terminal_growth=min(0.06, dcf_tgr + 0.0025), wacc=max(0.04, dcf_wacc - 0.005),
            years=int(dcf_years), currency=snap.get("currency"), financial_currency=snap.get("financial_currency"),
        )
        dcf_bear = compute_dcf(
            fcf=snap.get("fcf"), cash=snap.get("cash"), total_debt=snap.get("total_debt"),
            shares=snap.get("shares"), current_price=spot_price, growth_rate=dcf_growth,
            terminal_growth=max(0.0, dcf_tgr - 0.0025), wacc=min(0.20, dcf_wacc + 0.005),
            years=int(dcf_years), currency=snap.get("currency"), financial_currency=snap.get("financial_currency"),
        )
        live_flip_dcf_cards(dcf_res, dcf_bull, dcf_bear, spot_price)

        with st.container(border=True):
            panel_head("DCF Sensitivity Heatmap", "WACC (rows) × Terminal Growth (cols) · green = undervalued, red = overvalued")
            sens_df = dcf_sensitivity_matrix(
                fcf=float(snap["fcf"]),
                cash=float(snap.get("cash") or 0.0),
                total_debt=float(snap.get("total_debt") or 0.0),
                shares=float(snap["shares"]),
                growth_rate=dcf_growth,
                base_wacc=dcf_wacc,
                base_tgr=dcf_tgr,
                years=int(dcf_years),
            )
            spot_ref = float(spot_price) if spot_price else float(np.nanmedian(sens_df.to_numpy()))
            fig_sens = go.Figure(
                go.Heatmap(
                    z=sens_df.to_numpy(),
                    x=list(sens_df.columns),
                    y=list(sens_df.index),
                    zmid=spot_ref,
                    xgap=2, ygap=2, showscale=False,
                    colorscale=[[0, "#7F1D1D"], [0.5, "#171717"], [1, "#14532D"]],
                    texttemplate="$%{z:,.1f}",
                    textfont=dict(family=FONT_MONO, size=11.5, color=TEXT),
                    hovertemplate="WACC %{y} · TGR %{x}<br>Fair Value $%{z:,.2f}<extra></extra>",
                )
            )
            fig_sens.update_xaxes(title_text="Terminal Growth Rate", showgrid=False, showspikes=False)
            fig_sens.update_yaxes(title_text="WACC", showgrid=False, showspikes=False)
            plot(style(fig_sens, 320, legend=False).update_layout(hovermode="closest"))
            explainer(
                "DCF estimates what a company is worth today based on all the cash it is expected to generate in the future, discounted back for time and risk. The heatmap shows how sensitive that price is to small changes in WACC and long-term growth.",
                [
                    ("Free Cash Flow (FCF)", "Cash left over after paying operating expenses and capital expenditures (equipment, servers, buildings)."),
                    ("WACC", "Weighted Average Cost of Capital — the minimum annual return investors demand for the risk."),
                    ("Terminal Value", "Estimated value of all cash flows beyond the explicit forecast period using the Gordon Growth formula."),
                ],
                [
                    ("Free Cash Flow", r"\mathrm{FCF} = \text{Operating Cash Flow} - \text{CapEx}"),
                    ("WACC via CAPM", r"\mathrm{WACC} \approx r_f + \beta \cdot \mathrm{ERP}"),
                    ("DCF & Terminal Value", r"\mathrm{EV} = \sum_{t=1}^{N} \frac{\mathrm{FCF}_t}{(1+\mathrm{WACC})^t} + \frac{\mathrm{TV}_N}{(1+\mathrm{WACC})^N}, \quad \mathrm{TV}_N = \frac{\mathrm{FCF}_N(1+g)}{\mathrm{WACC}-g}"),
                ],
            )

    # ── 6. Multiples & Comps Table ──
    with st.container(border=True):
        panel_head("Multiples & Comps", f"{eq_tkr} highlighted against watchlist peers")
        peer_list = list(dict.fromkeys([eq_tkr] + list(cols)))[:10]
        comps_snaps = [snap if t == eq_tkr else load_val_snapshot(t, include_statements=False) for t in peer_list]
        comps_df = build_comps_table(comps_snaps)
        if comps_df.empty:
            st.info("No comps data available.")
        else:
            def _fnum(v, suf="×", dec=1):
                return "—" if v is None or not np.isfinite(v) else f"{float(v):.{dec}f}{suf}"

            c_rows = ""
            for t, r in comps_df.iterrows():
                row_cls = ' class="hi-row"' if t == eq_tkr else ""
                m_dot = f'<span style="color:{UP}">▪</span> ' if t == eq_tkr else f'<span style="color:{DIM}">▪</span> '
                c_rows += (
                    f'<tr{row_cls}><td class="tk">{m_dot}{escape(t)}</td>'
                    f'<td class="txt">{escape(str(r["Sector"]))}</td>'
                    f'<td>{_fnum(r["Trailing P/E"])}</td>'
                    f'<td>{_fnum(r["Forward P/E"])}</td>'
                    f'<td>{_fnum(r["EV/EBITDA"])}</td>'
                    f'<td>{_fnum(r["P/S"])}</td>'
                    f'<td>{_fnum(r["P/B"])}</td>'
                    f'<td>{_fpct(r["Gross Margin"])}</td>'
                    f'<td>{_fpct(r["Op Margin"])}</td>'
                    f'<td>{_fpct(r["Net Margin"])}</td>'
                    f'<td>{_fpct(r["ROE"])}</td>'
                    f'<td>{_fnum(r["Debt/Equity"], "×", 2)}</td></tr>'
                )
            st.markdown(
                '<div style="overflow-x:auto"><table class="qs-tbl sm">'
                '<tr><th>Ticker</th><th style="text-align:left">Sector</th><th>P/E</th><th>Fwd P/E</th><th>EV/EBITDA</th>'
                '<th>P/S</th><th>P/B</th><th>Gross %</th><th>Op %</th><th>Net %</th><th>ROE</th><th>D/E</th></tr>'
                f'{c_rows}</table></div><div style="height:6px"></div>',
                unsafe_allow_html=True,
            )
            explainer(
                "Compares your selected stock's price tags and profitability side-by-side with peers in your watchlist.",
                [
                    ("P/E (Price / Earnings)", "How many dollars you pay for $1 of annual profit; lower can mean cheaper, or slower expected growth."),
                    ("EV/EBITDA", "Total company value (including debt) divided by core operating cash earnings — useful for comparing companies with different debt levels."),
                    ("ROE (Return on Equity)", "How efficiently management turns shareholder money into net profit."),
                    ("Debt / Equity", "Total debt divided by shareholder equity; higher means more leverage and financial risk."),
                ],
                [
                    ("Valuation Multiples", r"\mathrm{P/E} = \frac{\text{Price}}{\mathrm{EPS}}, \quad \mathrm{EV/EBITDA} = \frac{\text{MCap} + \text{Debt} - \text{Cash}}{\mathrm{EBITDA}}"),
                    ("Quality & Leverage", r"\mathrm{ROE} = \frac{\text{Net Income}}{\text{Equity}}, \quad \mathrm{D/E} = \frac{\text{Total Debt}}{\text{Equity}}"),
                ],
            )

# ───────────────────────── VIEW: MONTE CARLO ─────────────────────────
elif active_view == "Monte Carlo":
    slide_guide(
        "mc",
        "Monte Carlo Simulator — Testing Thousands of Possible Futures for Your Money",
        "Nobody knows the exact future of the stock market. Rather than giving you one fragile guess, Monte Carlo simulates 500 to 5,000 realistic market journeys—some lucky, most average, some bumpy recessions—so you can plan with open eyes.",
        [
            ("Why Simulate Thousands of Paths?", "Even if a portfolio averages +10% a year, the order of good and bad years matters. Simulating thousands of random market paths shows both the reward potential and the worst-case risks before you invest."),
            ("Reading the Fan Chart (P05 · P25–P75 · P50 · P95)", "The bright white center line (P50) is the typical outcome—half of simulated futures finish above it, half below. The brighter inner green cone (P25–P75) covers the middle 50% of normal futures, while the red P05 floor warns of a tough 1-in-20 downturn."),
            ("Bad 5% Case (VaR) & Worst 5% Avg (CVaR)", "VaR 95% shows the dollar level you beat 95% of the time. CVaR averages how low your account goes if you actually land inside the worst 5% crash scenarios."),
            ("Scenario Presets & Custom Stress Shifts", "Use the right panel to switch from Historical Baseline into Bull Market, Bear / Recession (-6% return & 1.5× volatility), or Custom sliders to see how fast the cone widens when markets get turbulent."),
            ("Monthly Deposits & Real Purchasing Power", "Add a recurring 'Monthly contribution ($)' to model paycheck investing (dollar-cost averaging). Turn on 'Inflation (%/yr)' to convert big future numbers back into today's true buying power ('real $')."),
            ("Goal Odds, Distribution & Live Yearly Milestones", "Set your 'Target goal ($)' to calculate the exact % probability of hitting it in time. The Ending Dollar Distribution shows where endings cluster, and the live Yearly Milestones table flips between median, upper/lower bands, and real simulated paths."),
        ],
    )

    _SCENARIOS = {
        "Historical Baseline": (0.0, 1.0),
        "Bull Market (+3% / 0.85× vol)": (0.03, 0.85),
        "Bear / Recession (-6% / 1.50× vol)": (-0.06, 1.50),
        "High Volatility (0% / 1.60× vol)": (0.0, 1.60),
        "Custom": None,
    }

    mc_chart_col, mc_ctrl_col = st.columns([2.15, 1.15], gap="small")
    with mc_ctrl_col:
        with st.container(border=True):
            panel_head("Simulation Controls", "all changes update the chart")
            st.markdown('<div style="padding:8px 14px 12px">', unsafe_allow_html=True)
            mc_choice = st.selectbox(
                "Portfolio mix", ["Max Sharpe", "Min Vol", "Equal weight"],
                index=["Max Sharpe", "Min Vol", "Equal weight"].index(st.session_state["ws_mc_choice"])
                if st.session_state["ws_mc_choice"] in ["Max Sharpe", "Min Vol", "Equal weight"] else 0,
                key="mc_ctrl_choice",
            )
            st.session_state["ws_mc_choice"] = mc_choice
            mc_years = st.slider("Horizon (years)", 1, 10, int(st.session_state["ws_mc_years"]), key="mc_ctrl_years")
            st.session_state["ws_mc_years"] = int(mc_years)
            mc_paths = st.select_slider(
                "Simulated paths", [500, 1000, 2500, 5000],
                value=int(st.session_state["ws_mc_paths"]),
                key="mc_ctrl_paths",
            )
            st.session_state["ws_mc_paths"] = int(mc_paths)
            mc_start = float(
                st.number_input(
                    "Starting capital ($)", 1000, 10_000_000, int(st.session_state["ws_mc_start"]), 5000,
                    key="mc_ctrl_start",
                )
            )
            st.session_state["ws_mc_start"] = int(mc_start)
            scen_name = st.selectbox("Market scenario", list(_SCENARIOS.keys()), key="mc_scenario")
            preset_vals = _SCENARIOS[scen_name]
            if preset_vals is None:
                drift_shift = st.slider("Return adjustment (%/yr)", -15.0, 15.0, 0.0, 0.5, key="mc_drift_shift") / 100.0
                vol_mult = st.slider("Bumpiness multiplier", 0.5, 2.5, 1.0, 0.05, key="mc_vol_mult")
            else:
                drift_shift, vol_mult = preset_vals
                st.caption(f"Scenario shift: **{drift_shift*100:+.1f}%/yr** · Volatility: **{vol_mult:.2f}×**")
            monthly_contrib = st.number_input("Monthly contribution ($)", 0, 100_000, 0, 250, key="mc_monthly_contrib")
            goal_val = st.number_input("Target goal ($)", 1000, 100_000_000, int(mc_start * 2), 5000, key="mc_goal_val")
            infl_rate = st.slider("Inflation (%/yr · real $)", 0.0, 8.0, 0.0, 0.25, key="mc_infl") / 100.0
            n_sample_paths = st.slider("Sample lines shown", 0, 100, 30, 5, key="mc_sample_paths")
            st.markdown('</div>', unsafe_allow_html=True)

    start_v = float(mc_start)
    w_mc = selected_portfolio_weights(prices, cols, n_port, rf, mc_choice, ef_engine, ef_shrinkage, ef_max_weight)
    with st.spinner("Running simulation"):
        mc = simulate_scenario_paths(
            prices,
            w_mc.to_numpy(),
            days=int(mc_years * 252),
            n_paths=mc_paths,
            trading_days=252,
            start_value=start_v,
            monthly_contribution=float(monthly_contrib),
            drift_shift_annual=float(drift_shift),
            vol_multiplier=float(vol_mult),
            inflation_annual=float(infl_rate),
            goal_value=float(goal_val),
            seed=42,
        )

    p05, p25, p50, p75, p95 = (np.asarray(mc[k_], float) for k_ in ("p05", "p25", "p50", "p75", "p95"))
    paths = np.asarray(mc["paths"], float)
    contributed = np.asarray(mc["contributed"], float)
    terminal_vals = paths[-1]
    principal_end = float(mc["principal_end"])
    term_median = float(mc["terminal_median"])
    var95_mc = float(mc["var95"])
    cvar95_mc = float(mc["cvar95"])
    pl = float(mc["prob_loss"]) * 100.0
    p_goal = float(mc["prob_goal"]) * 100.0 if mc["prob_goal"] is not None else 0.0
    x = np.arange(len(p50))
    basis_lbl = "real $" if infl_rate > 0 else "nominal $"

    with mc_chart_col:
        cards = [
            ("Typical Outcome", f"${term_median:,.0f}", f"{(term_median/principal_end-1)*100:+.1f}% vs invested · {basis_lbl}", tone(term_median - principal_end)),
            ("Bad 5% Case (VaR)", f"${var95_mc:,.0f}", f"{(var95_mc/principal_end-1)*100:+.1f}% downside", DOWN if var95_mc < principal_end else UP),
            ("Worst 5% Avg (CVaR)", f"${cvar95_mc:,.0f}", f"loss chance {pl:.1f}% · {mc_years}y", DOWN if cvar95_mc < principal_end else UP),
            ("Chance of Goal", f"{p_goal:.1f}%", f"target ${goal_val:,.0f}", UP if p_goal >= 60 else NEUTRAL if p_goal >= 35 else DOWN),
            ("Total Invested", f"${principal_end:,.0f}", f"+${monthly_contrib:,.0f}/mo ({basis_lbl})" if monthly_contrib > 0 else "one-time start", TEXT),
        ]
        st.markdown(
            '<div class="qs-kpis">'
            + "".join(
                f'<div class="qs-kpi"><div class="t"><span>{t}</span></div>'
                f'<div class="v" style="color:{vc}">{v}</div><div class="s"><span>{s}</span></div></div>'
                for t, v, s, vc in cards
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            panel_head(
                "Projected Portfolio Value Fan",
                f"{scen_name} · {mc_choice} · return {mc['mu_used']*100:.1f}%/yr · risk {mc['sigma_used']*100:.1f}%",
            )
            fig = go.Figure()
            for j in range(min(int(n_sample_paths), paths.shape[1])):
                fig.add_trace(
                    go.Scattergl(
                        x=x, y=paths[:, j], mode="lines",
                        line=dict(color="rgba(163,163,163,0.09)", width=1),
                        hoverinfo="skip", showlegend=False,
                    )
                )
            fig.add_trace(
                go.Scatter(x=x, y=p05, mode="lines", name="P05 (Bad case)", line=dict(color=rgba(DOWN, 0.85), width=1.4),
                           hovertemplate="P05  $%{y:,.0f}<extra></extra>")
            )
            fig.add_trace(
                go.Scatter(x=x, y=p95, mode="lines", name="P95 (Best case)", line=dict(color=rgba(UP, 0.85), width=1.4),
                           fill="tonexty", fillcolor=rgba(UP, 0.06),
                           hovertemplate="P95  $%{y:,.0f}<extra></extra>")
            )
            fig.add_trace(
                go.Scatter(x=x, y=p25, mode="lines", name="P25", line=dict(color=rgba(MUTED, 0.45), width=1.0),
                           hovertemplate="P25  $%{y:,.0f}<extra></extra>")
            )
            fig.add_trace(
                go.Scatter(x=x, y=p75, mode="lines", name="P75", line=dict(color=rgba(UP, 0.55), width=1.0),
                           fill="tonexty", fillcolor=rgba(UP, 0.11),
                           hovertemplate="P75  $%{y:,.0f}<extra></extra>")
            )
            glow_line(fig, x, p50, TEXT, "P50 (Typical)", "P50  $%{y:,.0f}<extra></extra>", width=2.2)
            if monthly_contrib > 0 or infl_rate > 0:
                fig.add_trace(
                    go.Scatter(x=x, y=contributed, mode="lines", name="Invested",
                               line=dict(color=MUTED, width=1.4, dash="dash"),
                               hovertemplate="Invested  $%{y:,.0f}<extra></extra>")
                )
            fig.add_hline(y=float(goal_val), line=dict(color=UP, width=1.2, dash="dot"),
                          annotation_text=f"Goal ${goal_val:,.0f}",
                          annotation_font=dict(family=FONT_MONO, color=UP, size=10.5),
                          annotation_position="top left")
            plot(style(fig, 470, yfmt=",.0f").update_xaxes(title_text="Trading days ahead").update_yaxes(tickprefix="$"))
            st.markdown(
                f'<div class="qs-exp-sec" style="padding:2px 16px 10px">'
                f'<b>In plain English:</b> Under <b>{escape(scen_name)}</b> ({basis_lbl}), half of all simulated outcomes finish above '
                f'<b>${term_median:,.0f}</b> on <b>${principal_end:,.0f}</b> put in. There is a <b>{pl:.1f}%</b> chance of ending below '
                f'total deposits and a <b>{p_goal:.1f}%</b> chance of hitting <b>${goal_val:,.0f}</b> within {mc_years} year(s).'
                f'</div>',
                unsafe_allow_html=True,
            )
            explainer(
                "Simulates thousands of possible future paths using Geometric Brownian Motion (GBM) with your chosen scenario, monthly deposits, and inflation.",
                [
                    ("P25–P75 Inner Band", "The middle 50% of outcomes — your most typical range of results."),
                    ("VaR 95% / CVaR 95%", "P05 is your 1-in-20 bad case; CVaR averages how bad losses get in that worst 5%."),
                ],
                [
                    ("Geometric Brownian Motion (GBM)", r"S_{t+\Delta t} = S_t \exp\!\left[\left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma \sqrt{\Delta t}\, Z\right]"),
                    ("Inflation Adjustment", r"V_{\text{real}}(t) = \frac{V_{\text{nom}}(t)}{(1 + i)^t}"),
                ],
            )

    # ── Terminal Distribution Histogram & Live-Flipping Yearly Milestones ──
    mc_left, mc_right = st.columns([1.1, 1.05], gap="small")
    with mc_left, st.container(border=True):
        panel_head("Ending Dollar Distribution", f"{mc_paths:,} simulated outcomes ({basis_lbl})")
        fig_h = go.Figure(
            go.Histogram(
                x=terminal_vals, nbinsx=60,
                marker=dict(color=rgba(UP, 0.58), line=dict(color=rgba(UP, 0.8), width=0.5)),
                hovertemplate="$%{x:,.0f}  n=%{y}<extra></extra>",
            )
        )
        for xv, lbl, col in (
            (var95_mc, "P05", DOWN),
            (principal_end, "Invested", MUTED),
            (term_median, "Typical", TEXT),
            (float(goal_val), "Goal", UP_HI),
        ):
            fig_h.add_vline(
                x=xv, line=dict(color=col, width=1.2, dash="dash"),
                annotation_text=lbl, annotation_font=dict(family=FONT_MONO, color=col, size=10),
                annotation_position="top",
            )
        plot(style(fig_h, 310, legend=False).update_layout(hovermode="closest", bargap=0.04).update_xaxes(tickprefix="$"))

    with mc_right, st.container(border=True):
        panel_head("Yearly Milestones", "live ticker cycling percentiles & simulated paths")
        live_flip_milestones(paths, contributed, p05, p25, p50, p75, p95, float(goal_val), mc_years, basis_lbl)

    with st.expander("Portfolio weights used"):
        st.json(w_mc.round(4).to_dict())

# ───────────────────────── VIEW: RISK ─────────────────────────
elif active_view == "Risk":
    slide_guide(
        "risk",
        "Risk Dashboard — Understanding Downside Protection in Plain Dollars",
        "Good investing isn't just chasing high returns—it's surviving the bad weeks without panicking and selling at the bottom. This page translates advanced Wall Street risk numbers into plain English and actual dollar amounts on your portfolio.",
        [
            ("Bad Day Cutoff (VaR) & Worst Days Avg (CVaR)", "At 95% confidence, VaR tells you the biggest 1-day drop you'll normally stay above 19 out of 20 trading days. CVaR answers the tougher follow-up: 'When that rare 1-in-20 awful day hits, how much do I lose on average?'—shown in both % and $."),
            ("Market Swing (Beta) & Crash Stress Test", "Beta compares your portfolio's speed to a benchmark like SPY (S&P 500). Beta = 1.0 moves in lockstep; 1.3 swings ~30% harder; 0.7 is calmer. Drag the 'Market crash stress test' slider on the right to estimate what a sudden -10% to -40% market drop could cost you."),
            ("Who Drives Your Risk? (Money Share vs Risk Share)", "Putting 20% of your money into a hyper-volatile stock can create 45%+ of your portfolio's daily stress. This chart exposes hidden risk hogs where risk % (green) far exceeds money % (gray)."),
            ("Diversification Check (Correlation Grid)", "Measures from -1.0 to +1.0 how tightly pairs of stocks move together each day. If every box is bright green (+0.85), your portfolio lacks true variety; lower or negative numbers act like shock absorbers."),
            ("Monthly Scorecard Calendar", "Color-codes every month green (gain) or red (loss) over your date range so you can spot rough seasonal stretches and remember how losses compound (a -50% drop takes a +100% gain to recover)."),
            ("Bumpiness & Market Sensitivity Over Time", "Risk isn't static—markets shift from calm stretches to stormy spikes. The bottom charts track how your portfolio's annualized volatility and Beta have risen or cooled over your chosen rolling window."),
        ],
    )

    r_left, r_right = st.columns([2.15, 1.15], gap="small")
    with r_right:
        with st.container(border=True):
            panel_head("Risk Controls", "adjust to update all metrics")
            st.markdown('<div style="padding:8px 14px 12px">', unsafe_allow_html=True)
            r_choice = st.selectbox(
                "Portfolio mix", ["Max Sharpe", "Min Vol", "Equal weight"],
                index=["Max Sharpe", "Min Vol", "Equal weight"].index(st.session_state["ws_mc_choice"])
                if st.session_state["ws_mc_choice"] in ["Max Sharpe", "Min Vol", "Equal weight"] else 0,
                key="risk_ctrl_choice",
            )
            st.session_state["ws_mc_choice"] = r_choice
            r_capital = float(
                st.number_input("Portfolio amount ($)", 1000, 50_000_000, int(st.session_state["ws_mc_start"]), 5000, key="risk_ctrl_cap")
            )
            st.session_state["ws_mc_start"] = int(r_capital)
            r_conf_lbl = st.radio("Bad-day confidence", ["95% (1 in 20 days)", "99% (1 in 100 days)", "90% (1 in 10 days)"], horizontal=False, key="risk_ctrl_conf")
            conf_lvl = 0.99 if "99%" in r_conf_lbl else 0.90 if "90%" in r_conf_lbl else 0.95
            bm_opts = (["SPY"] if "SPY" in cols else []) + ["Equal-wt basket"] + [c for c in cols if c != "SPY"]
            bm_pick = st.selectbox("Compare against benchmark", bm_opts, key="risk_ctrl_bm")
            roll_r = st.select_slider("Rolling chart window (days)", [21, 42, 63, 126, 252], value=int(st.session_state["ws_roll"]), key="risk_ctrl_roll")
            st.session_state["ws_roll"] = int(roll_r)
            crash_shock = st.slider("Market crash stress test (%)", -40, 0, -20, 2, key="risk_ctrl_shock") / 100.0
            st.markdown('</div>', unsafe_allow_html=True)

    w_mc = selected_portfolio_weights(prices, cols, n_port, rf, r_choice, ef_engine, ef_shrinkage, ef_max_weight)
    r0 = rets.dropna(how="any")
    if r0.empty:
        st.info("Insufficient overlapping return history for portfolio risk metrics.")
        st.stop()
    pr = r0[cols] @ w_mc
    bm, bm_name = (r0.mean(axis=1), "Equal-wt basket") if bm_pick == "Equal-wt basket" else (r0[bm_pick], bm_pick)

    var_sel, cvar_sel = var_cvar(pr, conf_lvl)
    bm_var = float(bm.var())
    beta = float(pr.cov(bm) / bm_var) if (np.isfinite(bm_var) and bm_var > 0) else np.nan
    rf_daily = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    alpha = float(((pr - rf_daily).mean() - beta * (bm - rf_daily).mean()) * 252.0) if np.isfinite(beta) else np.nan
    rho_bm = float(pr.corr(bm)) if len(pr) > 2 else np.nan
    ann_vol_p = float(pr.std() * np.sqrt(252))
    eq_curve = (1.0 + pr).cumprod()
    mdd_p = float((eq_curve / eq_curve.cummax() - 1.0).min())
    stress_pct = (beta * crash_shock) if np.isfinite(beta) else crash_shock
    stress_dlr = r_capital * stress_pct
    var_dlr = r_capital * var_sel
    cvar_dlr = r_capital * cvar_sel
    beta_tag = "Calm" if (np.isfinite(beta) and beta < 0.85) else "Jumpy" if (np.isfinite(beta) and beta > 1.2) else "Market-like"
    vol_regime = "Low" if ann_vol_p < 0.14 else "High" if ann_vol_p > 0.25 else "Moderate"

    with r_left:
        risk_cards = [
            (f"Bad Day Cutoff ({int(conf_lvl*100)}%)", f"-${var_dlr:,.0f}", f"{pct(var_sel, 2)} in 1 day", DOWN),
            ("Worst Days Avg (CVaR)", f"-${cvar_dlr:,.0f}", f"{pct(cvar_sel, 2)} tail avg", DOWN),
            (f"Market Swing (Beta)", f"{beta:.2f}" if np.isfinite(beta) else "—", f"{beta_tag} vs {bm_name}", TEXT),
            ("Annual Bumpiness", pct(ann_vol_p, 1), f"{vol_regime} volatility · Max DD {pct(mdd_p, 1)}", DOWN if ann_vol_p > 0.25 else UP),
            ("Winning Days", pct((pr > 0).mean(), 1), f"Best {pct(pr.max(),1,True)} · Worst {pct(pr.min(),1,True)}", UP),
            (f"If {bm_name} Drops {abs(crash_shock)*100:.0f}%", f"${stress_dlr:,.0f}", f"est. {stress_pct*100:+.1f}% shock", DOWN),
        ]
        st.markdown(
            '<div class="qs-kpis">'
            + "".join(
                f'<div class="qs-kpi"><div class="t"><span>{t}</span></div>'
                f'<div class="v" style="color:{vc}">{v}</div><div class="s"><span>{s}</span></div></div>'
                for t, v, s, vc in risk_cards
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            panel_head("How Often Do Big Drops Happen?", f"{int(conf_lvl*100)}% VaR & worst-day average marked in %")
            fig = go.Figure(
                go.Histogram(
                    x=pr * 100, nbinsx=65, marker=dict(color=rgba(UP, 0.65), line=dict(width=0)),
                    hovertemplate="Daily move %{x:+.2f}%  (%{y} days)<extra></extra>",
                )
            )
            for v, nm, col in ((var_sel, f"VaR {int(conf_lvl*100)}%", NEUTRAL), (cvar_sel, "Tail Avg (CVaR)", DOWN)):
                fig.add_vline(
                    x=-v * 100, line=dict(color=col, width=1.4, dash="dash"), annotation_text=nm,
                    annotation_font=dict(family=FONT_MONO, color=col, size=10.5), annotation_position="top",
                )
            plot(style(fig, 345, xsuffix="%", legend=False).update_layout(hovermode="closest", bargap=0.04).update_xaxes(title_text="Daily return (%)"))
            st.markdown(
                f'<div class="qs-exp-sec" style="padding:2px 16px 10px">'
                f'<b>Risk Health Check:</b> On <b>${r_capital:,.0f}</b> in <b>{escape(r_choice)}</b>, a bad 1-in-{round(1/(1-conf_lvl))} day drops at least '
                f'<b style="color:{DOWN}">-${var_dlr:,.0f}</b> ({pct(var_sel,2)}). Volatility is <b>{vol_regime.lower()}</b> ({pct(ann_vol_p,1)}/yr), '
                f'with extra annual skill (alpha) of <b>{pct(alpha,1,True)}</b> vs {escape(bm_name)}.'
                f'</div>',
                unsafe_allow_html=True,
            )

    with r_right:
        with st.container(border=True):
            panel_head("Who Drives Your Risk?", "money share vs risk caused")
            cov = (rets.cov() * 252).to_numpy()
            wv = w_mc.to_numpy(float)
            pv = float(wv @ cov @ wv)
            rc = wv * (cov @ wv) / pv if (np.isfinite(pv) and pv > 0) else np.zeros_like(wv)
            fig_rc = go.Figure()
            fig_rc.add_trace(
                go.Bar(x=cols, y=wv * 100, name="Money %", marker=dict(color=rgba(MUTED, 0.45)),
                       hovertemplate="%{x}<br>Money %{y:.1f}%<extra></extra>")
            )
            fig_rc.add_trace(
                go.Bar(x=cols, y=rc * 100, name="Risk %", marker=dict(color=UP),
                       hovertemplate="%{x}<br>Risk %{y:.1f}%<extra></extra>")
            )
            fig_rc.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
            plot(style(fig_rc, 280, ysuffix="%"))

    a, b = st.columns(2, gap="small")
    with a, st.container(border=True):
        panel_head("Diversification Check (Correlation)", "green = move together · dark/red = independent")
        cm = rets.corr()
        fig = go.Figure(
            go.Heatmap(
                z=cm.to_numpy(), x=cols, y=cols, zmin=-1, zmax=1, xgap=2, ygap=2, showscale=False,
                colorscale=[[0, "#7F1D1D"], [0.5, "#1A1A1A"], [1, "#14532D"]],
                texttemplate="%{z:.2f}", textfont=dict(family=FONT_MONO, size=11, color=TEXT),
                hovertemplate="%{y} / %{x}<br>Similarity %{z:.2f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", showgrid=False, showspikes=False)
        fig.update_xaxes(showgrid=False, showspikes=False)
        plot(style(fig, 345, legend=False).update_layout(hovermode="closest"))
        explainer(
            "Shows how similarly pairs of stocks move day-to-day. Lower numbers mean better protection when one sector drops.",
            [("Correlation (ρ)", "+1.0 moves identically, 0.0 moves independently, -1.0 moves opposite.")],
            [("Sample Correlation", r"\rho_{i,j} = \frac{\mathrm{Cov}(r_i, r_j)}{\sigma_i \sigma_j}")],
        )
    with b, st.container(border=True):
        panel_head("Monthly Scorecard Calendar", "green months won · red months lost")
        try:
            mret = (1 + pr).resample("ME").prod() - 1
        except ValueError:
            mret = (1 + pr).resample("M").prod() - 1
        mdf = pd.DataFrame({"y": mret.index.year, "m": mret.index.month, "v": mret.to_numpy() * 100})
        piv = mdf.pivot(index="y", columns="m", values="v").reindex(columns=range(1, 13))
        if piv.empty or not np.isfinite(piv.to_numpy()).any():
            st.info("Insufficient history for monthly return heatmap.")
        else:
            lim = max(float(np.nanmax(np.abs(piv.to_numpy()))), 1.0)
            fig = go.Figure(
                go.Heatmap(
                    z=piv.to_numpy(),
                    x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                    y=[str(i) for i in piv.index], zmin=-lim, zmax=lim, zmid=0, xgap=2, ygap=2,
                    showscale=False, hoverongaps=False,
                    colorscale=[[0, "#7F1D1D"], [0.5, "#171717"], [1, "#14532D"]],
                    texttemplate="%{z:.1f}", textfont=dict(family=FONT_MONO, size=10.5, color=TEXT),
                    hovertemplate="%{y} %{x}<br>%{z:+.2f}%<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", type="category", showgrid=False, showspikes=False)
            fig.update_xaxes(showgrid=False, showspikes=False)
            plot(style(fig, 345, legend=False).update_layout(hovermode="closest"))
        explainer(
            "A simple profit-and-loss calendar showing which months ended green vs. red.",
            [("Recovery Rule", "Remember: a 50% drop requires a +100% gain just to get back to even.")],
            [("Recovery Gain Needed", r"G_{\text{recover}} = \frac{1}{1 - DD} - 1")],
        )

    a, b = st.columns(2, gap="small")
    with a, st.container(border=True):
        panel_head("Bumpiness Over Time (Volatility)", "21-day annualized swing")
        fig = go.Figure()
        glow_line(fig, pr.index, pr.rolling(21).std() * np.sqrt(252) * 100, UP, "Portfolio", "Portfolio  %{y:.1f}%<extra></extra>")
        glow_line(fig, bm.index, bm.rolling(21).std() * np.sqrt(252) * 100, MUTED, bm_name, f"{bm_name}  %{{y:.1f}}%<extra></extra>")
        plot(style(fig, 295, ysuffix="%"))
    with b, st.container(border=True):
        panel_head("Market Sensitivity Over Time (Beta)", f"{roll_r}-day vs {bm_name}")
        fig = go.Figure()
        rb = pr.rolling(roll_r).cov(bm) / bm.rolling(roll_r).var()
        glow_line(fig, rb.index, rb, DOWN, "Beta", "Beta  %{y:.2f}<extra></extra>")
        fig.add_hline(y=1, line=dict(color=DIM, width=1, dash="dot"))
        plot(style(fig, 295, yfmt=".2f", legend=False))

# ───────────────────────── VIEW: STOCKS & COMMODITIES (NO SIDEBAR) ─────────────────────────
elif active_view == "Stocks & Commodities":
    slide_guide(
        "sc",
        "Stocks & Commodities Desk — Price Action, Technical Signals & Live Headlines",
        "Explore 55+ individual stocks/ETFs or switch to Gold and Crude Oil futures in one unified workspace. Pick any asset at the top to see its candlestick chart, momentum gauges, today's trading stats, and live real-time headlines side-by-side.",
        [
            ("Reading Candlesticks & Volume Bars", "Each candle represents one trading day: green means the stock closed higher than it opened that morning; red means it closed lower. Thin wicks mark the day's high/low extremes, and tall volume bars at the bottom show strong buyer/seller conviction."),
            ("Moving Averages (SMA 20 / 50 / 200) & Bollinger Bands", "SMA lines smooth daily noise into clear trend lines (20-day = short-term, 50-day = medium, 200-day = long-term trend). Dotted Bollinger Bands hug typical price swings—narrow bands signal quiet calm right before a big breakout."),
            ("RSI (14-Day) & MACD Momentum Gauges", "RSI scores recent buying vs. selling speed from 0 to 100: above 70 often warns a rally is stretched ('Overbought'), while below 30 flags heavy selling ('Oversold'). MACD tracks fast vs. slow trend shifts—green crossing above red signals rising momentum."),
            ("Live Asset News Dashboard (Right Column)", "Automatically pulls live headlines for whichever stock or commodity you're viewing from Yahoo Finance and Google News RSS (plus optional Finnhub API if configured), tagging each headline Bullish, Neutral, or Bearish so you see why the stock is moving today."),
            ("Today's Trading Stats & 52-Week Position", "The top 52-Week Range bar shows where today's price sits between its 1-year low and high, while the right-hand card summarizes today's Open, High/Low, Volume, Earnings date, and Ex-Dividend date."),
            ("Commodities Mode (Gold, Oil, Spreads & Projections)", "Switch 'Asset class' to Commodities to inspect Gold Futures (GC=F/GLD) and WTI/Brent Crude (CL=F/BZ=F/USO)—including their correlation against your stock watchlist, the Brent–WTI spread, Gold/Oil ratio, and a forward forecast cone."),
        ],
    )

    sc_top1, sc_top2, sc_top3, sc_t1, sc_t2, sc_t3, sc_t4 = st.columns(
        [1.25, 1.55, 1.0, 0.75, 0.75, 0.8, 1.0], vertical_alignment="bottom"
    )
    asset_mode = sc_top1.radio("Asset class", ["Stocks", "Commodities"], horizontal=True, key="sc_asset_mode")

    if asset_mode == "Stocks":
        stock_universe = list(dict.fromkeys(list(cols) + all_preset_tickers()))
        pick_sym = sc_top2.selectbox(f"Stock / ETF ({len(stock_universe)})", stock_universe, key="explorer_ticker")
        custom_sym = sc_top3.text_input("Custom ticker", "", placeholder="e.g. PLTR", key="explorer_custom").strip().upper()
        sel_tkr = custom_sym if custom_sym else pick_sym
        proj_h = 90
    else:
        comm_keys = list(ALL_COMMODITY_TICKERS.keys())
        sel_tkr = sc_top2.selectbox(
            "Commodity",
            comm_keys,
            format_func=lambda s: f"{s} · {ALL_COMMODITY_TICKERS[s]}",
            key="comm_selected",
        )
        proj_h = sc_top3.select_slider("Forecast days", [30, 90, 180, 365], 90, key="comm_horizon")

    show_sma20 = sc_t1.checkbox("SMA 20", value=True, key="ex_sma20")
    show_sma50 = sc_t2.checkbox("SMA 50", value=True, key="ex_sma50")
    show_sma200 = sc_t3.checkbox("SMA 200", value=False, key="ex_sma200")
    show_bb = sc_t4.checkbox("Bollinger", value=True, key="ex_bb")

    fh_key = _get_finnhub_key()
    comm_ohlcv = {}
    if asset_mode == "Commodities":
        with st.spinner("Loading Gold & Oil market data + live news"):
            comm_ohlcv = load_commodities(start, end)
            ohlcv = comm_ohlcv.get(sel_tkr, pd.DataFrame())
            if ohlcv is None or ohlcv.empty:
                ohlcv = load_ohlcv(sel_tkr, start, end)
            info = load_fundamentals(sel_tkr)
            live_wire = load_ticker_live_news(sel_tkr, ALL_COMMODITY_TICKERS.get(sel_tkr, ""), fh_key)
    else:
        with st.spinner(f"Loading {sel_tkr} chart, today's stats & live news"):
            ohlcv = load_ohlcv(sel_tkr, start, end)
            info = load_fundamentals(sel_tkr)
            live_wire = load_ticker_live_news(sel_tkr, info.get("name") or "", fh_key)

    if ohlcv is None or ohlcv.empty:
        st.warning(f"OHLCV data unavailable for {sel_tkr}. Check connectivity or ticker symbol.")
        ind_df = pd.DataFrame()
    else:
        ind_df = add_indicators(ohlcv)

    last_close = info.get("current_price")
    if last_close is None and not ind_df.empty:
        last_close = float(ind_df["Close"].iloc[-1])
    day_chg_sc = np.nan
    day_open = day_high = day_low = day_vol = None
    if not ind_df.empty:
        last_row = ind_df.iloc[-1]
        day_open = float(last_row["Open"]) if pd.notna(last_row.get("Open")) else None
        day_high = float(last_row["High"]) if pd.notna(last_row.get("High")) else None
        day_low = float(last_row["Low"]) if pd.notna(last_row.get("Low")) else None
        day_vol = float(last_row["Volume"]) if pd.notna(last_row.get("Volume")) else None
        if len(ind_df) >= 2:
            prev_c = float(ind_df["Close"].iloc[-2])
            if prev_c > 0:
                day_chg_sc = float(ind_df["Close"].iloc[-1]) / prev_c - 1.0

    w52_lo, w52_hi = info.get("week52_low"), info.get("week52_high")
    if (w52_lo is None or w52_hi is None) and not ind_df.empty:
        tail252 = ind_df["Close"].tail(252)
        w52_lo = w52_lo if w52_lo is not None else float(tail252.min())
        w52_hi = w52_hi if w52_hi is not None else float(tail252.max())

    def _pe_sc(v):
        return f"{v:.1f}×" if v is not None and np.isfinite(v) else "—"

    div_y = info.get("dividend_yield")
    div_str = f"{div_y * 100:.2f}%" if div_y is not None and np.isfinite(div_y) else "—"
    sec_str = info.get("sector") or ("Commodities" if asset_mode == "Commodities" else "—")
    ind_str = info.get("industry") or ALL_COMMODITY_TICKERS.get(sel_tkr) or info.get("quote_type") or "—"
    vol30 = float(ind_df["Close"].pct_change().tail(30).std() * np.sqrt(252)) if len(ind_df) >= 10 else np.nan

    if w52_lo is not None and w52_hi is not None and w52_hi > w52_lo and last_close is not None:
        pos_pct = max(0.0, min(100.0, (last_close - w52_lo) / (w52_hi - w52_lo) * 100.0))
        range_html = (
            f'<div class="qs-range">'
            f'<div class="track"><div class="fill" style="width:{pos_pct:.1f}%"></div>'
            f'<div class="dot" style="left:{pos_pct:.1f}%"></div></div>'
            f'<div class="lbls"><span>${w52_lo:,.2f}</span><span>${w52_hi:,.2f}</span></div></div>'
        )
        range_val = f"${last_close:,.2f}"
    else:
        range_html = '<div class="s"><span>range unavailable</span></div>'
        range_val = "—"

    if asset_mode == "Stocks":
        f_cards = (
            f'<div class="qs-kpi"><div class="t"><span>Price Today</span><span class="sym">{escape(sel_tkr)}</span></div>'
            f'<div class="v">{f"${last_close:,.2f}" if last_close is not None else "—"}</div>'
            f'<div class="s"><span style="color:{tone(day_chg_sc)}">{pct(day_chg_sc, 2, True)} 1D</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>Market Cap</span></div>'
            f'<div class="v">{fmt_mcap(info.get("market_cap"))}</div><div class="s"><span>{escape(str(info.get("name") or sel_tkr))}</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>Trailing P/E</span></div>'
            f'<div class="v">{_pe_sc(info.get("trailing_pe"))}</div><div class="s"><span>Fwd P/E <b style="color:{TEXT}">{_pe_sc(info.get("forward_pe"))}</b></span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>Dividend / Sector</span></div>'
            f'<div class="v text-val">{escape(str(sec_str))}</div><div class="s"><span>Yield <b>{div_str}</b> · {escape(str(ind_str)[:22])}</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>52W Range</span><span class="sym">{escape(sel_tkr)}</span></div>'
            f'<div class="v" style="font-size:19px">{range_val}</div>{range_html}</div>'
        )
    else:
        f_cards = (
            f'<div class="qs-kpi"><div class="t"><span>Spot / Futures</span><span class="sym">{escape(sel_tkr)}</span></div>'
            f'<div class="v">{f"${last_close:,.2f}" if last_close is not None else "—"}</div>'
            f'<div class="s"><span style="color:{tone(day_chg_sc)}">{pct(day_chg_sc, 2, True)} 1D</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>Instrument</span></div>'
            f'<div class="v text-val">{escape(ALL_COMMODITY_TICKERS.get(sel_tkr, sel_tkr))}</div><div class="s"><span>Gold &amp; Crude Desk</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>30D Volatility</span></div>'
            f'<div class="v">{pct(vol30, 1)}</div><div class="s"><span>annualized price swing</span></div></div>'
            f'<div class="qs-kpi"><div class="t"><span>52W Range</span><span class="sym">{escape(sel_tkr)}</span></div>'
            f'<div class="v" style="font-size:19px">{range_val}</div>{range_html}</div>'
        )
    st.markdown(f'<div class="qs-kpis">{f_cards}</div>', unsafe_allow_html=True)

    # ── Main Split: Chart Left · Live Stock/Commodity News + Today's Desk Right ──
    main_col, news_col = st.columns([1.85, 1.05], gap="small")

    with main_col:
        if not ind_df.empty:
            with st.container(border=True):
                panel_head(f"{sel_tkr} · Candlestick & Volume", f"{ind_df.index[0]:%Y-%m-%d} → {ind_df.index[-1]:%Y-%m-%d}")
                fig_c = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
                )
                fig_c.add_trace(
                    go.Candlestick(
                        x=ind_df.index,
                        open=ind_df["Open"], high=ind_df["High"], low=ind_df["Low"], close=ind_df["Close"],
                        name=sel_tkr,
                        increasing=dict(line=dict(color=UP, width=1), fillcolor=rgba(UP, 0.8)),
                        decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=rgba(DOWN, 0.8)),
                    ),
                    row=1, col=1,
                )
                if show_bb and "BB_UPPER" in ind_df.columns and ind_df["BB_UPPER"].notna().any():
                    fig_c.add_trace(
                        go.Scatter(
                            x=ind_df.index, y=ind_df["BB_UPPER"], mode="lines", name="BB Upper",
                            line=dict(color=rgba(MUTED, 0.55), width=1, dash="dot"),
                            hovertemplate="BB+  %{y:,.2f}<extra></extra>",
                        ),
                        row=1, col=1,
                    )
                    fig_c.add_trace(
                        go.Scatter(
                            x=ind_df.index, y=ind_df["BB_LOWER"], mode="lines", name="BB Lower",
                            line=dict(color=rgba(MUTED, 0.55), width=1, dash="dot"),
                            fill="tonexty", fillcolor=rgba(MUTED, 0.06),
                            hovertemplate="BB-  %{y:,.2f}<extra></extra>",
                        ),
                        row=1, col=1,
                    )
                for flag, col_nm, clr, lbl in (
                    (show_sma20, "SMA20", TEXT, "SMA 20"),
                    (show_sma50, "SMA50", UP, "SMA 50"),
                    (show_sma200, "SMA200", DOWN, "SMA 200"),
                ):
                    if flag and col_nm in ind_df.columns and ind_df[col_nm].notna().any():
                        fig_c.add_trace(
                            go.Scatter(
                                x=ind_df.index, y=ind_df[col_nm], mode="lines", name=lbl,
                                line=dict(color=clr, width=1.6),
                                hovertemplate=f"{lbl}  %{{y:,.2f}}<extra></extra>",
                            ),
                            row=1, col=1,
                        )
                vol_colors = [
                    UP if (pd.notna(c) and pd.notna(o) and c >= o) else DOWN if (pd.notna(c) and pd.notna(o)) else MUTED
                    for c, o in zip(ind_df["Close"], ind_df["Open"])
                ]
                fig_c.add_trace(
                    go.Bar(
                        x=ind_df.index, y=ind_df["Volume"], name="Volume",
                        marker=dict(color=[rgba(c, 0.5) for c in vol_colors], line=dict(width=0)),
                        showlegend=False, hovertemplate="Vol  %{y:,.0f}<extra></extra>",
                    ),
                    row=2, col=1,
                )
                axis_cfg = dict(
                    gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=LINE, ticks="outside",
                    tickcolor=LINE, ticklen=3, tickfont=dict(family=FONT_MONO, size=11, color=DIM),
                    showspikes=True, spikecolor=rgba(UP, 0.5), spikethickness=1, spikedash="dot", spikemode="across",
                )
                fig_c.update_layout(
                    height=470, margin=dict(l=8, r=12, t=34, b=8), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_UI, color=MUTED, size=12),
                    hovermode="x unified", xaxis_rangeslider_visible=False,
                    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)", font=dict(family=FONT_UI, size=11.5, color=MUTED)),
                    hoverlabel=dict(bgcolor=PANEL, bordercolor=rgba(UP, 0.45), font=dict(family=FONT_MONO, size=11.5, color=TEXT)),
                )
                fig_c.update_xaxes(**axis_cfg)
                fig_c.update_yaxes(**axis_cfg)
                fig_c.update_yaxes(tickprefix="$", row=1, col=1)
                fig_c.update_yaxes(title_text="Vol", row=2, col=1)
                plot(fig_c)

            m1, m2 = st.columns(2, gap="small")
            with m1, st.container(border=True):
                last_rsi = ind_df["RSI14"].dropna()
                rsi_note = f"latest {last_rsi.iloc[-1]:.1f}" if not last_rsi.empty else "insufficient data"
                panel_head("RSI · 14-day", rsi_note)
                fig_rsi = go.Figure()
                fig_rsi.add_hrect(y0=70, y1=100, fillcolor=rgba(DOWN, 0.06), line_width=0)
                fig_rsi.add_hrect(y0=0, y1=30, fillcolor=rgba(UP, 0.06), line_width=0)
                fig_rsi.add_hline(y=70, line=dict(color=rgba(DOWN, 0.65), width=1, dash="dash"))
                fig_rsi.add_hline(y=30, line=dict(color=rgba(UP, 0.65), width=1, dash="dash"))
                glow_line(fig_rsi, ind_df.index, ind_df["RSI14"], TEXT, "RSI 14", "RSI  %{y:.1f}<extra></extra>")
                fig_rsi.update_yaxes(range=[0, 100])
                plot(style(fig_rsi, 250, legend=False))
            with m2, st.container(border=True):
                panel_head("MACD · 12 / 26 / 9", "momentum crossover")
                fig_m = go.Figure()
                hist = ind_df["MACD_HIST"].fillna(0.0)
                fig_m.add_trace(
                    go.Bar(
                        x=ind_df.index, y=hist, name="Histogram",
                        marker=dict(color=[rgba(UP if v >= 0 else DOWN, 0.55) for v in hist], line=dict(width=0)),
                        hovertemplate="Hist  %{y:+.3f}<extra></extra>",
                    )
                )
                glow_line(fig_m, ind_df.index, ind_df["MACD"], UP, "MACD", "MACD  %{y:+.3f}<extra></extra>")
                fig_m.add_trace(
                    go.Scatter(
                        x=ind_df.index, y=ind_df["MACD_SIGNAL"], mode="lines", name="Signal",
                        line=dict(color=DOWN, width=1.4),
                        hovertemplate="Signal  %{y:+.3f}<extra></extra>",
                    )
                )
                fig_m.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
                plot(style(fig_m, 250))

    with news_col:
        items_live = live_wire.get("items", [])
        srcs = live_wire.get("sources_used", [])
        src_note = ", ".join(srcs) if srcs else "live feed offline"
        with st.container(border=True):
            panel_head(f"Live News · {sel_tkr}", f"{len(items_live)} headlines · {src_note}")
            cnts = live_wire.get("counts", {"Bullish": 0, "Neutral": 0, "Bearish": 0})
            st.markdown(
                f'<div style="padding:6px 14px 4px;display:flex;gap:8px;flex-wrap:wrap">'
                f'{pill(f"Bullish {cnts.get("Bullish", 0)}", UP)}'
                f'{pill(f"Neutral {cnts.get("Neutral", 0)}", MUTED)}'
                f'{pill(f"Bearish {cnts.get("Bearish", 0)}", DOWN)}'
                f'</div>',
                unsafe_allow_html=True,
            )
            if not items_live:
                st.markdown(
                    f'<div class="qs-news-item"><span class="qs-news-meta">No live headlines returned for {escape(sel_tkr)} (check internet connection or click Refresh).</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                rows_html = ""
                for it in items_live[:10]:
                    src_n = escape(it.get("source", ""))
                    s_lbl = it.get("sentiment", "Neutral")
                    s_col = UP if s_lbl == "Bullish" else DOWN if s_lbl == "Bearish" else MUTED
                    pub_s = escape(it.get("published", ""))
                    t_html = fmt_href(it.get("link"), it["title"])
                    rows_html += (
                        f'<div class="qs-news-item">'
                        f'<div class="qs-news-body">{t_html}'
                        f'<div class="qs-news-badges">{pill(s_lbl, s_col)} <span style="font-size:11.5px;color:{DIM}">{src_n}{(" · " + pub_s) if pub_s else ""}</span></div>'
                        f'</div></div>'
                    )
                st.markdown(f'<div class="qs-news" style="max-height:460px;overflow-y:auto">{rows_html}</div>', unsafe_allow_html=True)

        with st.container(border=True):
            panel_head("Today's Details & Dates", sel_tkr)
            earn = info.get("earnings_date") or "—"
            exd = info.get("ex_dividend_date") or "—"
            rng_today = f"${day_low:,.2f} – ${day_high:,.2f}" if (day_low is not None and day_high is not None) else "—"
            open_str = f"${day_open:,.2f}" if day_open is not None else "—"
            vol_str = f"{day_vol:,.0f}" if (day_vol is not None and day_vol > 0) else "—"
            st.markdown(
                f'<div class="qs-date-row"><span class="k">Day Open</span><span class="v mono">{open_str}</span></div>'
                f'<div class="qs-date-row"><span class="k">Day High / Low</span><span class="v mono">{rng_today}</span></div>'
                f'<div class="qs-date-row"><span class="k">Volume</span><span class="v mono">{vol_str}</span></div>'
                f'<div class="qs-date-row"><span class="k">Earnings Date</span><span class="v">{pill(earn, UP if earn != "—" else MUTED)}</span></div>'
                f'<div class="qs-date-row"><span class="k">Ex-Dividend</span><span class="v">{pill(exd, MUTED)}</span></div>'
                f'<div class="qs-date-row"><span class="k">Type</span><span class="v">{escape(str(info.get("quote_type") or asset_mode))}</span></div>',
                unsafe_allow_html=True,
            )

    # ── Extra Commodities Analytics (when viewing Commodities) ──
    if asset_mode == "Commodities":
        comm_close = commodity_close_panel(comm_ohlcv)
        if not comm_close.empty:
            comm_syms = list(comm_close.columns)
            spy_bm = prices["SPY"] if "SPY" in prices.columns else None
            risk_tbl = compute_commodity_risk_table(comm_close, benchmark=spy_bm, rf_annual=rf)
            spreads = compute_spreads_and_ratios(comm_close)

            ca, cb = st.columns([1.15, 1], gap="small")
            with ca, st.container(border=True):
                panel_head("Gold & Oil · Normalized", "% change over period")
                fig_cn = go.Figure()
                for i, sym in enumerate(comm_syms):
                    s_c = comm_close[sym].dropna()
                    if s_c.empty or float(s_c.iloc[0]) == 0:
                        continue
                    rel = (s_c / float(s_c.iloc[0]) - 1.0) * 100.0
                    glow_line(fig_cn, rel.index, rel, SERIES[i % len(SERIES)], sym, f"{sym}  %{{y:+.2f}}%<extra></extra>")
                fig_cn.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
                plot(style(fig_cn, 320, ysuffix="%"))
            with cb, st.container(border=True):
                panel_head("Watchlist Correlation", "commodities vs your stocks")
                c_corr = commodity_equity_correlation(comm_close, prices)
                if c_corr.empty:
                    st.info("Insufficient overlapping dates for correlation matrix.")
                else:
                    fig_cc = go.Figure(
                        go.Heatmap(
                            z=c_corr.to_numpy(), x=list(c_corr.columns), y=list(c_corr.index),
                            zmin=-1, zmax=1, xgap=2, ygap=2, showscale=False,
                            colorscale=[[0, "#7F1D1D"], [0.5, "#1A1A1A"], [1, "#14532D"]],
                            texttemplate="%{z:.2f}", textfont=dict(family=FONT_MONO, size=10.5, color=TEXT),
                            hovertemplate="%{y} / %{x}<br>ρ %{z:.2f}<extra></extra>",
                        )
                    )
                    fig_cc.update_yaxes(autorange="reversed", showgrid=False, showspikes=False)
                    fig_cc.update_xaxes(showgrid=False, showspikes=False)
                    plot(style(fig_cc, 320, legend=False).update_layout(hovermode="closest"))

            if sel_tkr in comm_close.columns:
                proj = project_commodity_prices(comm_close[sel_tkr], horizon_days=int(proj_h), n_paths=1000)
                if proj:
                    with st.container(border=True):
                        panel_head(
                            f"{sel_tkr} · {proj_h}D Model Forecast Cone",
                            "GBM P05/P50/P95 + trend — model projection, not investment advice",
                        )
                        fidx = proj["future_index"]
                        fig_p = go.Figure()
                        hist_tail = comm_close[sel_tkr].tail(90)
                        glow_line(fig_p, hist_tail.index, hist_tail, TEXT, "Actual", "$%{y:,.2f}<extra></extra>")
                        fig_p.add_trace(go.Scatter(x=fidx, y=proj["p05"], mode="lines", name="P05", line=dict(color=rgba(DOWN, 0.85), width=1.2)))
                        fig_p.add_trace(go.Scatter(x=fidx, y=proj["p95"], mode="lines", name="P95", line=dict(color=rgba(UP, 0.85), width=1.2), fill="tonexty", fillcolor=rgba(UP, 0.08)))
                        glow_line(fig_p, fidx, proj["p50"], UP, "GBM Median", "P50  $%{y:,.2f}<extra></extra>", width=1.85)
                        plot(style(fig_p, 330))

            sp1, sp2 = st.columns(2, gap="small")
            with sp1, st.container(border=True):
                panel_head("Brent − WTI Spread", "BZ=F − CL=F · aligned dates")
                if "brent_wti_spread" in spreads:
                    bw = spreads["brent_wti_spread"]
                    fig_bw = go.Figure()
                    glow_line(fig_bw, bw.index, bw, UP, "Brent-WTI", "Spread  $%{y:+.2f}<extra></extra>", fill=True)
                    fig_bw.add_hline(y=0, line=dict(color=DIM, width=1, dash="dot"))
                    plot(style(fig_bw, 250, legend=False))
                else:
                    st.info("Both BZ=F and CL=F are required for the spread.")
            with sp2, st.container(border=True):
                panel_head("Gold / Oil Ratio", "GC=F / CL=F · aligned dates")
                if "gold_oil_ratio" in spreads:
                    gor = spreads["gold_oil_ratio"]
                    fig_go = go.Figure()
                    glow_line(fig_go, gor.index, gor, TEXT, "Gold/Oil", "Ratio  %{y:.2f}×<extra></extra>", fill=True)
                    plot(style(fig_go, 250, legend=False))
                else:
                    st.info("Both GC=F and CL=F are required for the ratio.")

            if not risk_tbl.empty:
                with st.container(border=True):
                    panel_head("Commodities Risk Table", "annualized metrics · historical VaR/CVaR · beta vs SPY")
                    r_rows = ""
                    for sym, r in risk_tbl.iterrows():
                        b_str = f"{r['Beta vs SPY']:.2f}" if np.isfinite(r["Beta vs SPY"]) else "—"
                        r_rows += (
                            f'<tr><td class="tk">{escape(sym)}</td><td class="txt">{escape(str(r["Name"]))}</td>'
                            f'<td>${r["Last"]:,.2f}</td><td>{pct(r["Ann. Vol"], 1)}</td>'
                            f'<td style="color:{tone(r["Sharpe"])}">{r["Sharpe"]:.2f}</td>'
                            f'<td style="color:{tone(r["Sortino"])}">{r["Sortino"]:.2f}</td>'
                            f'<td style="color:{DOWN}">{pct(r["Max Drawdown"], 1)}</td>'
                            f'<td style="color:{DOWN}">{pct(r["VaR 95%"], 2)}</td>'
                            f'<td style="color:{DOWN}">{pct(r["CVaR 95%"], 2)}</td>'
                            f'<td>{b_str}</td></tr>'
                        )
                    st.markdown(
                        '<div style="overflow-x:auto"><table class="qs-tbl sm">'
                        '<tr><th>Ticker</th><th style="text-align:left">Instrument</th><th>Last</th><th>Vol</th><th>Sharpe</th>'
                        '<th>Sortino</th><th>Max DD</th><th>VaR 95%</th><th>CVaR 95%</th><th>Beta SPY</th></tr>'
                        f'{r_rows}</table></div><div style="height:6px"></div>',
                        unsafe_allow_html=True,
                    )
