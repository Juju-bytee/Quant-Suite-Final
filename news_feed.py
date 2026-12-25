"""Free multi-source financial news aggregator with word-boundary lexicon scoring."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import email.utils
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

from stocks import fetch_news, safe_href

COMMODITY_NEWS_TICKERS: tuple[str, ...] = ("GC=F", "GLD", "CL=F", "BZ=F", "USO")
MAX_RSS_BYTES = 2_000_000

RSS_FEEDS: list[dict[str, str]] = [
    {"source": "Yahoo Finance", "url": "https://finance.yahoo.com/news/rssindex", "topic": "Equities"},
    {"source": "MarketWatch", "url": "https://feeds.marketwatch.com/marketwatch/topstories/", "topic": "Macro"},
    {"source": "CNBC Markets", "url": "https://www.cnbc.com/id/100003114/device/rss/rss.html", "topic": "Macro"},
    {"source": "Investing.com Commodities", "url": "https://www.investing.com/rss/news_11.rss", "topic": "Commodities"},
    {"source": "Investing.com Markets", "url": "https://www.investing.com/rss/news_25.rss", "topic": "Equities"},
]

_BULLISH_WORDS: frozenset[str] = frozenset(
    {
        "surge", "surges", "surging", "rally", "rallies", "jump", "jumps", "soar", "soars",
        "beat", "beats", "beating", "upgrade", "upgrades", "bullish", "record", "gain", "gains",
        "growth", "profit", "profits", "boost", "boosts", "strong", "strength", "rise", "rises",
        "breakout", "outperform", "buy", "optimism", "expand", "expansion", "rebound",
    }
)

_BEARISH_WORDS: frozenset[str] = frozenset(
    {
        "plunge", "plunges", "drop", "drops", "fall", "falls", "slide", "slides", "slump", "slumps",
        "miss", "misses", "downgrade", "downgrades", "bearish", "loss", "losses", "cut", "cuts",
        "weak", "weakness", "warning", "warns", "risk", "risks", "crash", "selloff", "sell-off",
        "fear", "fears", "recession", "inflation", "tariff", "tariffs", "decline", "declines",
        "underperform", "lawsuit", "probe", "tumble", "tumbles",
    }
)

_GOLD_RE = re.compile(r"\b(gold|bullion|precious metal|silver|gld)\b|gc=f", re.IGNORECASE)
_OIL_RE = re.compile(r"\b(oil|crude|wti|brent|opec|barrel|uso)\b|cl=f|bz=f", re.IGNORECASE)
_MACRO_RE = re.compile(r"\b(fed|fomc|inflation|cpi|ppi|treasury|yield|gdp|payroll|rates|tariff|macro)\b", re.IGNORECASE)


def score_sentiment(text: str) -> tuple[str, int]:
    """Return ('Bullish' | 'Neutral' | 'Bearish', integer score) using a word-level lexicon."""
    tokens = re.findall(r"[a-zA-Z\-]+", (text or "").lower())
    score = 0
    for tok in tokens:
        if tok in _BULLISH_WORDS:
            score += 1
        elif tok in _BEARISH_WORDS:
            score -= 1
    if score > 0:
        return "Bullish", score
    if score < 0:
        return "Bearish", score
    return "Neutral", 0


def classify_topic(title: str, default: str = "Equities") -> str:
    txt = title or ""
    if _GOLD_RE.search(txt) and "golden ocean" not in txt.lower():
        return "Gold"
    if _OIL_RE.search(txt):
        return "Oil"
    if _MACRO_RE.search(txt):
        return "Macro"
    return default


def parse_pub_date(raw: str) -> tuple[str, float]:
    """Parse RFC-2822, ISO-8601 (including trailing Z), or YYYY-MM-DD dates to UTC."""
    if not raw:
        return "", 0.0
    txt = str(raw).strip()
    try:
        dt = email.utils.parsedate_to_datetime(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M"), dt.timestamp()
    except Exception:
        pass
    try:
        iso = txt.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M"), dt.timestamp()
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(txt, fmt).replace(tzinfo=timezone.utc)
            out_fmt = "%Y-%m-%d %H:%M" if "H" in fmt else "%Y-%m-%d"
            return dt.strftime(out_fmt), dt.timestamp()
        except Exception:
            continue
    return txt[:16], 0.0


def parse_rss_xml(xml_bytes: bytes, source: str, default_topic: str = "Macro", limit: int = 12) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom XML bytes using Python's built-in ElementTree."""
    items: list[dict[str, Any]] = []
    if not xml_bytes:
        return items
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return items

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()

    def _child_text(elem: ET.Element, *names: str) -> str:
        targets = {n.lower() for n in names}
        fallback_link = ""
        for child in elem:
            name = _local(child.tag)
            if name not in targets:
                continue
            if name == "link" and child.attrib.get("href"):
                rel = child.attrib.get("rel", "alternate").lower()
                href = child.attrib["href"].strip()
                if rel == "alternate":
                    return href
                if not fallback_link:
                    fallback_link = href
                continue
            if child.text and child.text.strip():
                return child.text.strip()
        return fallback_link

    nodes = [el for el in root.iter() if _local(el.tag) in ("item", "entry")]
    for node in nodes:
        title = _child_text(node, "title")
        if not title:
            continue
        link = safe_href(_child_text(node, "link"))
        pub_raw = _child_text(node, "pubDate", "published", "updated")
        pub_str, ts = parse_pub_date(pub_raw)
        sentiment, score = score_sentiment(title)
        topic = classify_topic(title, default=default_topic)
        items.append(
            {
                "title": title,
                "source": source,
                "link": link,
                "published": pub_str,
                "ts": ts,
                "ticker": "",
                "topic": topic,
                "sentiment": sentiment,
                "sentiment_score": score,
            }
        )
        if len(items) >= limit:
            break
    return items


def fetch_rss_feed(
    url: str,
    source: str,
    default_topic: str = "Macro",
    timeout: float = 4.0,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Fetch a single RSS feed with bounded response size and caller timeout."""
    safe_url = safe_href(url)
    if not safe_url:
        return []
    try:
        req = urllib.request.Request(safe_url, headers={"User-Agent": "Mozilla/5.0 QuantSuite/1.0"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            data = resp.read(MAX_RSS_BYTES)
        return parse_rss_xml(data, source=source, default_topic=default_topic, limit=limit)
    except Exception:
        return []


def dedupe_and_rank_news(raw_items: list[dict[str, Any]], max_items: int = 60) -> dict[str, Any]:
    """Deduplicate by normalized title (merging ticker tags), sort newest-first, and count sentiment."""
    by_norm: dict[str, dict[str, Any]] = {}
    for it in raw_items:
        norm = re.sub(r"\W+", " ", it.get("title", "").lower()).strip()
        if not norm:
            continue
        if norm not in by_norm:
            by_norm[norm] = dict(it)
        else:
            existing = by_norm[norm]
            if not existing.get("ticker") and it.get("ticker"):
                existing["ticker"] = it["ticker"]
            if it.get("ts", 0.0) > existing.get("ts", 0.0):
                existing["ts"] = it["ts"]
                existing["published"] = it.get("published", existing.get("published", ""))

    deduped = sorted(by_norm.values(), key=lambda x: float(x.get("ts", 0.0)), reverse=True)
    items = deduped[:max_items]
    counts = {
        "Bullish": sum(1 for x in items if x["sentiment"] == "Bullish"),
        "Neutral": sum(1 for x in items if x["sentiment"] == "Neutral"),
        "Bearish": sum(1 for x in items if x["sentiment"] == "Bearish"),
    }
    return {"items": items, "counts": counts}


def aggregate_news(
    tickers: list[str] | tuple[str, ...],
    include_commodities: bool = True,
    include_rss: bool = True,
    per_ticker_limit: int = 5,
    rss_timeout: float = 4.0,
    max_items: int = 60,
) -> dict[str, Any]:
    """Aggregate yfinance + parallel RSS headlines, deduplicate, sort newest-first, and score sentiment."""
    raw_items: list[dict[str, Any]] = []
    errors: list[str] = []

    sym_list = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if include_commodities:
        for cs in COMMODITY_NEWS_TICKERS:
            if cs not in sym_list:
                sym_list.append(cs)

    for sym in sym_list:
        default_topic = "Gold" if sym in ("GC=F", "GLD") else "Oil" if sym in ("CL=F", "BZ=F", "USO") else "Equities"
        try:
            yf_items = fetch_news(sym, limit=per_ticker_limit)
        except Exception:
            yf_items = []
        for it in yf_items:
            title = it.get("title", "")
            if not title:
                continue
            pub_str = it.get("published", "")
            ts = float(it.get("ts", 0.0))
            if ts == 0.0 and pub_str:
                pub_str, ts = parse_pub_date(pub_str)
            sent, score = score_sentiment(title)
            raw_items.append(
                {
                    "title": title,
                    "source": it.get("publisher") or f"yfinance ({sym})",
                    "link": safe_href(it.get("link", "")),
                    "published": pub_str,
                    "ts": ts,
                    "ticker": sym,
                    "topic": classify_topic(title, default=default_topic),
                    "sentiment": sent,
                    "sentiment_score": score,
                }
            )

    if include_rss and RSS_FEEDS:
        with ThreadPoolExecutor(max_workers=min(5, len(RSS_FEEDS))) as pool:
            futs = {
                pool.submit(
                    fetch_rss_feed,
                    feed["url"],
                    feed["source"],
                    feed["topic"],
                    rss_timeout,
                    10,
                ): feed["source"]
                for feed in RSS_FEEDS
            }
            for fut in as_completed(futs):
                src_name = futs[fut]
                try:
                    found = fut.result()
                except Exception:
                    found = []
                if not found:
                    errors.append(src_name)
                raw_items.extend(found)

    ranked = dedupe_and_rank_news(raw_items, max_items=max_items)
    ranked["feed_misses"] = errors
    ranked["tickers_queried"] = sym_list
    return ranked


def _fetch_google_news_rss(query: str, ticker: str, topic: str, timeout: float = 4.0, limit: int = 8) -> list[dict[str, Any]]:
    """Query free Google News RSS (no API key) for today's ticker/asset headlines."""
    q = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "QuantSuite/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read(MAX_RSS_BYTES)
    items = parse_rss_xml(xml_bytes, source="Google News", default_topic=topic, limit=limit)
    for it in items:
        it["ticker"] = ticker
    return items


def _fetch_finnhub_company_news(ticker: str, api_key: str, timeout: float = 4.0, limit: int = 8) -> list[dict[str, Any]]:
    """Optional free Finnhub company news lookup when FINNHUB_API_KEY is configured."""
    today = datetime.now(timezone.utc).date()
    frm = (today - timedelta(days=7)).isoformat()
    to = today.isoformat()
    url = (
        f"https://finnhub.io/api/v1/company-news?symbol={urllib.parse.quote(ticker)}"
        f"&from={frm}&to={to}&token={urllib.parse.quote(api_key)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "QuantSuite/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read(MAX_RSS_BYTES).decode("utf-8", errors="ignore"))
    out: list[dict[str, Any]] = []
    if not isinstance(payload, list):
        return out
    for row in payload[:limit]:
        if not isinstance(row, dict):
            continue
        title = str(row.get("headline") or "").strip()
        if not title:
            continue
        dt_ts = float(row.get("datetime") or 0.0)
        pub_str = datetime.fromtimestamp(dt_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if dt_ts > 0 else ""
        sent, score = score_sentiment(title)
        out.append(
            {
                "title": title,
                "source": str(row.get("source") or "Finnhub"),
                "link": safe_href(row.get("url") or ""),
                "published": pub_str,
                "ts": dt_ts,
                "ticker": ticker,
                "topic": classify_topic(title, default="Equities"),
                "sentiment": sent,
                "sentiment_score": score,
            }
        )
    return out


def fetch_ticker_news_live(
    ticker: str,
    asset_name: str = "",
    finnhub_key: str = "",
    timeout: float = 4.0,
    max_items: int = 12,
) -> dict[str, Any]:
    """Fetch live per-asset headlines via yfinance + Google News RSS + optional Finnhub key."""
    sym = str(ticker).strip().upper()
    default_topic = "Gold" if sym in ("GC=F", "GLD") else "Oil" if sym in ("CL=F", "BZ=F", "USO") else "Equities"
    clean_name = re.sub(r"\b(inc|corp|corporation|ltd|plc|co|etf|futures)\b\.?", "", asset_name or "", flags=re.IGNORECASE).strip()
    if sym in ("GC=F", "GLD"):
        q = "gold price bullion OR GLD"
    elif sym in ("CL=F", "BZ=F", "USO"):
        q = "crude oil price WTI Brent"
    elif clean_name:
        q = f"{clean_name} {sym} stock"
    else:
        q = f"{sym} stock"

    raw_items: list[dict[str, Any]] = []
    sources_used: list[str] = []
    fh_key = (finnhub_key or os.environ.get("FINNHUB_API_KEY", "")).strip()

    def _yf_task() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for it in fetch_news(sym, limit=max_items):
            t = it.get("title", "")
            if not t:
                continue
            pub_str = it.get("published", "")
            ts = float(it.get("ts", 0.0))
            if ts == 0.0 and pub_str:
                pub_str, ts = parse_pub_date(pub_str)
            sent, score = score_sentiment(t)
            out.append(
                {
                    "title": t,
                    "source": it.get("publisher") or "Yahoo Finance",
                    "link": safe_href(it.get("link", "")),
                    "published": pub_str,
                    "ts": ts,
                    "ticker": sym,
                    "topic": classify_topic(t, default=default_topic),
                    "sentiment": sent,
                    "sentiment_score": score,
                }
            )
        return out

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_yf = pool.submit(_yf_task)
        f_gn = pool.submit(_fetch_google_news_rss, q, sym, default_topic, timeout, max_items)
        f_fh = pool.submit(_fetch_finnhub_company_news, sym, fh_key, timeout, max_items) if (fh_key and "=" not in sym) else None

        for label, fut in (("yfinance", f_yf), ("Google News RSS", f_gn), ("Finnhub API", f_fh)):
            if fut is None:
                continue
            try:
                res = fut.result()
                if res:
                    sources_used.append(label)
                    raw_items.extend(res)
            except Exception:
                continue

    ranked = dedupe_and_rank_news(raw_items, max_items=max_items)
    ranked["sources_used"] = sources_used
    ranked["finnhub_active"] = bool(fh_key)
    return ranked
