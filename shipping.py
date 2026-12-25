"""Maritime & shipping tracker: reference fleet, conflict zones, attacks, port delays,
top 20 shipping stocks, trade-route revenue/profit modeling, and maritime news.

All vessel positions, conflict/attack markers, port delay metrics, and route economics
are reference / modeled estimates (no live AIS feed client is bundled). Stock prices,
company fundamentals, and news headlines are fetched live from yfinance and RSS feeds.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any

import numpy as np
import pandas as pd

from news_feed import dedupe_and_rank_news, fetch_rss_feed, parse_pub_date, score_sentiment
from stocks import fetch_news, safe_href

REFERENCE_DATE = "2026-12-21"

SHIPPING_STOCKS: dict[str, dict[str, str]] = {
    # Container Liners & Lessors (7)
    "MAERSK-B.CO": {"name": "A.P. Moller – Maersk", "segment": "Container", "currency": "DKK"},
    "HLAG.DE": {"name": "Hapag-Lloyd AG", "segment": "Container", "currency": "EUR"},
    "ZIM": {"name": "ZIM Integrated Shipping", "segment": "Container", "currency": "USD"},
    "MATX": {"name": "Matson, Inc.", "segment": "Container", "currency": "USD"},
    "DAC": {"name": "Danaos Corporation", "segment": "Container", "currency": "USD"},
    "GSL": {"name": "Global Ship Lease", "segment": "Container", "currency": "USD"},
    "CMRE": {"name": "Costamare Inc.", "segment": "Container", "currency": "USD"},
    # Crude & Product Tankers (6)
    "FRO": {"name": "Frontline plc", "segment": "Tankers", "currency": "USD"},
    "STNG": {"name": "Scorpio Tankers", "segment": "Tankers", "currency": "USD"},
    "TNK": {"name": "Teekay Tankers", "segment": "Tankers", "currency": "USD"},
    "INSW": {"name": "International Seaways", "segment": "Tankers", "currency": "USD"},
    "DHT": {"name": "DHT Holdings", "segment": "Tankers", "currency": "USD"},
    "NAT": {"name": "Nordic American Tankers", "segment": "Tankers", "currency": "USD"},
    # Dry Bulk Carriers (4)
    "SBLK": {"name": "Star Bulk Carriers", "segment": "Dry Bulk", "currency": "USD"},
    "GOGL": {"name": "Golden Ocean Group", "segment": "Dry Bulk", "currency": "USD"},
    "GNK": {"name": "Genco Shipping & Trading", "segment": "Dry Bulk", "currency": "USD"},
    "NMM": {"name": "Navios Maritime Partners", "segment": "Dry Bulk", "currency": "USD"},
    # LNG & LPG Carriers (3)
    "FLNG": {"name": "FLEX LNG Ltd.", "segment": "LNG / LPG", "currency": "USD"},
    "GLNG": {"name": "Golar LNG Limited", "segment": "LNG / LPG", "currency": "USD"},
    "LPG": {"name": "Dorian LPG Ltd.", "segment": "LNG / LPG", "currency": "USD"},
}

FREIGHT_ETFS: dict[str, dict[str, str]] = {
    "BDRY": {"name": "Breakwave Dry Bulk ETF", "segment": "Freight ETFs", "currency": "USD"},
    "BOAT": {"name": "SonicShares Global Shipping ETF", "segment": "Freight ETFs", "currency": "USD"},
}

ALL_SHIPPING_SECURITIES: dict[str, dict[str, str]] = {**SHIPPING_STOCKS, **FREIGHT_ETFS}

SHIPPING_SEGMENTS: tuple[str, ...] = ("All", "Container", "Tankers", "Dry Bulk", "LNG / LPG", "Freight ETFs")

MARITIME_RSS_FEEDS: list[dict[str, str]] = [
    {"source": "gCaptain", "url": "https://gcaptain.com/feed/"},
    {"source": "Splash247", "url": "https://splash247.com/feed/"},
    {"source": "Hellenic Shipping News", "url": "https://www.hellenicshippingnews.com/feed/"},
    {"source": "FreightWaves", "url": "https://www.freightwaves.com/feed"},
]

# Clockwise polygons (negative signed area in lon/lat) so D3-geo fills interior regions.
CONFLICT_ZONES: list[dict[str, Any]] = [
    {
        "name": "Red Sea & Bab el-Mandeb",
        "risk": "Critical",
        "note": "Drone/missile threat; major container liners rerouting via Cape of Good Hope.",
        "lats": [11.5, 12.6, 16.5, 22.0, 21.5, 15.8, 11.5, 11.5],
        "lons": [42.0, 42.3, 40.5, 37.0, 40.0, 43.2, 45.2, 42.0],
    },
    {
        "name": "Gulf of Aden / Arabian Sea Approach",
        "risk": "High",
        "note": "Elevated piracy & spillover strike risk along eastbound Suez approach.",
        "lats": [10.0, 11.6, 15.0, 15.5, 10.0, 10.0],
        "lons": [45.0, 44.0, 47.0, 54.0, 54.0, 45.0],
    },
    {
        "name": "Strait of Hormuz",
        "risk": "Elevated",
        "note": "~20% of global seaborne petroleum liquids transit this narrow corridor.",
        "lats": [24.8, 27.6, 27.6, 24.8, 24.8],
        "lons": [54.2, 54.2, 58.2, 58.2, 54.2],
    },
    {
        "name": "Black Sea Northern Corridor",
        "risk": "Critical",
        "note": "Active military risk zone; elevated war-risk insurance for grain & crude tankers.",
        "lats": [43.2, 47.0, 47.0, 43.2, 43.2],
        "lons": [28.0, 28.0, 39.5, 39.5, 28.0],
    },
    {
        "name": "Gulf of Guinea",
        "risk": "High",
        "note": "Piracy / armed robbery advisory for West African tanker & feeder traffic.",
        "lats": [0.5, 6.2, 6.2, 0.5, 0.5],
        "lons": [-1.5, -1.5, 9.5, 9.5, -1.5],
    },
]

SHIPPING_ATTACKS: list[dict[str, Any]] = [
    {"id": "INC-01", "corridor": "Bab el-Mandeb", "lat": 12.78, "lon": 43.28, "type": "Missile / Drone Advisory", "severity": "Critical", "note": "Reference hotspot — highest reroute trigger zone"},
    {"id": "INC-02", "corridor": "Southern Red Sea", "lat": 14.35, "lon": 42.15, "type": "Surface Threat", "severity": "Critical", "note": "Commercial container & bulk carrier disruption"},
    {"id": "INC-03", "corridor": "Central Red Sea", "lat": 17.60, "lon": 40.30, "type": "Security Incident", "severity": "High", "note": "Naval escort & AIS-dark transits reported"},
    {"id": "INC-04", "corridor": "Gulf of Aden", "lat": 12.40, "lon": 47.90, "type": "Anti-ship / Skiff Alert", "severity": "High", "note": "Keep 12nm+ CPA; follow BMP5 guidelines"},
    {"id": "INC-05", "corridor": "Gulf of Oman", "lat": 25.60, "lon": 57.10, "type": "Tanker Seizure / Harassment Risk", "severity": "Elevated", "note": "Heightened scrutiny for VLCC & product tankers"},
    {"id": "INC-06", "corridor": "Strait of Hormuz", "lat": 26.55, "lon": 56.35, "type": "GPS Spoofing / Detainment Risk", "severity": "Elevated", "note": "Elevated war-risk premium corridor"},
    {"id": "INC-07", "corridor": "NW Black Sea", "lat": 45.65, "lon": 30.85, "type": "Mine / Aerial Risk", "severity": "Critical", "note": "Restricted insurance hull zone"},
    {"id": "INC-08", "corridor": "Gulf of Guinea (Lagos)", "lat": 4.20, "lon": 4.10, "type": "Boarding / Piracy Risk", "severity": "High", "note": "Night-time anchorage precautions advised"},
    {"id": "INC-09", "corridor": "Somali Basin", "lat": 7.80, "lon": 53.50, "type": "Piracy Advisory", "severity": "Elevated", "note": "Expanded maritime security patrol zone"},
]

MAJOR_PORTS: list[dict[str, Any]] = [
    {"name": "Jebel Ali", "code": "AEJEA", "country": "UAE", "lat": 25.01, "lon": 55.06, "delay_days": 1.4, "util_pct": 84, "reason": "Transshipment surge from Red Sea diversions", "label": True},
    {"name": "Kochi", "code": "INCOK", "country": "India", "lat": 9.97, "lon": 76.27, "delay_days": 0.9, "util_pct": 72, "reason": "Monsoon berth pacing & feeder bunching", "label": True},
    {"name": "Mundra", "code": "INMUN", "country": "India", "lat": 22.84, "lon": 69.72, "delay_days": 1.6, "util_pct": 86, "reason": "High container & energy cargo arrivals", "label": True},
    {"name": "Fujairah", "code": "AEFJR", "country": "UAE", "lat": 25.12, "lon": 56.36, "delay_days": 0.6, "util_pct": 75, "reason": "Normal bunker queue", "label": False},
    {"name": "Ras Tanura", "code": "SARTA", "country": "Saudi Arabia", "lat": 26.64, "lon": 50.16, "delay_days": 0.5, "util_pct": 78, "reason": "Normal crude loading cadence", "label": True},
    {"name": "Colombo", "code": "LKCMB", "country": "Sri Lanka", "lat": 6.94, "lon": 79.84, "delay_days": 2.3, "util_pct": 91, "reason": "Heavy South Asia transshipment spillover", "label": True},
    {"name": "Singapore", "code": "SGSIN", "country": "Singapore", "lat": 1.26, "lon": 103.82, "delay_days": 2.8, "util_pct": 93, "reason": "Vessel bunching from Cape reroutes", "label": True},
    {"name": "Shanghai", "code": "CNSHA", "country": "China", "lat": 31.23, "lon": 121.49, "delay_days": 1.9, "util_pct": 88, "reason": "Fog/weather & peak export sailings", "label": True},
    {"name": "Qingdao", "code": "CNTAO", "country": "China", "lat": 36.07, "lon": 120.38, "delay_days": 1.2, "util_pct": 81, "reason": "Iron ore discharge queue", "label": True},
    {"name": "Busan", "code": "KRPUS", "country": "South Korea", "lat": 35.10, "lon": 129.04, "delay_days": 1.0, "util_pct": 79, "reason": "Normal hub operations", "label": True},
    {"name": "Tokyo", "code": "JPTYO", "country": "Japan", "lat": 35.62, "lon": 139.77, "delay_days": 0.5, "util_pct": 74, "reason": "Normal", "label": True},
    {"name": "Rotterdam", "code": "NLRTM", "country": "Netherlands", "lat": 51.92, "lon": 4.48, "delay_days": 1.8, "util_pct": 85, "reason": "Off-schedule Asia–Europe arrivals", "label": True},
    {"name": "Antwerp", "code": "BEANR", "country": "Belgium", "lat": 51.26, "lon": 4.40, "delay_days": 2.1, "util_pct": 87, "reason": "Yard density & barge backlog", "label": False},
    {"name": "Suez / Port Said", "code": "EGSUZ", "country": "Egypt", "lat": 30.00, "lon": 32.55, "delay_days": 0.8, "util_pct": 48, "reason": "Lower transit volume due to Red Sea risk", "label": True},
    {"name": "Cape Town", "code": "ZACPT", "country": "South Africa", "lat": -33.90, "lon": 18.43, "delay_days": 2.5, "util_pct": 89, "reason": "Bunker/wind delays from diverted fleet", "label": True},
    {"name": "Durban", "code": "ZADUR", "country": "South Africa", "lat": -29.87, "lon": 31.03, "delay_days": 3.4, "util_pct": 94, "reason": "Crane maintenance & backlog", "label": False},
    {"name": "Tubarao", "code": "BRTUB", "country": "Brazil", "lat": -20.29, "lon": -40.24, "delay_days": 1.5, "util_pct": 82, "reason": "Capesize iron ore berth queue", "label": True},
    {"name": "Santos", "code": "BRSSZ", "country": "Brazil", "lat": -23.96, "lon": -46.30, "delay_days": 2.4, "util_pct": 90, "reason": "Agri & container export queue", "label": False},
    {"name": "Sabine Pass", "code": "USSBP", "country": "USA", "lat": 29.73, "lon": -93.87, "delay_days": 0.6, "util_pct": 80, "reason": "Steady LNG liquefaction loading", "label": True},
    {"name": "Houston", "code": "USHOU", "country": "USA", "lat": 29.73, "lon": -95.27, "delay_days": 1.1, "util_pct": 81, "reason": "Channel fog advisory", "label": True},
    {"name": "Savannah", "code": "USSAV", "country": "USA", "lat": 32.13, "lon": -81.14, "delay_days": 1.3, "util_pct": 83, "reason": "Steady US East Coast import flow", "label": True},
    {"name": "Los Angeles", "code": "USLAX", "country": "USA", "lat": 33.74, "lon": -118.27, "delay_days": 1.7, "util_pct": 84, "reason": "Rail intermodal dwell", "label": True},
]

REFERENCE_VESSELS: list[dict[str, Any]] = [
    {"imo": "9841201", "name": "JEBEL ALI EXPRESS", "type": "Container", "ticker": "MATX", "lat": 21.8, "lon": 60.4, "speed": 15.2, "destination": "Kochi", "status": "Underway"},
    {"imo": "9841202", "name": "ARABIAN PEARL", "type": "Container", "ticker": "ZIM", "lat": 16.4, "lon": 67.8, "speed": 14.8, "destination": "Kochi", "status": "Underway"},
    {"imo": "9841203", "name": "MALABAR TRADER", "type": "Tankers", "ticker": "STNG", "lat": 13.1, "lon": 72.3, "speed": 13.4, "destination": "Jebel Ali", "status": "Underway"},
    {"imo": "9841204", "name": "GULF NAVIGATOR", "type": "LNG / LPG", "ticker": "LPG", "lat": 23.6, "lon": 64.9, "speed": 15.9, "destination": "Mundra", "status": "Underway"},
    {"imo": "9841205", "name": "MAERSK MUMBAI", "type": "Container", "ticker": "MAERSK-B.CO", "lat": 22.1, "lon": 68.5, "speed": 0.6, "destination": "Mundra", "status": "Anchored"},
    {"imo": "9708851", "name": "FRONTLINE SPIRIT", "type": "Tankers", "ticker": "FRO", "lat": 25.9, "lon": 57.1, "speed": 13.2, "destination": "Singapore", "status": "Underway"},
    {"imo": "9708852", "name": "DHT PEGASUS", "type": "Tankers", "ticker": "DHT", "lat": 24.4, "lon": 59.8, "speed": 12.8, "destination": "Qingdao", "status": "Underway"},
    {"imo": "9708853", "name": "NORDIC HARMONY", "type": "Tankers", "ticker": "NAT", "lat": 26.2, "lon": 52.8, "speed": 0.4, "destination": "Ras Tanura", "status": "Anchored"},
    {"imo": "9708854", "name": "HORMUZ STAR", "type": "LNG / LPG", "ticker": "FLNG", "lat": 25.0, "lon": 55.6, "speed": 14.5, "destination": "Tokyo", "status": "Underway"},
    {"imo": "9839123", "name": "ZIM MOUNT EVEREST", "type": "Container", "ticker": "ZIM", "lat": -33.8, "lon": 17.2, "speed": 18.4, "destination": "Rotterdam", "status": "Rerouted"},
    {"imo": "9839124", "name": "MAERSK SENTOSA", "type": "Container", "ticker": "MAERSK-B.CO", "lat": -35.2, "lon": 21.8, "speed": 19.1, "destination": "Rotterdam", "status": "Rerouted"},
    {"imo": "9839125", "name": "HAPAG AL JUBAIL", "type": "Container", "ticker": "HLAG.DE", "lat": -25.4, "lon": 36.2, "speed": 17.9, "destination": "Antwerp", "status": "Rerouted"},
    {"imo": "9839126", "name": "SCORPIO ADEN", "type": "Tankers", "ticker": "STNG", "lat": -14.8, "lon": 41.2, "speed": 14.0, "destination": "Cape Town", "status": "Rerouted"},
    {"imo": "9839127", "name": "COSTAMARE ATLAS", "type": "Container", "ticker": "CMRE", "lat": -18.5, "lon": 8.4, "speed": 17.2, "destination": "Rotterdam", "status": "Rerouted"},
    {"imo": "9839128", "name": "GSL MERIDIAN", "type": "Container", "ticker": "GSL", "lat": -31.5, "lon": 12.6, "speed": 16.5, "destination": "Rotterdam", "status": "Rerouted"},
    {"imo": "9741289", "name": "SCORPIO HORIZON", "type": "Tankers", "ticker": "STNG", "lat": 1.9, "lon": 102.4, "speed": 14.1, "destination": "Singapore", "status": "Underway"},
    {"imo": "9741290", "name": "TEEKAY MALACCA", "type": "Tankers", "ticker": "TNK", "lat": 5.8, "lon": 92.6, "speed": 13.7, "destination": "Busan", "status": "Underway"},
    {"imo": "9741291", "name": "STAR BULK LANKA", "type": "Dry Bulk", "ticker": "SBLK", "lat": 5.2, "lon": 80.5, "speed": 0.5, "destination": "Colombo", "status": "Anchored"},
    {"imo": "9624510", "name": "STAR BULK TITAN", "type": "Dry Bulk", "ticker": "SBLK", "lat": -20.5, "lon": 116.8, "speed": 12.6, "destination": "Qingdao", "status": "Underway"},
    {"imo": "9624511", "name": "GENCO EMPIRE", "type": "Dry Bulk", "ticker": "GNK", "lat": -8.4, "lon": 106.2, "speed": 11.8, "destination": "Shanghai", "status": "Underway"},
    {"imo": "9624512", "name": "NAVIOS PACIFIC", "type": "Dry Bulk", "ticker": "NMM", "lat": 11.5, "lon": 112.4, "speed": 12.3, "destination": "Qingdao", "status": "Underway"},
    {"imo": "9752104", "name": "MATSON PACIFIC", "type": "Container", "ticker": "MATX", "lat": 28.1, "lon": -142.3, "speed": 21.0, "destination": "Los Angeles", "status": "Underway"},
    {"imo": "9752105", "name": "DANAOS VOYAGER", "type": "Container", "ticker": "DAC", "lat": 31.2, "lon": 121.6, "speed": 0.4, "destination": "Shanghai", "status": "Anchored"},
    {"imo": "9752106", "name": "HAPAG OSAKA", "type": "Container", "ticker": "HLAG.DE", "lat": 37.5, "lon": 156.8, "speed": 19.6, "destination": "Los Angeles", "status": "Underway"},
    {"imo": "9752107", "name": "MAERSK EMERALD", "type": "Container", "ticker": "MAERSK-B.CO", "lat": 41.2, "lon": -169.4, "speed": 18.8, "destination": "Busan", "status": "Underway"},
    {"imo": "9752108", "name": "ZIM SHANGHAI", "type": "Container", "ticker": "ZIM", "lat": 34.4, "lon": -125.1, "speed": 17.4, "destination": "Los Angeles", "status": "Underway"},
    {"imo": "9810342", "name": "GOLDEN OCEAN PRIDE", "type": "Dry Bulk", "ticker": "GOGL", "lat": -6.2, "lon": -34.8, "speed": 11.9, "destination": "Rotterdam", "status": "Underway"},
    {"imo": "9810343", "name": "STAR BULK BRAZIL", "type": "Dry Bulk", "ticker": "SBLK", "lat": -21.9, "lon": -38.5, "speed": 12.2, "destination": "Qingdao", "status": "Underway"},
    {"imo": "9863201", "name": "FLEX LNG ENDEAVOUR", "type": "LNG / LPG", "ticker": "FLNG", "lat": 37.8, "lon": -52.4, "speed": 16.5, "destination": "Rotterdam", "status": "Underway"},
    {"imo": "9863202", "name": "GOLAR ARCTIC", "type": "LNG / LPG", "ticker": "GLNG", "lat": 51.4, "lon": 2.9, "speed": 15.7, "destination": "Rotterdam", "status": "Underway"},
    {"imo": "9863203", "name": "DORIAN HELIOS", "type": "LNG / LPG", "ticker": "LPG", "lat": 27.9, "lon": -89.2, "speed": 15.2, "destination": "Antwerp", "status": "Underway"},
    {"imo": "9698440", "name": "SEAWAYS ATLANTIC", "type": "Tankers", "ticker": "INSW", "lat": 36.1, "lon": -5.4, "speed": 13.8, "destination": "Houston", "status": "Underway"},
    {"imo": "9698441", "name": "FRONTLINE NORTH", "type": "Tankers", "ticker": "FRO", "lat": 42.5, "lon": -34.1, "speed": 13.6, "destination": "Rotterdam", "status": "Underway"},
    {"imo": "9698442", "name": "TEEKAY GULF", "type": "Tankers", "ticker": "TNK", "lat": 26.8, "lon": -84.1, "speed": 12.9, "destination": "Savannah", "status": "Underway"},
    {"imo": "9698443", "name": "HAPAG PANAMA", "type": "Container", "ticker": "HLAG.DE", "lat": 9.3, "lon": -79.8, "speed": 0.8, "destination": "Savannah", "status": "Anchored"},
    {"imo": "9698444", "name": "SEAWAYS NIGERIA", "type": "Tankers", "ticker": "INSW", "lat": 2.9, "lon": 2.1, "speed": 13.5, "destination": "Rotterdam", "status": "Rerouted"},
]

SHIPPING_ROUTES: list[dict[str, Any]] = [
    {
        "id": "JEAKOK",
        "name": "Jebel Ali → Kochi",
        "origin": "Jebel Ali (UAE)",
        "destination": "Kochi (India)",
        "segment": "Container",
        "vessel_class": "Feeder Container Ship (2,800 TEU)",
        "unit": "TEU",
        "capacity": 2800.0,
        "distance_nm": 1560,
        "transit_days": 5.0,
        "port_days": 2.0,
        "default_rate": 460.0,
        "default_bunker_price": 560.0,
        "bunker_tons_per_day": 42.0,
        "port_canal_fees": 145_000.0,
        "default_opex_day": 21_000.0,
        "default_utilization": 82.0,
        "backhaul_rate_factor": 0.55,
        "backhaul_util_factor": 0.65,
        "war_risk_pct": 0.5,
        "conflict_note": "Passes near Strait of Hormuz / Arabian Sea watch zone",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "ZIM", "GSL"],
        "goods_traded": [
            {"cargo": "Polymers & Petrochemicals", "share": 28},
            {"cargo": "Refined Fuel, Lubricants & LPG", "share": 22},
            {"cargo": "Aluminum, Steel & Metals", "share": 18},
            {"cargo": "Consumer Electronics & Retail", "share": 16},
            {"cargo": "Auto Parts, Machinery & Re-exports", "share": 16},
        ],
        "return_cargo": "Spices, marine products, cashews, textiles, coir, rubber & engineering goods",
        "lats": [25.01, 24.40, 20.50, 14.90, 9.97],
        "lons": [55.06, 58.60, 64.20, 70.80, 76.27],
    },
    {
        "id": "JEAMUN",
        "name": "Jebel Ali → Mundra",
        "origin": "Jebel Ali (UAE)",
        "destination": "Mundra (India)",
        "segment": "Container",
        "vessel_class": "Regional Feeder (3,500 TEU)",
        "unit": "TEU",
        "capacity": 3500.0,
        "distance_nm": 920,
        "transit_days": 3.5,
        "port_days": 2.0,
        "default_rate": 380.0,
        "default_bunker_price": 560.0,
        "bunker_tons_per_day": 46.0,
        "port_canal_fees": 155_000.0,
        "default_opex_day": 23_000.0,
        "default_utilization": 85.0,
        "backhaul_rate_factor": 0.50,
        "backhaul_util_factor": 0.60,
        "war_risk_pct": 0.6,
        "conflict_note": "Northern Arabian Sea / Hormuz approach",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "CMRE"],
        "goods_traded": [
            {"cargo": "Petrochemicals & Plastics", "share": 34},
            {"cargo": "Industrial Machinery", "share": 20},
            {"cargo": "Aluminum & Copper Ingots", "share": 18},
            {"cargo": "Foodstuffs & Dates", "share": 14},
            {"cargo": "General Re-export Cargo", "share": 14},
        ],
        "return_cargo": "Rice, pharmaceuticals, cotton textiles, tiles & auto components",
        "lats": [25.01, 24.60, 23.60, 22.84],
        "lons": [55.06, 59.50, 65.00, 69.72],
    },
    {
        "id": "RTASIN",
        "name": "Ras Tanura → Singapore",
        "origin": "Ras Tanura (Saudi Arabia)",
        "destination": "Singapore",
        "segment": "Tankers",
        "vessel_class": "VLCC Crude Tanker (2.0M bbl)",
        "unit": "bbl",
        "capacity": 2_000_000.0,
        "distance_nm": 3850,
        "transit_days": 13.0,
        "port_days": 2.5,
        "default_rate": 2.10,
        "default_bunker_price": 555.0,
        "bunker_tons_per_day": 68.0,
        "port_canal_fees": 210_000.0,
        "default_opex_day": 42_000.0,
        "default_utilization": 94.0,
        "backhaul_rate_factor": 0.0,
        "backhaul_util_factor": 0.0,
        "war_risk_pct": 1.8,
        "conflict_note": "Crosses Strait of Hormuz (Elevated Risk); empty ballast return",
        "operators": ["FRO", "DHT", "NAT", "INSW"],
        "goods_traded": [
            {"cargo": "Heavy & Medium Crude Oil", "share": 78},
            {"cargo": "Condensate & Naphtha", "share": 14},
            {"cargo": "Fuel Oil Blendstock", "share": 8},
        ],
        "return_cargo": "Ballast return voyage (empty tanks back to Persian Gulf)",
        "lats": [26.64, 26.20, 24.80, 14.50, 6.00, 1.26],
        "lons": [50.16, 56.20, 60.50, 74.00, 91.50, 103.82],
    },
    {
        "id": "SHARTM_CAPE",
        "name": "Shanghai → Rotterdam (Cape Reroute)",
        "origin": "Shanghai (China)",
        "destination": "Rotterdam (Netherlands)",
        "segment": "Container",
        "vessel_class": "ULCV Container (18,000 TEU)",
        "unit": "TEU",
        "capacity": 18000.0,
        "distance_nm": 13850,
        "transit_days": 34.0,
        "port_days": 4.0,
        "default_rate": 2450.0,
        "default_bunker_price": 570.0,
        "bunker_tons_per_day": 135.0,
        "port_canal_fees": 780_000.0,
        "default_opex_day": 68_000.0,
        "default_utilization": 89.0,
        "backhaul_rate_factor": 0.38,
        "backhaul_util_factor": 0.58,
        "war_risk_pct": 0.0,
        "conflict_note": "Rerouted around Cape of Good Hope (+10 days vs Suez) to avoid Red Sea",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "ZIM"],
        "goods_traded": [
            {"cargo": "Consumer Electronics & EVs", "share": 30},
            {"cargo": "Apparel, Footwear & Retail", "share": 24},
            {"cargo": "Solar Panels & Industrial Gear", "share": 20},
            {"cargo": "Furniture & Home Goods", "share": 14},
            {"cargo": "Chemicals & Toys", "share": 12},
        ],
        "return_cargo": "European machinery, autos, wine/spirits, pharma & waste paper",
        "lats": [31.23, 18.0, 1.26, 6.2, -12.0, -34.6, -10.0, 18.0, 42.0, 51.92],
        "lons": [121.49, 114.0, 103.82, 95.0, 66.0, 18.5, -4.0, -18.5, -10.5, 4.48],
    },
    {
        "id": "SHALAX",
        "name": "Shanghai → Los Angeles",
        "origin": "Shanghai (China)",
        "destination": "Los Angeles (USA)",
        "segment": "Container",
        "vessel_class": "Neo-Panamax Container (14,000 TEU)",
        "unit": "TEU",
        "capacity": 14000.0,
        "distance_nm": 5700,
        "transit_days": 15.0,
        "port_days": 3.5,
        "default_rate": 2950.0,
        "default_bunker_price": 580.0,
        "bunker_tons_per_day": 110.0,
        "port_canal_fees": 620_000.0,
        "default_opex_day": 58_000.0,
        "default_utilization": 88.0,
        "backhaul_rate_factor": 0.30,
        "backhaul_util_factor": 0.50,
        "war_risk_pct": 0.0,
        "conflict_note": "Open Trans-Pacific lane (no active conflict zone)",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "ZIM", "MATX", "DAC"],
        "goods_traded": [
            {"cargo": "E-commerce & Apparel", "share": 28},
            {"cargo": "Consumer Electronics", "share": 26},
            {"cargo": "Furniture & Household Goods", "share": 20},
            {"cargo": "Auto Parts & Tires", "share": 14},
            {"cargo": "Industrial Equipment", "share": 12},
        ],
        "return_cargo": "Agricultural exports, scrap metal, plastics & US industrial goods",
        "lats": [31.23, 36.0, 41.0, 40.5, 36.5, 33.74],
        "lons": [121.49, 145.0, 175.0, -155.0, -132.0, -118.27],
    },
    {
        "id": "TUBTAO",
        "name": "Tubarao → Qingdao",
        "origin": "Tubarao (Brazil)",
        "destination": "Qingdao (China)",
        "segment": "Dry Bulk",
        "vessel_class": "Capesize Bulker (180,000 mt)",
        "unit": "mt",
        "capacity": 180_000.0,
        "distance_nm": 11400,
        "transit_days": 38.0,
        "port_days": 4.0,
        "default_rate": 24.50,
        "default_bunker_price": 565.0,
        "bunker_tons_per_day": 48.0,
        "port_canal_fees": 260_000.0,
        "default_opex_day": 25_000.0,
        "default_utilization": 96.0,
        "backhaul_rate_factor": 0.0,
        "backhaul_util_factor": 0.0,
        "war_risk_pct": 0.2,
        "conflict_note": "South Atlantic & Indian Ocean via Cape of Good Hope; ballast return",
        "operators": ["SBLK", "GOGL", "GNK", "NMM"],
        "goods_traded": [
            {"cargo": "Iron Ore Fines (62% Fe)", "share": 82},
            {"cargo": "Iron Ore Pellets", "share": 18},
        ],
        "return_cargo": "Ballast return voyage to Brazil",
        "lats": [-20.29, -28.0, -35.2, -16.0, 5.5, 1.26, 18.0, 36.07],
        "lons": [-40.24, -18.0, 18.5, 68.0, 95.5, 103.82, 114.5, 120.38],
    },
    {
        "id": "SBPRTM",
        "name": "Sabine Pass → Rotterdam",
        "origin": "Sabine Pass (USA)",
        "destination": "Rotterdam (Netherlands)",
        "segment": "LNG / LPG",
        "vessel_class": "LNG Carrier (174,000 cbm)",
        "unit": "cbm",
        "capacity": 174_000.0,
        "distance_nm": 5100,
        "transit_days": 14.5,
        "port_days": 2.5,
        "default_rate": 16.20,
        "default_bunker_price": 590.0,
        "bunker_tons_per_day": 55.0,
        "port_canal_fees": 310_000.0,
        "default_opex_day": 72_000.0,
        "default_utilization": 95.0,
        "backhaul_rate_factor": 0.0,
        "backhaul_util_factor": 0.0,
        "war_risk_pct": 0.0,
        "conflict_note": "Open Trans-Atlantic LNG corridor; empty ballast return",
        "operators": ["FLNG", "GLNG", "LPG"],
        "goods_traded": [{"cargo": "Liquefied Natural Gas (LNG)", "share": 100}],
        "return_cargo": "Ballast return voyage to US Gulf Coast",
        "lats": [29.73, 27.5, 34.0, 44.0, 50.0, 51.92],
        "lons": [-93.87, -81.0, -64.0, -38.0, -10.0, 4.48],
    },
    {
        "id": "HOURTM",
        "name": "Houston → Rotterdam",
        "origin": "Houston (USA)",
        "destination": "Rotterdam (Netherlands)",
        "segment": "Tankers",
        "vessel_class": "MR Product Tanker (320,000 bbl)",
        "unit": "bbl",
        "capacity": 320_000.0,
        "distance_nm": 5050,
        "transit_days": 16.0,
        "port_days": 2.5,
        "default_rate": 3.45,
        "default_bunker_price": 585.0,
        "bunker_tons_per_day": 28.0,
        "port_canal_fees": 145_000.0,
        "default_opex_day": 24_000.0,
        "default_utilization": 92.0,
        "backhaul_rate_factor": 0.65,
        "backhaul_util_factor": 0.70,
        "war_risk_pct": 0.0,
        "conflict_note": "Open Atlantic refined product lane",
        "operators": ["STNG", "TNK", "INSW"],
        "goods_traded": [
            {"cargo": "Ultra-Low Sulfur Diesel", "share": 48},
            {"cargo": "Jet Fuel / Kerosene", "share": 26},
            {"cargo": "Gasoline & Blendstocks", "share": 18},
            {"cargo": "Biofuels / Chemicals", "share": 8},
        ],
        "return_cargo": "Gasoline & clean petroleum products backhaul (westbound)",
        "lats": [29.73, 28.5, 35.5, 45.5, 50.5, 51.92],
        "lons": [-95.27, -82.0, -62.0, -34.0, -9.0, 4.48],
    },
    {
        "id": "SINRTM",
        "name": "Singapore → Rotterdam (Suez)",
        "origin": "Singapore",
        "destination": "Rotterdam (Netherlands)",
        "segment": "Container",
        "vessel_class": "Post-Panamax (12,500 TEU)",
        "unit": "TEU",
        "capacity": 12500.0,
        "distance_nm": 8300,
        "transit_days": 23.0,
        "port_days": 3.5,
        "default_rate": 2150.0,
        "default_bunker_price": 570.0,
        "bunker_tons_per_day": 98.0,
        "port_canal_fees": 940_000.0,
        "default_opex_day": 52_000.0,
        "default_utilization": 86.0,
        "backhaul_rate_factor": 0.40,
        "backhaul_util_factor": 0.55,
        "war_risk_pct": 4.2,
        "conflict_note": "Transits Red Sea & Bab el-Mandeb (Critical Risk)",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "ZIM"],
        "goods_traded": [
            {"cargo": "Semiconductors & Electronics", "share": 32},
            {"cargo": "Pharmaceuticals & Chemicals", "share": 24},
            {"cargo": "Garments & Consumer Goods", "share": 24},
            {"cargo": "Refined Palm Oil & Food", "share": 20},
        ],
        "return_cargo": "Machinery, packaged foods, auto parts & luxury goods",
        "lats": [1.26, 6.94, 12.50, 12.80, 22.0, 30.00, 35.5, 36.2, 46.0, 51.92],
        "lons": [103.82, 79.84, 52.00, 43.30, 38.0, 32.55, 18.0, -5.5, -9.0, 4.48],
    },
    {
        "id": "PUSSAV",
        "name": "Busan → Savannah (Panama)",
        "origin": "Busan (South Korea)",
        "destination": "Savannah (USA)",
        "segment": "Container",
        "vessel_class": "Neo-Panamax (11,000 TEU)",
        "unit": "TEU",
        "capacity": 11000.0,
        "distance_nm": 10300,
        "transit_days": 26.0,
        "port_days": 3.5,
        "default_rate": 3250.0,
        "default_bunker_price": 580.0,
        "bunker_tons_per_day": 95.0,
        "port_canal_fees": 890_000.0,
        "default_opex_day": 50_000.0,
        "default_utilization": 87.0,
        "backhaul_rate_factor": 0.35,
        "backhaul_util_factor": 0.52,
        "war_risk_pct": 0.0,
        "conflict_note": "Panama Canal capacity watch (no military conflict)",
        "operators": ["MAERSK-B.CO", "HLAG.DE", "ZIM", "DAC"],
        "goods_traded": [
            {"cargo": "Auto Parts & EV Batteries", "share": 34},
            {"cargo": "Electronics & Appliances", "share": 28},
            {"cargo": "Apparel & Footwear", "share": 20},
            {"cargo": "Machinery & Steel Products", "share": 18},
        ],
        "return_cargo": "Cotton, forest products, poultry & chemicals",
        "lats": [35.10, 30.0, 20.0, 9.08, 19.5, 32.13],
        "lons": [129.04, 165.0, -135.0, -79.68, -74.5, -81.14],
    },
]


def get_vessel_positions() -> dict[str, Any]:
    """Return reference fleet, ports, conflict zones, attacks, and routes."""
    return {
        "mode": "reference",
        "reference_date": REFERENCE_DATE,
        "vessels": list(REFERENCE_VESSELS),
        "ports": list(MAJOR_PORTS),
        "conflict_zones": list(CONFLICT_ZONES),
        "attacks": list(SHIPPING_ATTACKS),
        "routes": list(SHIPPING_ROUTES),
    }


def interpolate_route_points(route: dict[str, Any], n_per_leg: int = 8) -> tuple[list[float | None], list[float | None]]:
    """Interpolate smooth polyline points, splitting antimeridian crossings cleanly at ±180°."""
    lats, lons = route["lats"], route["lons"]
    out_lat: list[float | None] = []
    out_lon: list[float | None] = []
    for i in range(len(lats) - 1):
        lat0, lat1 = float(lats[i]), float(lats[i + 1])
        lon0, lon1 = float(lons[i]), float(lons[i + 1])
        if abs(lon1 - lon0) > 180.0:
            # Interpolate to ±180° edge on both sides so there is no gap across the dateline.
            if lon0 > 0 and lon1 < 0:
                dlon_east = 180.0 - lon0
                dlon_west = lon1 + 180.0
                frac = dlon_east / (dlon_east + dlon_west) if (dlon_east + dlon_west) else 0.5
                lat_mid = lat0 + frac * (lat1 - lat0)
                out_lat.extend([lat0, lat_mid, None, lat_mid])
                out_lon.extend([lon0, 180.0, None, -180.0])
            else:
                dlon_west = lon0 + 180.0
                dlon_east = 180.0 - lon1
                frac = dlon_west / (dlon_west + dlon_east) if (dlon_west + dlon_east) else 0.5
                lat_mid = lat0 + frac * (lat1 - lat0)
                out_lat.extend([lat0, lat_mid, None, lat_mid])
                out_lon.extend([lon0, -180.0, None, 180.0])
            continue
        seg_lat = np.linspace(lat0, lat1, n_per_leg, endpoint=False)
        seg_lon = np.linspace(lon0, lon1, n_per_leg, endpoint=False)
        out_lat.extend(seg_lat.tolist())
        out_lon.extend(seg_lon.tolist())
    out_lat.append(float(lats[-1]))
    out_lon.append(float(lons[-1]))
    return out_lat, out_lon


def route_midpoint(route: dict[str, Any]) -> tuple[float, float]:
    """Return a clickable midpoint (lat, lon) on the route."""
    lats, lons = route["lats"], route["lons"]
    mid = len(lats) // 2
    if len(lats) % 2 == 0:
        if abs(lons[mid] - lons[mid - 1]) > 180:
            return float(lats[mid - 1]), float(lons[mid - 1])
        return float((lats[mid - 1] + lats[mid]) / 2.0), float((lons[mid - 1] + lons[mid]) / 2.0)
    return float(lats[mid]), float(lons[mid])


def calculate_route_economics(
    route: dict[str, Any],
    freight_rate: float | None = None,
    bunker_price: float | None = None,
    utilization_pct: float | None = None,
    opex_per_day: float | None = None,
    war_risk_pct: float | None = None,
) -> dict[str, float]:
    """Compute headhaul + round-trip (including ballast/backhaul leg costs) route economics."""
    rate = float(route["default_rate"] if freight_rate is None else freight_rate)
    b_price = float(route["default_bunker_price"] if bunker_price is None else bunker_price)
    util = float(route["default_utilization"] if utilization_pct is None else utilization_pct) / 100.0
    opex_d = float(route["default_opex_day"] if opex_per_day is None else opex_per_day)
    wr_pct = float(route["war_risk_pct"] if war_risk_pct is None else war_risk_pct) / 100.0

    bh_rate_f = float(route.get("backhaul_rate_factor", 0.0))
    bh_util_f = float(route.get("backhaul_util_factor", 0.0))

    cargo_units = float(route["capacity"]) * util
    voyage_revenue = cargo_units * rate
    backhaul_revenue = float(route["capacity"]) * min(1.0, util * bh_util_f) * (rate * bh_rate_f)

    transit_days = float(route["transit_days"])
    port_days = float(route["port_days"])
    total_days = transit_days + port_days

    bunker_tons = transit_days * float(route["bunker_tons_per_day"]) + port_days * (float(route["bunker_tons_per_day"]) * 0.15)
    bunker_cost = bunker_tons * b_price
    port_canal_cost = float(route["port_canal_fees"])
    opex_cost = total_days * opex_d
    war_risk_cost = voyage_revenue * wr_pct

    total_cost = bunker_cost + port_canal_cost + opex_cost + war_risk_cost
    voyage_profit = voyage_revenue - total_cost
    margin_pct = (voyage_profit / voyage_revenue * 100.0) if voyage_revenue > 0 else 0.0

    # Round-trip includes both headhaul + return leg (ballast burns ~80% of laden fuel).
    round_trip_days = max(total_days * 2.0, 1.0)
    return_bunker_factor = 0.80 if bh_util_f == 0.0 else 0.92
    rt_revenue = voyage_revenue + backhaul_revenue
    rt_bunker_cost = bunker_cost * (1.0 + return_bunker_factor)
    rt_port_cost = port_canal_cost * (1.45 if bh_util_f == 0.0 else 1.85)
    rt_opex_cost = opex_cost * 2.0
    rt_war_risk = war_risk_cost * (1.0 + (0.6 if bh_util_f == 0.0 else 1.0))
    rt_total_cost = rt_bunker_cost + rt_port_cost + rt_opex_cost + rt_war_risk
    rt_profit = rt_revenue - rt_total_cost

    tce_per_day = (rt_revenue - rt_bunker_cost - rt_port_cost - rt_war_risk) / round_trip_days
    annual_sailings = 350.0 / round_trip_days
    annual_revenue = rt_revenue * annual_sailings
    annual_profit = rt_profit * annual_sailings

    return {
        "cargo_units": cargo_units,
        "bunker_tons": bunker_tons,
        "total_days": total_days,
        "round_trip_days": round_trip_days,
        "voyage_revenue": voyage_revenue,
        "backhaul_revenue": backhaul_revenue,
        "bunker_cost": bunker_cost,
        "port_canal_cost": port_canal_cost,
        "opex_cost": opex_cost,
        "war_risk_cost": war_risk_cost,
        "total_cost": total_cost,
        "voyage_profit": voyage_profit,
        "rt_profit": rt_profit,
        "margin_pct": margin_pct,
        "tce_per_day": tce_per_day,
        "annual_sailings": annual_sailings,
        "annual_revenue": annual_revenue,
        "annual_profit": annual_profit,
    }


def route_profit_sensitivity(
    route: dict[str, Any],
    base_rate: float,
    base_bunker: float,
    utilization_pct: float,
    opex_per_day: float,
    war_risk_pct: float | None = None,
) -> pd.DataFrame:
    """5x5 matrix of Headhaul Voyage Profit ($K) across Freight Rate (rows) x Bunker Price (cols)."""
    rate_mults = (0.75, 0.88, 1.00, 1.12, 1.25)
    bunker_mults = (0.75, 0.88, 1.00, 1.12, 1.25)
    rates = [base_rate * m for m in rate_mults]
    bunkers = [base_bunker * m for m in bunker_mults]

    grid = []
    for r in rates:
        row = []
        for b in bunkers:
            econ = calculate_route_economics(
                route,
                freight_rate=r,
                bunker_price=b,
                utilization_pct=utilization_pct,
                opex_per_day=opex_per_day,
                war_risk_pct=war_risk_pct,
            )
            row.append(round(econ["voyage_profit"] / 1000.0, 1))
        grid.append(row)

    fmt_r = (lambda v: f"${v:,.2f}") if base_rate < 10 else (lambda v: f"${v:,.0f}")
    return pd.DataFrame(
        grid,
        index=[fmt_r(r) for r in rates],
        columns=[f"${b:,.0f}/t" for b in bunkers],
    )


def fetch_shipping_news(limit: int = 40, rss_timeout: float = 4.0) -> dict[str, Any]:
    """Aggregate parallel maritime RSS feeds + timestamped shipping-ticker yfinance news."""
    raw_items: list[dict[str, Any]] = []
    misses: list[str] = []

    with ThreadPoolExecutor(max_workers=min(4, len(MARITIME_RSS_FEEDS))) as pool:
        futs = {
            pool.submit(fetch_rss_feed, feed["url"], feed["source"], "Shipping", rss_timeout, 10): feed["source"]
            for feed in MARITIME_RSS_FEEDS
        }
        for fut in as_completed(futs):
            src = futs[fut]
            try:
                items = fut.result()
            except Exception:
                items = []
            if not items:
                misses.append(src)
            for it in items:
                it["topic"] = "Shipping"
            raw_items.extend(items)

    for sym in ("ZIM", "MAERSK-B.CO", "FRO", "STNG", "SBLK", "MATX", "FLNG", "BDRY"):
        try:
            yf_items = fetch_news(sym, limit=4)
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
                    "topic": "Shipping",
                    "sentiment": sent,
                    "sentiment_score": score,
                }
            )

    ranked = dedupe_and_rank_news(raw_items, max_items=limit)
    ranked["feed_misses"] = misses
    return ranked
