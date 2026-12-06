# -*- coding: utf-8 -*-
"""
Prediction Market (Polymarket) & On-Demand Social Intelligence (Reddit / TikTok) Fetcher.

Two-tier architecture designed for Daily Stock Analysis:
- Layer A (Default ON, 0 credits, ~2-3s):
    Direct read-only queries to Polymarket Gamma API (`gamma-api.polymarket.com/public-search`)
    with strict entity-boundary filtering, percentage-only odds & delta extraction,
    and automatic macro benchmark fallback when a stock (e.g. A-share) has no direct market.
- Layer B (On-Demand ONLY, triggered via `--social reddit,tiktok`):
    Subprocess bridge to the locally installed `last30days` engine (`--emit=json`)
    using ScrapeCreators / keyless sources without touching credits during normal runs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
PROXY_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "pm_proxies.yaml"

GAMMA_SEARCH_URL = "https://gamma-api.polymarket.com/public-search"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}

# Curated entity alias & social targeting map for high-frequency stocks.
# Prevents short-ticker collisions (e.g., MU vs Manchester United) and improves
# Polymarket recall for founder/CEO & flagship-product prediction markets.
STOCK_ENTITY_MAP: Dict[str, Dict[str, Any]] = {
    "NVDA": {
        "primary": "Nvidia",
        "aliases": ["NVIDIA", "NVDA"],
        "related": ["Jensen Huang", "Vera Rubin"],
        "subreddits": ["NvidiaStock", "NVDA_Stock_Talk", "nvidia", "stocks", "semiconductors"],
        "hashtags": ["nvda", "nvidia", "nvidiastock"],
    },
    "AAPL": {
        "primary": "Apple",
        "aliases": ["Apple", "AAPL"],
        "related": ["Tim Cook", "iPhone"],
        "subreddits": ["AAPL", "apple", "stocks", "investing"],
        "hashtags": ["aapl", "apple", "applestock"],
    },
    "TSLA": {
        "primary": "Tesla",
        "aliases": ["Tesla", "TSLA"],
        "related": ["Elon Musk", "Robotaxi"],
        "subreddits": ["teslainvestorsclub", "TSLA", "tesla", "stocks", "wallstreetbets"],
        "hashtags": ["tsla", "tesla", "teslastock"],
    },
    "MSFT": {
        "primary": "Microsoft",
        "aliases": ["Microsoft", "MSFT"],
        "related": ["Satya Nadella", "Copilot"],
        "subreddits": ["microsoft", "stocks", "investing"],
        "hashtags": ["msft", "microsoft", "msftstock"],
    },
    "GOOGL": {
        "primary": "Google",
        "aliases": ["Google", "Alphabet", "GOOGL"],
        "related": ["Sundar Pichai", "Gemini"],
        "subreddits": ["google", "stocks", "investing"],
        "hashtags": ["googl", "google", "alphabet"],
    },
    "GOOG": {
        "primary": "Google",
        "aliases": ["Google", "Alphabet", "GOOG"],
        "related": ["Sundar Pichai", "Gemini"],
        "subreddits": ["google", "stocks", "investing"],
        "hashtags": ["goog", "google", "alphabet"],
    },
    "AMZN": {
        "primary": "Amazon",
        "aliases": ["Amazon", "AMZN"],
        "related": ["AWS", "Andy Jassy"],
        "subreddits": ["amazon", "stocks", "investing"],
        "hashtags": ["amzn", "amazon", "amazonstock"],
    },
    "META": {
        "primary": "Meta",
        "aliases": ["Meta", "META"],
        "related": ["Mark Zuckerberg"],
        "subreddits": ["stocks", "investing", "wallstreetbets"],
        "hashtags": ["meta", "metastock", "zuckerberg"],
    },
    "AMD": {
        "primary": "AMD",
        "aliases": ["AMD", "Advanced Micro Devices"],
        "related": ["Lisa Su"],
        "subreddits": ["AMD_Stock", "Amd", "semiconductors", "stocks"],
        "hashtags": ["amd", "amdstock"],
    },
    "AVGO": {
        "primary": "Broadcom",
        "aliases": ["Broadcom", "AVGO"],
        "related": ["Hock Tan"],
        "subreddits": ["semiconductors", "stocks", "investing"],
        "hashtags": ["avgo", "broadcom"],
    },
    "MU": {
        # Note: deliberately omit bare "MU" from loose matching to avoid Manchester United collisions
        "primary": "Micron",
        "aliases": ["Micron", "Micron Technology"],
        "related": ["HBM"],
        "subreddits": ["semiconductors", "stocks", "investing", "wallstreetbets"],
        "hashtags": ["micron", "mustock", "semiconductors"],
    },
    "INTC": {
        "primary": "Intel",
        "aliases": ["Intel", "INTC"],
        "related": [],
        "subreddits": ["intelstock", "intel", "semiconductors", "stocks"],
        "hashtags": ["intc", "intel", "intelstock"],
    },
    "TSM": {
        "primary": "TSMC",
        "aliases": ["TSMC", "Taiwan Semiconductor"],
        "related": [],
        "subreddits": ["semiconductors", "stocks", "investing"],
        "hashtags": ["tsmc", "tsm", "semiconductors"],
    },
    "2330.TW": {
        "primary": "TSMC",
        "aliases": ["TSMC", "Taiwan Semiconductor"],
        "related": [],
        "subreddits": ["semiconductors", "stocks", "investing"],
        "hashtags": ["tsmc", "semiconductors"],
    },
    "ORCL": {
        "primary": "Oracle",
        "aliases": ["Oracle", "ORCL"],
        "related": ["Larry Ellison"],
        "subreddits": ["stocks", "investing"],
        "hashtags": ["orcl", "oracle"],
    },
    "PLTR": {
        "primary": "Palantir",
        "aliases": ["Palantir", "PLTR"],
        "related": ["Alex Karp"],
        "subreddits": ["PLTR", "palantir", "stocks", "wallstreetbets"],
        "hashtags": ["pltr", "palantir"],
    },
    "NFLX": {
        "primary": "Netflix",
        "aliases": ["Netflix", "NFLX"],
        "related": [],
        "subreddits": ["stocks", "investing"],
        "hashtags": ["nflx", "netflix"],
    },
    "COIN": {
        "primary": "Coinbase",
        "aliases": ["Coinbase", "COIN"],
        "related": ["Bitcoin"],
        "subreddits": ["CoinBase", "CryptoCurrency", "stocks"],
        "hashtags": ["coinbase", "bitcoin", "crypto"],
    },
    "MSTR": {
        "primary": "MicroStrategy",
        "aliases": ["MicroStrategy", "MSTR"],
        "related": ["Bitcoin", "Michael Saylor"],
        "subreddits": ["MSTR", "Bitcoin", "wallstreetbets"],
        "hashtags": ["mstr", "microstrategy", "bitcoin"],
    },
    "BABA": {
        "primary": "Alibaba",
        "aliases": ["Alibaba", "BABA"],
        "related": [],
        "subreddits": ["baba", "ChinaStocks", "stocks"],
        "hashtags": ["baba", "alibaba"],
    },
    "HK09988": {
        "primary": "Alibaba",
        "aliases": ["Alibaba", "BABA"],
        "related": [],
        "subreddits": ["baba", "ChinaStocks", "stocks"],
        "hashtags": ["baba", "alibaba"],
    },
    "HK00700": {
        "primary": "Tencent",
        "aliases": ["Tencent"],
        "related": [],
        "subreddits": ["ChinaStocks", "stocks", "investing"],
        "hashtags": ["tencent"],
    },
    "HK01810": {
        "primary": "Xiaomi",
        "aliases": ["Xiaomi"],
        "related": [],
        "subreddits": ["Xiaomi", "ChinaStocks", "stocks"],
        "hashtags": ["xiaomi"],
    },
    "HK01211": {
        "primary": "BYD",
        "aliases": ["BYD"],
        "related": [],
        "subreddits": ["ChinaStocks", "electricvehicles", "stocks"],
        "hashtags": ["byd", "ev"],
    },
}

_CORP_SUFFIX_RE = re.compile(
    r"\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|holdings?|group|co\.?|company|n\.v\.?|s\.a\.?|class\s+[a-z])\b",
    re.IGNORECASE,
)

# Macro fallback queries when a stock (e.g. A-share / small-cap) has no direct Polymarket event
MACRO_FALLBACK_QUERIES: Dict[str, List[Tuple[str, str]]] = {
    "cn": [
        ("Fed decision", "美联储利率"),
        ("China", "中美宏观/地缘"),
        ("recession", "美国衰退预期"),
    ],
    "hk": [
        ("Fed decision", "美联储利率"),
        ("China", "中美宏观/地缘"),
        ("recession", "美国衰退预期"),
    ],
    "us": [
        ("Fed decision", "美联储利率"),
        ("recession", "美国衰退预期"),
        ("S&P 500", "美股大盘预期"),
    ],
    "default": [
        ("Fed decision", "美联储利率"),
        ("recession", "美国衰退预期"),
    ],
}

# Personal-gossip keywords downweighted relative to corporate/financial markets
_GOSSIP_KEYWORDS = ("divorce", "affair", "affairs", "married", "dating", "wife", "husband", "searched person")

# Financial / corporate governance keywords boosted for stock analysis relevance
_FINANCE_BOOST_KEYWORDS = (
    "market cap", "largest company", "stock", "price", "earnings", "revenue",
    "gross margin", "credit", "downgrade", "ceo", "board", "congress", "testif",
    "below", "above", "close", "chip", "rubin", "blackwell", "deliver", "split", "ipo",
)

# Keywords that indicate a risk/downside prediction market for automated alerting
_RISK_KEYWORDS = (
    "resign", "removal", "removed", "fired", "ousted", "out as",
    "downgrade", "default", "bankrupt", "indict", "sued", "lawsuit",
    "ban", "banned", "sanction", "tariff", "recession", "crash",
    "below", "under", "less than", "<$", "miss", "cut",
)

_PRICE_LADDER_KEYWORDS = (
    "what will", "hit", "close above", "close below", "finish above",
    "market cap", "above $", "below $", "under $", "over $",
)


def load_pm_proxy_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load supply-chain and asset proxy mappings from config/pm_proxies.yaml."""
    path = Path(config_path) if config_path else PROXY_CONFIG_PATH
    if not path.exists():
        return {"stock_proxies": {}, "industry_rules": []}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return {"stock_proxies": {}, "industry_rules": []}
        return {
            "stock_proxies": data.get("stock_proxies") or {},
            "industry_rules": data.get("industry_rules") or [],
        }
    except Exception as exc:
        logger.warning("Failed to load pm_proxies.yaml: %s", exc)
        return {"stock_proxies": {}, "industry_rules": []}


def _keyword_matches(text_lower: str, keyword: str) -> bool:
    kw = (keyword or "").strip().lower()
    if not kw:
        return False
    if re.fullmatch(r"[a-z0-9 _-]+", kw):
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", text_lower))
    return kw in text_lower


def resolve_supply_chain_proxies(
    code: str,
    stock_name: str,
    market: str,
    realtime: Optional[Dict[str, Any]] = None,
    config_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolve Polymarket supply-chain / commodity / crypto proxy configuration for a stock.
    Priority: explicit stock_proxies[canonical_code] -> industry_rules keyword match.
    """
    cfg = load_pm_proxy_config(config_path)
    stock_proxies = cfg.get("stock_proxies") or {}
    key = (code or "").upper().strip()
    candidates = [key]
    m_cn = re.match(r"^(?:SH|SZ|BJ)(\d{6})$", key)
    if m_cn:
        candidates.append(m_cn.group(1))

    for cand in candidates:
        spec = stock_proxies.get(cand)
        if isinstance(spec, dict) and spec.get("proxies"):
            return {
                "source": "stock_map",
                "theme": str(spec.get("theme") or "产业链代理"),
                "mode": str(spec.get("mode") or "fallback").lower(),
                "proxies": list(spec.get("proxies") or []),
            }

    rt = realtime or {}
    search_blob = " ".join(
        str(x) for x in (stock_name, rt.get("industry"), rt.get("sector")) if x
    ).lower()
    if not search_blob.strip():
        return None

    for rule in cfg.get("industry_rules") or []:
        if not isinstance(rule, dict) or not rule.get("proxies"):
            continue
        kws = rule.get("keywords") or []
        if any(_keyword_matches(search_blob, str(kw)) for kw in kws):
            return {
                "source": f"industry_rule:{rule.get('id', 'auto')}",
                "theme": str(rule.get("theme") or "行业代理"),
                "mode": str(rule.get("mode") or "fallback").lower(),
                "proxies": list(rule.get("proxies") or []),
            }
    return None


def _clean_company_name(name: str) -> str:
    cleaned = _CORP_SUFFIX_RE.sub("", name or "")
    cleaned = re.sub(r"[,.()/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def resolve_entity_queries(
    code: str,
    stock_name: str,
    market: str,
    extra_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Resolve Polymarket search queries, strict matching aliases, and optional social targeting
    from a canonical stock code and stock name.
    """
    key = (code or "").upper().strip()
    preset = STOCK_ENTITY_MAP.get(key)

    if preset:
        primary = preset["primary"]
        aliases = list(preset["aliases"])
        related = list(preset.get("related") or [])
        subreddits = list(preset.get("subreddits") or ["stocks", "investing"])
        hashtags = list(preset.get("hashtags") or [])
    else:
        cleaned = _clean_company_name(stock_name)
        is_ascii_name = bool(cleaned and re.search(r"[A-Za-z]{3,}", cleaned))
        primary = cleaned if is_ascii_name else key
        aliases = []
        if is_ascii_name:
            aliases.append(cleaned)
            first_word = cleaned.split()[0]
            if len(first_word) >= 4 and first_word not in aliases:
                aliases.append(first_word)
        # Only use bare ticker as a match alias if it's >= 3 Latin letters (avoids MU/F/T noise)
        if re.fullmatch(r"[A-Z]{3,5}", key) and key not in aliases:
            aliases.append(key)
        related = []
        subreddits = ["stocks", "investing", "wallstreetbets"]
        hashtags = [key.lower()] if re.fullmatch(r"[A-Z]{2,5}", key) else []

    custom = [k.strip() for k in (extra_keywords or []) if k and k.strip()]
    for kw in custom:
        if kw not in related and kw not in aliases:
            related.append(kw)

    search_terms: List[str] = []
    if primary and re.search(r"[A-Za-z]{2,}", primary):
        search_terms.append(primary)
    for rel in related[:2]:
        if rel not in search_terms:
            search_terms.append(rel)

    return {
        "code": key,
        "market": market,
        "primary": primary,
        "aliases": aliases,
        "related": related,
        "search_terms": search_terms,
        "subreddits": subreddits,
        "hashtags": hashtags,
    }


def _parse_json_list(val: Any) -> List[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if num == num else None
    except (TypeError, ValueError):
        return None


def _matches_any_term(text: str, terms: List[str]) -> bool:
    if not text or not terms:
        return False
    for term in terms:
        t = term.strip()
        if not t:
            continue
        # Whole-word boundary check prevents "MU" matching "much" or "AMD" matching "framed"
        pattern = r"(?<!\w)" + re.escape(t) + r"(?!\w)"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False


def _gamma_public_search(query: str, limit: int = 12, timeout: int = 10) -> List[Dict[str, Any]]:
    """Query Polymarket Gamma public-search API with lightweight 429 retry."""
    for attempt in range(3):
        try:
            resp = requests.get(
                GAMMA_SEARCH_URL,
                params={"q": query, "limit_per_type": limit},
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if resp.status_code == 429:
                time.sleep(0.8 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            return payload.get("events") or []
        except requests.RequestException as exc:
            if attempt == 2:
                logger.warning("Polymarket search failed for '%s': %s", query, exc)
                return []
            time.sleep(0.5 * (attempt + 1))
    return []


def _extract_event_card(
    event: Dict[str, Any],
    scope: str = "stock",
    macro_tag: Optional[str] = None,
    match_terms: Optional[List[str]] = None,
    proxy_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Convert a raw Gamma API event into a clean, percentage-focused summary card.
    Retains top-3 display `outcomes` plus un-truncated `all_outcomes` & market quality fields.
    Returns None if the event is closed or has no live priced outcomes.
    """
    if event.get("closed"):
        return None
    title = str(event.get("title") or "").strip()
    slug = str(event.get("slug") or "").strip()
    if not title or not slug:
        return None

    raw_markets = event.get("markets") or []
    if not raw_markets:
        return None

    now_utc = datetime.now(timezone.utc)
    candidate_outcomes: List[Dict[str, Any]] = []

    for m in raw_markets:
        if m.get("closed") or m.get("active") is False:
            continue
        outcomes = _parse_json_list(m.get("outcomes"))
        prices = _parse_json_list(m.get("outcomePrices"))
        if not outcomes or not prices or len(outcomes) != len(prices):
            continue

        # Binary Yes/No sub-market inside a multi-market event (standard Polymarket pattern)
        yes_idx = None
        for idx, o in enumerate(outcomes):
            if str(o).strip().lower() == "yes":
                yes_idx = idx
                break

        d1 = _safe_float(m.get("oneDayPriceChange"))
        d7 = _safe_float(m.get("oneWeekPriceChange"))
        d30 = _safe_float(m.get("oneMonthPriceChange"))
        liq = _safe_float(m.get("liquidityNum"))
        if liq is None:
            liq = _safe_float(m.get("liquidity"))
        vol24 = _safe_float(m.get("volume24hr"))
        vol_num = _safe_float(m.get("volumeNum"))
        if vol_num is None:
            vol_num = _safe_float(m.get("volume"))
        vol = vol_num or 0.0
        best_bid = _safe_float(m.get("bestBid"))
        best_ask = _safe_float(m.get("bestAsk"))
        spread = _safe_float(m.get("spread"))
        if spread is None and best_bid is not None and best_ask is not None and best_ask >= best_bid:
            spread = round(best_ask - best_bid, 4)
        end_raw = str(m.get("endDate") or event.get("endDate") or "")[:10]

        if yes_idx is not None:
            prob = _safe_float(prices[yes_idx])
            if prob is None:
                continue
            label = str(m.get("groupItemTitle") or m.get("question") or title).strip()
            candidate_outcomes.append({
                "label": label,
                "outcome": "Yes",
                "question": str(m.get("question") or title).strip(),
                "prob_pct": round(prob * 100.0, 1),
                "delta_1d_pts": round(d1 * 100.0, 1) if d1 is not None else None,
                "delta_1w_pts": round(d7 * 100.0, 1) if d7 is not None else None,
                "delta_1m_pts": round(d30 * 100.0, 1) if d30 is not None else None,
                "end_date": end_raw,
                "liquidity": round(liq, 2) if liq is not None else None,
                "volume_24h": round(vol24, 2) if vol24 is not None else None,
                "volume": round(vol_num, 2) if vol_num is not None else None,
                "spread": round(spread, 4) if spread is not None else None,
                "best_bid": round(best_bid, 4) if best_bid is not None else None,
                "best_ask": round(best_ask, 4) if best_ask is not None else None,
                "_vol": vol,
            })
        else:
            # Non-binary market: take the leading outcome
            best_i = max(range(len(prices)), key=lambda i: _safe_float(prices[i]) or -1.0)
            prob = _safe_float(prices[best_i])
            if prob is None:
                continue
            candidate_outcomes.append({
                "label": str(outcomes[best_i]).strip(),
                "outcome": str(outcomes[best_i]).strip(),
                "question": str(m.get("question") or title).strip(),
                "prob_pct": round(prob * 100.0, 1),
                "delta_1d_pts": round(d1 * 100.0, 1) if d1 is not None else None,
                "delta_1w_pts": round(d7 * 100.0, 1) if d7 is not None else None,
                "delta_1m_pts": round(d30 * 100.0, 1) if d30 is not None else None,
                "end_date": end_raw,
                "liquidity": round(liq, 2) if liq is not None else None,
                "volume_24h": round(vol24, 2) if vol24 is not None else None,
                "volume": round(vol_num, 2) if vol_num is not None else None,
                "spread": round(spread, 4) if spread is not None else None,
                "best_bid": round(best_bid, 4) if best_bid is not None else None,
                "best_ask": round(best_ask, 4) if best_ask is not None else None,
                "_vol": vol,
            })

    if not candidate_outcomes:
        return None

    # Prefer live outcomes (not already ~0% or ~100% settled); fall back to all if needed
    live = [o for o in candidate_outcomes if 1.0 <= o["prob_pct"] <= 98.5]
    pool = live if live else candidate_outcomes
    live_ladder = [o for o in candidate_outcomes if 0.5 <= o["prob_pct"] <= 99.5]
    ladder_pool = live_ladder if live_ladder else candidate_outcomes

    # If the event is a multi-entity race (e.g., "Largest Company end of Dec 2026" or
    # "Which AI companies get a credit downgrade"), always keep the target entity's own outcome first,
    # sorted by probability descending so the most likely bracket leads!
    focused: List[Dict[str, Any]] = []
    if match_terms and len(pool) > 1:
        for o in pool:
            if _matches_any_term(f"{o['label']} {o['question']}", match_terms):
                focused.append(o)
        focused.sort(key=lambda x: x["prob_pct"], reverse=True)

    pool_sorted = sorted(pool, key=lambda x: x["prob_pct"], reverse=True)
    selected: List[Dict[str, Any]] = []
    seen_labels = set()
    for o in focused + pool_sorted:
        if o["label"] not in seen_labels:
            seen_labels.add(o["label"])
            selected.append(o)
        if len(selected) >= 3:
            break

    ladder_sorted = sorted(ladder_pool, key=lambda x: x["prob_pct"], reverse=True)
    all_selected: List[Dict[str, Any]] = []
    seen_all = set()
    for o in focused + ladder_sorted:
        sig = (o["label"], o["question"])
        if sig not in seen_all:
            seen_all.add(sig)
            all_selected.append(o)
        if len(all_selected) >= 40:
            break

    # Skip expired events
    close_date = str(event.get("endDate") or selected[0].get("end_date") or "")[:10]
    if close_date:
        try:
            dt = datetime.strptime(close_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if (dt - now_utc).days < -1:
                return None
        except ValueError:
            pass

    total_vol = _safe_float(event.get("volume")) or sum(o["_vol"] for o in candidate_outcomes)
    ev_liq = _safe_float(event.get("liquidity"))
    if ev_liq is None:
        sub_liqs = [o["liquidity"] for o in candidate_outcomes if o.get("liquidity") is not None]
        ev_liq = sum(sub_liqs) if sub_liqs else None
    ev_vol24 = _safe_float(event.get("volume24hr"))
    if ev_vol24 is None:
        sub_v24 = [o["volume_24h"] for o in candidate_outcomes if o.get("volume_24h") is not None]
        ev_vol24 = sum(sub_v24) if sub_v24 else None

    clean_outcomes = [{k: v for k, v in o.items() if k != "_vol"} for o in selected]
    clean_all_outcomes = [{k: v for k, v in o.items() if k != "_vol"} for o in all_selected]
    q_blob = " ".join(f"{title} {o.get('question', '')}" for o in clean_outcomes).lower()
    is_gossip = any(g in q_blob for g in _GOSSIP_KEYWORDS)

    card: Dict[str, Any] = {
        "slug": slug,
        "title": title,
        "url": f"https://polymarket.com/event/{slug}",
        "close_date": close_date or "N/A",
        "scope": scope,
        "macro_tag": macro_tag,
        "outcomes": clean_outcomes,
        "all_outcomes": clean_all_outcomes,
        "event_liquidity": round(ev_liq, 2) if ev_liq is not None else None,
        "event_volume_24h": round(ev_vol24, 2) if ev_vol24 is not None else None,
        "event_volume": round(total_vol, 2) if total_vol is not None else None,
        "is_gossip": is_gossip,
        "_rank_vol": total_vol,
    }
    if proxy_meta:
        card["proxy_meta"] = dict(proxy_meta)
    return card


def _detect_risk_flags(markets: List[Dict[str, Any]], target_scope: str = "stock") -> List[Dict[str, Any]]:
    """
    Identify high-signal risk events from Polymarket odds:
    - Downside/risk market with prob >= 50%, OR
    - Rapid surge: 1w delta >= +15 pts or 1d delta >= +10 pts.
    """
    flags: List[Dict[str, Any]] = []
    for m in markets:
        if m.get("scope") != target_scope:
            continue
        title_l = m["title"].lower()
        for o in m.get("outcomes") or []:
            text_l = f"{title_l} {o.get('label', '').lower()} {o.get('question', '').lower()}"
            is_risk_topic = any(k in text_l for k in _RISK_KEYWORDS)
            prob = o.get("prob_pct") or 0.0
            d1 = o.get("delta_1d_pts")
            d7 = o.get("delta_1w_pts")

            reasons = []
            if is_risk_topic and prob >= 50.0:
                reasons.append(f"风险事件概率达 {prob:.1f}%")
            if d7 is not None and d7 >= 15.0:
                reasons.append(f"本周飙升 +{d7:.1f} pct")
            elif d1 is not None and d1 >= 10.0:
                reasons.append(f"单日异动 +{d1:.1f} pct")

            if reasons and is_risk_topic:
                flag: Dict[str, Any] = {
                    "title": m["title"],
                    "outcome": o["label"],
                    "prob_pct": prob,
                    "reason": "，".join(reasons),
                    "url": m["url"],
                }
                if m.get("proxy_meta"):
                    flag["proxy_name"] = m["proxy_meta"].get("proxy_name")
                flags.append(flag)
                break
    return flags


def _is_price_ladder_event(title: str, questions: str = "") -> bool:
    blob = f"{title} {questions}".lower()
    return any(k in blob for k in _PRICE_LADDER_KEYWORDS)


def _fetch_proxy_cards(
    proxy_spec: Dict[str, Any],
    seen_slugs: set[str],
    limit_total: int = 4,
    search: Optional[Callable] = None,
) -> List[Dict[str, Any]]:
    """Fetch Polymarket cards for configured supply-chain / commodity / crypto proxies."""
    search = search or _gamma_public_search
    proxy_cards: List[Dict[str, Any]] = []
    theme = str(proxy_spec.get("theme") or "产业链代理")
    for proxy in proxy_spec.get("proxies") or []:
        query = str(proxy.get("query") or "").strip()
        if not query:
            continue
        aliases = [str(a).strip() for a in (proxy.get("aliases") or [proxy.get("name", "")]) if str(a).strip()]
        prefer_ladder = bool(proxy.get("prefer_price_ladder", True))

        raw_events = search(query, limit=8)
        has_ladder = any(_is_price_ladder_event(str(ev.get("title") or "")) for ev in raw_events)
        if prefer_ladder and not has_ladder and "hit" not in query.lower() and "price" not in query.lower():
            raw_events = list(raw_events) + list(search(f"{query} hit", limit=6))

        proxy_meta = {
            "proxy_name": str(proxy.get("name") or query),
            "proxy_theme": theme,
            "yf_ticker": proxy.get("yf_ticker"),
            "base_beta": float(proxy.get("base_beta", 0.35)),
            "direction": int(proxy.get("direction", 1)),
            "prefer_price_ladder": prefer_ladder,
        }

        per_proxy: List[Tuple[Tuple[int, float], Dict[str, Any]]] = []
        local_seen = set(seen_slugs)
        for ev in raw_events:
            slug = str(ev.get("slug") or "")
            if not slug or slug in local_seen:
                continue
            title_text = str(ev.get("title") or "")
            q_text = " ".join(
                f"{m.get('question', '')} {m.get('groupItemTitle', '')}"
                for m in (ev.get("markets") or [])[:12]
            )
            if aliases and not _matches_any_term(f"{title_text} {q_text}", aliases):
                continue
            card = _extract_event_card(
                ev,
                scope="supply_chain_proxy",
                macro_tag=f"代理:{proxy_meta['proxy_name']}",
                match_terms=aliases,
                proxy_meta=proxy_meta,
            )
            if not card or card.get("is_gossip"):
                continue
            local_seen.add(slug)
            is_lad = 1 if (prefer_ladder and _is_price_ladder_event(title_text, q_text)) else 0
            vol_rank = float(card.get("event_liquidity") or card.get("_rank_vol") or 0.0)
            per_proxy.append(((is_lad, vol_rank), card))

        per_proxy.sort(key=lambda item: item[0], reverse=True)
        for _, card in per_proxy[:2]:
            seen_slugs.add(card["slug"])
            card.pop("_rank_vol", None)
            proxy_cards.append(card)
            if len(proxy_cards) >= limit_total:
                return proxy_cards
    return proxy_cards


def fetch_polymarket_signals(
    code: str,
    stock_name: str,
    market: str,
    extra_keywords: Optional[List[str]] = None,
    max_markets: int = 8,
    allow_macro_fallback: bool = True,
    realtime: Optional[Dict[str, Any]] = None,
    search: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Layer A: Fetch live Polymarket prediction odds for a stock (0 ScrapeCreators credits).
    Supports three scopes:
    - "stock": Direct stock prediction markets (plus optional auxiliary_proxy_markets when configured)
    - "supply_chain_proxy": CN/HK/global supply-chain or commodity proxy markets + macro backdrop
    - "macro_fallback": Pure macro benchmark markets
    """
    search = search or _gamma_public_search
    entity = resolve_entity_queries(code, stock_name, market, extra_keywords=extra_keywords)
    match_terms = list(dict.fromkeys(entity["aliases"] + entity["related"]))
    errors: List[str] = []

    raw_by_slug: Dict[str, Dict[str, Any]] = {}
    for term in entity["search_terms"]:
        events = search(term, limit=15)
        for ev in events:
            slug = str(ev.get("slug") or "")
            if slug and slug not in raw_by_slug:
                raw_by_slug[slug] = ev

    # Targeted price-ladder recall if initial search returned no "hit" ladder markets
    has_hit_ladder = any(
        "hit" in str(ev.get("title") or "").lower()
        and _matches_any_term(str(ev.get("title") or ""), match_terms)
        for ev in raw_by_slug.values()
    )
    if (
        not has_hit_ladder
        and entity.get("primary")
        and re.search(r"[A-Za-z]{2,}", str(entity["primary"]))
    ):
        for ev in search(f"{entity['primary']} hit", limit=10):
            slug = str(ev.get("slug") or "")
            if slug and slug not in raw_by_slug:
                raw_by_slug[slug] = ev

    stock_cards: List[Dict[str, Any]] = []
    for ev in raw_by_slug.values():
        # Strict whole-word match against event title or market questions
        title_text = str(ev.get("title") or "")
        q_text = " ".join(
            f"{m.get('question', '')} {m.get('groupItemTitle', '')}"
            for m in (ev.get("markets") or [])[:15]
        )
        if not _matches_any_term(f"{title_text} {q_text}", match_terms):
            continue
        card = _extract_event_card(ev, scope="stock", match_terms=match_terms)
        if card:
            stock_cards.append(card)

    def _stock_relevance_score(card: Dict[str, Any]) -> Tuple[int, float]:
        title_l = card["title"].lower()
        q_l = " ".join(o.get("question", "").lower() for o in card.get("outcomes") or [])
        full_l = f"{title_l} {q_l}"
        is_gossip = bool(card.get("is_gossip")) or any(g in full_l for g in _GOSSIP_KEYWORDS)
        names_company = _matches_any_term(f"{card['title']} {q_l}", entity["aliases"])
        is_price_or_mcap = _is_price_ladder_event(title_l, q_l)
        is_finance = any(k in full_l for k in _FINANCE_BOOST_KEYWORDS)
        tier = 0
        if is_gossip:
            tier = -2
        elif names_company and is_price_or_mcap:
            tier = 4
        elif names_company and is_finance:
            tier = 3
        elif names_company:
            tier = 2
        elif is_finance:
            tier = 1
        return (tier, float(card.get("_rank_vol", 0.0)))

    stock_cards.sort(key=_stock_relevance_score, reverse=True)
    # Drop personal gossip cards whenever we have non-gossip corporate/price markets
    non_gossip = [c for c in stock_cards if _stock_relevance_score(c)[0] >= 0]
    if non_gossip:
        stock_cards = non_gossip
    stock_cards = stock_cards[:max_markets]
    for c in stock_cards:
        c.pop("_rank_vol", None)

    scope_used = "stock"
    proxy_theme: Optional[str] = None
    markets_out = stock_cards
    auxiliary_proxy_markets: List[Dict[str, Any]] = []

    proxy_spec = resolve_supply_chain_proxies(code, stock_name, market, realtime=realtime)

    if markets_out:
        if proxy_spec and proxy_spec.get("mode") == "augment":
            seen = {c["slug"] for c in markets_out}
            auxiliary_proxy_markets = _fetch_proxy_cards(proxy_spec, seen_slugs=seen, limit_total=3, search=search)
            proxy_theme = proxy_spec.get("theme")
    elif allow_macro_fallback:
        seen_slugs: set[str] = set()
        proxy_cards: List[Dict[str, Any]] = []
        if proxy_spec:
            proxy_cards = _fetch_proxy_cards(proxy_spec, seen_slugs=seen_slugs, limit_total=4, search=search)

        macro_queries = MACRO_FALLBACK_QUERIES.get(market, MACRO_FALLBACK_QUERIES["default"])
        macro_cards: List[Dict[str, Any]] = []
        macro_limit = 2 if proxy_cards else len(macro_queries)
        for q, tag in macro_queries[:macro_limit]:
            evs = search(q, limit=5)
            ranked: List[Dict[str, Any]] = []
            for ev in evs:
                slug = str(ev.get("slug") or "")
                if not slug or slug in seen_slugs:
                    continue
                card = _extract_event_card(ev, scope="macro_fallback", macro_tag=tag)
                if card:
                    ranked.append(card)
            ranked.sort(key=lambda x: x.get("_rank_vol", 0.0), reverse=True)
            if ranked:
                best = ranked[0]
                seen_slugs.add(best["slug"])
                best.pop("_rank_vol", None)
                macro_cards.append(best)

        if proxy_cards:
            scope_used = "supply_chain_proxy"
            proxy_theme = proxy_spec.get("theme") if proxy_spec else None
            markets_out = proxy_cards + macro_cards
        else:
            scope_used = "macro_fallback"
            markets_out = macro_cards

    risk_flags = _detect_risk_flags(markets_out, target_scope="stock")
    proxy_risk_flags = _detect_risk_flags(markets_out + auxiliary_proxy_markets, target_scope="supply_chain_proxy")

    return {
        "enabled": True,
        "scope": scope_used,  # "stock" | "supply_chain_proxy" | "macro_fallback"
        "proxy_theme": proxy_theme,
        "query_terms": entity["search_terms"],
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "markets": markets_out,
        "auxiliary_proxy_markets": auxiliary_proxy_markets,
        "risk_flags": risk_flags,
        "proxy_risk_flags": proxy_risk_flags,
        "errors": errors,
    }


def fetch_macro_polymarket_signals(region: str = "cn", search: Optional[Callable] = None) -> Dict[str, Any]:
    """Fetch macro Polymarket benchmarks for `market-review` (cn / hk / us)."""
    search = search or _gamma_public_search
    macro_queries = MACRO_FALLBACK_QUERIES.get(region, MACRO_FALLBACK_QUERIES["default"])
    cards: List[Dict[str, Any]] = []
    seen = set()
    for q, tag in macro_queries:
        evs = search(q, limit=5)
        ranked: List[Dict[str, Any]] = []
        for ev in evs:
            slug = str(ev.get("slug") or "")
            if not slug or slug in seen:
                continue
            c = _extract_event_card(ev, scope="macro", macro_tag=tag)
            if c:
                ranked.append(c)
        ranked.sort(key=lambda x: x.get("_rank_vol", 0.0), reverse=True)
        if ranked:
            best = ranked[0]
            seen.add(best["slug"])
            best.pop("_rank_vol", None)
            cards.append(best)
    return {
        "region": region,
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "markets": cards,
    }


# ============================================================
# Layer B: On-Demand Social Intelligence via last30days.py
# ============================================================

def _discover_last30days_runtime() -> Tuple[Optional[Path], Optional[str]]:
    """Locate last30days.py and a Python 3.12+ interpreter."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    script_candidates = []
    if os.environ.get("LAST30DAYS_SCRIPT"):
        script_candidates.append(Path(os.environ["LAST30DAYS_SCRIPT"]))
    script_candidates.append(
        Path.home() / ".gemini" / "config" / "skills" / "last30days" / "scripts" / "last30days.py"
    )
    for anc in Path(__file__).resolve().parents[:4]:
        script_candidates.append(anc / "last30days-skill" / "skills" / "last30days" / "scripts" / "last30days.py")
    script_path = next((p for p in script_candidates if p.exists()), None)

    py_candidates = []
    if os.environ.get("LAST30DAYS_PYTHON"):
        py_candidates.append(os.environ["LAST30DAYS_PYTHON"])
    if sys.version_info >= (3, 12):
        py_candidates.append(sys.executable)
    for name in ("python3.14", "python3.13", "python3.12", "python3", "python"):
        found = shutil.which(name)
        if found and found not in py_candidates:
            py_candidates.append(found)

    python_bin = next((p for p in py_candidates if p and Path(p).exists()), None)
    return script_path, python_bin


def _build_social_plan(entity: Dict[str, Any], sources: List[str]) -> Dict[str, Any]:
    primary = entity["primary"]
    code = entity["code"]
    topic_label = f"{primary} {code}".strip() if code not in primary else primary
    subqueries = [
        {
            "label": "primary",
            "search_query": topic_label,
            "ranking_query": f"What are investors and communities saying about {topic_label} stock right now?",
            "sources": sources,
            "weight": 1.0,
        },
        {
            "label": "catalysts",
            "search_query": f"{primary} stock earnings outlook",
            "ranking_query": f"What are the biggest bull and bear arguments, earnings reactions, and risks for {topic_label}?",
            "sources": sources,
            "weight": 0.8,
        },
    ]
    if entity.get("related"):
        rel = entity["related"][0]
        subqueries.append({
            "label": "related",
            "search_query": f"{rel} {primary}",
            "ranking_query": f"How are communities reacting to {rel} and {primary}?",
            "sources": sources,
            "weight": 0.7,
        })
    return {
        "intent": "breaking_news",
        "freshness_mode": "strict_recent",
        "cluster_mode": "story",
        "subqueries": subqueries,
    }


def _extract_json_from_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    text = (stdout or "").strip()
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def fetch_social_intel_via_last30days(
    code: str,
    stock_name: str,
    market: str,
    sources: List[str],
    depth: str = "default",
    extra_keywords: Optional[List[str]] = None,
    timeout_seconds: int = 210,
) -> Dict[str, Any]:
    """
    Layer B: On-demand Reddit / TikTok social intelligence bridge via `last30days.py`.
    Default depth is `default` (full coverage) per user preference; `quick` is also supported.
    """
    clean_sources = [s.strip().lower() for s in sources if s and s.strip()]
    if not clean_sources:
        return {}

    script_path, python_bin = _discover_last30days_runtime()
    if not script_path or not python_bin:
        return {
            "enabled": True,
            "sources_requested": clean_sources,
            "depth": depth,
            "reddit": [],
            "tiktok": [],
            "stats": {},
            "errors": [f"未找到 last30days 运行环境 (script={script_path}, python={python_bin})"],
        }

    entity = resolve_entity_queries(code, stock_name, market, extra_keywords=extra_keywords)
    topic = f"{entity['primary']} {entity['code']}".strip() if entity["code"] not in entity["primary"] else entity["primary"]
    plan_json = json.dumps(_build_social_plan(entity, clean_sources), ensure_ascii=False)

    cmd = [
        python_bin,
        str(script_path),
        topic,
        "--search",
        ",".join(clean_sources),
        "--emit=json",
        "--no-browser-cookies",
        f"--ticker={entity['code']}:{entity['primary']}",
        "--plan",
        "-",
    ]
    if depth == "quick":
        cmd.append("--quick")
    if entity.get("subreddits"):
        cmd.extend(["--subreddits", ",".join(entity["subreddits"])])
    if entity.get("hashtags"):
        cmd.extend(["--tiktok-hashtags", ",".join(entity["hashtags"])])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["LAST30DAYS_NATIVE_SEARCH"] = "1"
    # Prevent implicit jobs lane from slowing down social-only runs
    existing_excl = env.get("EXCLUDE_SOURCES", "")
    excl_parts = [x.strip() for x in existing_excl.split(",") if x.strip()]
    if "jobs" not in excl_parts:
        excl_parts.append("jobs")
    env["EXCLUDE_SOURCES"] = ",".join(excl_parts)

    try:
        proc = subprocess.run(
            cmd,
            input=plan_json,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {
            "enabled": True,
            "sources_requested": clean_sources,
            "depth": depth,
            "reddit": [],
            "tiktok": [],
            "stats": {},
            "errors": [f"last30days 抓取超时 ({timeout_seconds}s)，已自动降级不影响行情分析"],
        }
    except Exception as exc:
        return {
            "enabled": True,
            "sources_requested": clean_sources,
            "depth": depth,
            "reddit": [],
            "tiktok": [],
            "stats": {},
            "errors": [f"last30days 调用异常: {exc}"],
        }

    data = _extract_json_from_stdout(proc.stdout)
    if not data:
        err_tail = (proc.stderr or "").strip()[-300:]
        return {
            "enabled": True,
            "sources_requested": clean_sources,
            "depth": depth,
            "reddit": [],
            "tiktok": [],
            "stats": {},
            "errors": [f"last30days 未返回可解析 JSON (exit={proc.returncode}): {err_tail}"],
        }

    ibs = data.get("items_by_source") or {}
    # Fallback compatibility if raw JSON wraps report under `report`
    if not ibs and isinstance(data.get("report"), dict):
        ibs = data["report"].get("items_by_source") or {}

    reddit_raw = ibs.get("reddit") or []
    tiktok_raw = ibs.get("tiktok") or []

    reddit_items = []
    for it in reddit_raw[:6]:
        eng = it.get("engagement") or {}
        meta = it.get("metadata") or {}
        top_c = []
        for c in (meta.get("top_comments") or [])[:2]:
            top_c.append({
                "author": c.get("author", ""),
                "score": c.get("score", 0),
                "excerpt": str(c.get("excerpt") or "").strip()[:220],
            })
        reddit_items.append({
            "title": str(it.get("title") or "").strip(),
            "subreddit": str(it.get("container") or "").strip(),
            "date": str(it.get("published_at") or "")[:10],
            "upvotes": eng.get("score", 0),
            "comments": eng.get("num_comments", 0),
            "url": it.get("url", ""),
            "top_comments": top_c,
        })

    tiktok_items = []
    for it in tiktok_raw[:6]:
        eng = it.get("engagement") or {}
        meta = it.get("metadata") or {}
        top_c = []
        for c in (meta.get("top_comments") or [])[:2]:
            top_c.append({
                "author": c.get("author", ""),
                "likes": c.get("likes", c.get("score", 0)),
                "excerpt": str(c.get("excerpt") or c.get("text") or "").strip()[:220],
            })
        tiktok_items.append({
            "title": str(it.get("title") or "").strip()[:180],
            "author": str(it.get("author") or "").strip(),
            "date": str(it.get("published_at") or "")[:10],
            "views": eng.get("views", 0),
            "likes": eng.get("likes", 0),
            "comments": eng.get("comments", 0),
            "url": it.get("url", ""),
            "top_comments": top_c,
        })

    return {
        "enabled": True,
        "sources_requested": clean_sources,
        "depth": depth,
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "reddit": reddit_items,
        "tiktok": tiktok_items,
        "stats": {
            "reddit_total": len(reddit_raw),
            "tiktok_total": len(tiktok_raw),
            "reddit_upvotes": sum((x.get("engagement") or {}).get("score", 0) or 0 for x in reddit_raw),
            "tiktok_views": sum((x.get("engagement") or {}).get("views", 0) or 0 for x in tiktok_raw),
            "tiktok_likes": sum((x.get("engagement") or {}).get("likes", 0) or 0 for x in tiktok_raw),
        },
        "errors": [],
    }
