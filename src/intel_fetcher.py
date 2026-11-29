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
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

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
) -> Optional[Dict[str, Any]]:
    """
    Convert a raw Gamma API event into a clean, percentage-focused summary card.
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
        vol = _safe_float(m.get("volume")) or 0.0
        end_raw = str(m.get("endDate") or event.get("endDate") or "")[:10]

        if yes_idx is not None:
            prob = _safe_float(prices[yes_idx])
            if prob is None:
                continue
            label = str(m.get("groupItemTitle") or m.get("question") or title).strip()
            candidate_outcomes.append({
                "label": label,
                "question": str(m.get("question") or title).strip(),
                "prob_pct": round(prob * 100.0, 1),
                "delta_1d_pts": round(d1 * 100.0, 1) if d1 is not None else None,
                "delta_1w_pts": round(d7 * 100.0, 1) if d7 is not None else None,
                "delta_1m_pts": round(d30 * 100.0, 1) if d30 is not None else None,
                "end_date": end_raw,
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
                "question": str(m.get("question") or title).strip(),
                "prob_pct": round(prob * 100.0, 1),
                "delta_1d_pts": round(d1 * 100.0, 1) if d1 is not None else None,
                "delta_1w_pts": round(d7 * 100.0, 1) if d7 is not None else None,
                "delta_1m_pts": round(d30 * 100.0, 1) if d30 is not None else None,
                "end_date": end_raw,
                "_vol": vol,
            })

    if not candidate_outcomes:
        return None

    # Prefer live outcomes (not already ~0% or ~100% settled); fall back to all if needed
    live = [o for o in candidate_outcomes if 1.0 <= o["prob_pct"] <= 98.5]
    pool = live if live else candidate_outcomes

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
    clean_outcomes = [{k: v for k, v in o.items() if k != "_vol"} for o in selected]

    return {
        "slug": slug,
        "title": title,
        "url": f"https://polymarket.com/event/{slug}",
        "close_date": close_date or "N/A",
        "scope": scope,
        "macro_tag": macro_tag,
        "outcomes": clean_outcomes,
        "_rank_vol": total_vol,
    }


def _detect_risk_flags(markets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Identify high-signal risk events from Polymarket odds:
    - Downside/risk market with prob >= 50%, OR
    - Rapid surge: 1w delta >= +15 pts or 1d delta >= +10 pts.
    """
    flags: List[Dict[str, Any]] = []
    for m in markets:
        if m.get("scope") != "stock":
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
                flags.append({
                    "title": m["title"],
                    "outcome": o["label"],
                    "prob_pct": prob,
                    "reason": "，".join(reasons),
                    "url": m["url"],
                })
                break
    return flags


def fetch_polymarket_signals(
    code: str,
    stock_name: str,
    market: str,
    extra_keywords: Optional[List[str]] = None,
    max_markets: int = 6,
    allow_macro_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Layer A: Fetch live Polymarket prediction odds for a stock (0 ScrapeCreators credits).
    Falls back to 2-3 macro benchmark markets when the stock has no direct Polymarket events.
    """
    entity = resolve_entity_queries(code, stock_name, market, extra_keywords=extra_keywords)
    match_terms = list(dict.fromkeys(entity["aliases"] + entity["related"]))
    errors: List[str] = []

    raw_by_slug: Dict[str, Dict[str, Any]] = {}
    for term in entity["search_terms"]:
        events = _gamma_public_search(term, limit=15)
        for ev in events:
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
        is_gossip = any(g in full_l for g in _GOSSIP_KEYWORDS)
        names_company = _matches_any_term(f"{card['title']} {q_l}", entity["aliases"])
        is_finance = any(k in full_l for k in _FINANCE_BOOST_KEYWORDS)
        tier = 0
        if is_gossip:
            tier = -2
        elif names_company and is_finance:
            tier = 3
        elif names_company:
            tier = 2
        elif is_finance:
            tier = 1
        return (tier, float(card.get("_rank_vol", 0.0)))

    stock_cards.sort(key=_stock_relevance_score, reverse=True)
    # Drop pure personal gossip cards whenever we already have >= 4 corporate/financial markets
    non_gossip = [c for c in stock_cards if _stock_relevance_score(c)[0] >= 0]
    if len(non_gossip) >= 4:
        stock_cards = non_gossip
    stock_cards = stock_cards[:max_markets]
    for c in stock_cards:
        c.pop("_rank_vol", None)

    scope_used = "stock"
    markets_out = stock_cards

    # Macro fallback when no direct stock-level markets exist (e.g., A-shares / HK small-caps)
    if not markets_out and allow_macro_fallback:
        scope_used = "macro_fallback"
        macro_queries = MACRO_FALLBACK_QUERIES.get(market, MACRO_FALLBACK_QUERIES["default"])
        macro_cards: List[Dict[str, Any]] = []
        seen_slugs = set()
        for q, tag in macro_queries:
            evs = _gamma_public_search(q, limit=5)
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
        markets_out = macro_cards

    risk_flags = _detect_risk_flags(markets_out)

    return {
        "enabled": True,
        "scope": scope_used,  # "stock" | "macro_fallback"
        "query_terms": entity["search_terms"],
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "markets": markets_out,
        "risk_flags": risk_flags,
        "errors": errors,
    }


def fetch_macro_polymarket_signals(region: str = "cn") -> Dict[str, Any]:
    """Fetch macro Polymarket benchmarks for `market-review` (cn / hk / us)."""
    macro_queries = MACRO_FALLBACK_QUERIES.get(region, MACRO_FALLBACK_QUERIES["default"])
    cards: List[Dict[str, Any]] = []
    seen = set()
    for q, tag in macro_queries:
        evs = _gamma_public_search(q, limit=5)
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
