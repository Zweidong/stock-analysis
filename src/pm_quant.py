# -*- coding: utf-8 -*-
"""
Quality-Gated Polymarket Quantitative Parser & Dynamic Weighting Engine.

Converts raw Polymarket Gamma event cards into quantitative bounds, implied
directional volatility, event-entropy jump variance, and quality-gated weights:
- Tier 1: Direct price hit ladders, close-above ladders, barrier-date markets,
          and market-cap thresholds.
- Tier 2: Corporate fundamentals, earnings, governance, and regulatory events.
- Tier 3: Supply-chain / commodity / crypto proxy ladders with optional 60d
          lagged rolling correlation beta calibration.
- Macro Fallback: Broad macro rate/recession benchmarks (bounded low weight).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROXY_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "proxy_cache"
PROXY_CACHE_TTL_SECONDS = 12 * 3600  # 12 hours

_GOSSIP_KEYWORDS = ("divorce", "affair", "affairs", "married", "dating", "wife", "husband", "searched person")
_BULLISH_EVENT_KW = (
    "beat", "exceed", "above", "over", "resume", "approv", "launch", "win", "surge", "record", "raise",
)
_BEARISH_EVENT_KW = (
    "resign", "removal", "removed", "fired", "ousted", "out as", "downgrade", "default", "bankrupt",
    "indict", "sued", "lawsuit", "ban", "banned", "sanction", "tariff", "recession", "crash",
    "below", "under", "less than", "miss", "cut", "delay", "fail",
)
_NON_PRICE_TITLE_KW = ("revenue", "sales", "margin", "eps", "deliveries", "subscribers", "affairs", "divorce")


# ============================================================
# Pure Python / NumPy Math Utilities (No scipy dependency)
# ============================================================

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via Acklam's rational approximation."""
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _one_touch_z(prob: float) -> float:
    """Convert one-touch hit probability p in (0, 1) to Brownian reflection quantile z."""
    p_clamped = min(max(float(prob), 1e-4), 0.995)
    return max(0.05, _norm_ppf(1.0 - 0.5 * p_clamped))


def _pav_isotonic_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators algorithm for non-decreasing sequence."""
    n = len(values)
    if n <= 1:
        return values.astype(float).copy()
    blocks: List[List[float]] = []  # [weighted_sum, total_weight, count]
    for v, w in zip(values, weights):
        wt = max(float(w), 1e-6)
        blocks.append([float(v) * wt, wt, 1])
        while len(blocks) >= 2:
            avg_prev = blocks[-2][0] / blocks[-2][1]
            avg_curr = blocks[-1][0] / blocks[-1][1]
            if avg_prev <= avg_curr:
                break
            b_curr = blocks.pop()
            blocks[-1][0] += b_curr[0]
            blocks[-1][1] += b_curr[1]
            blocks[-1][2] += b_curr[2]
    out = np.empty(n, dtype=float)
    pos = 0
    for w_sum, w_tot, cnt in blocks:
        avg = w_sum / w_tot
        out[pos : pos + cnt] = avg
        pos += cnt
    return out


def _pav_isotonic_decreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators algorithm for non-increasing sequence."""
    return -_pav_isotonic_increasing(-values.astype(float), weights.astype(float))


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def _trading_days_between(asof_date: str, end_date: str) -> Optional[float]:
    if not end_date or end_date == "N/A":
        return None
    try:
        s_dt = datetime.strptime(asof_date[:10], "%Y-%m-%d").date()
        e_dt = datetime.strptime(end_date[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    if (e_dt - s_dt).days < -1:
        return None
    if e_dt <= s_dt:
        return 1.0
    bd = int(np.busday_count(s_dt.isoformat(), e_dt.isoformat()))
    return float(max(1, bd))


# ============================================================
# Quality Gate Functions
# ============================================================

def score_spread_quality(spread: Optional[float]) -> float:
    """Score sub-market bid-ask spread in [0, 1]. Drop (>0.25) -> 0.0."""
    if spread is None:
        return 0.70
    try:
        sp = float(spread)
    except (TypeError, ValueError):
        return 0.70
    if not math.isfinite(sp) or sp < 0:
        return 0.70
    if sp <= 0.03:
        return 1.0
    if sp <= 0.15:
        return round(1.0 - (sp - 0.03) / (0.15 - 0.03) * (1.0 - 0.45), 4)
    if sp <= 0.25:
        return round(0.45 - (sp - 0.15) / (0.25 - 0.15) * (0.45 - 0.15), 4)
    return 0.0


def score_liquidity_quality(
    event_liq: Optional[float],
    event_vol24: Optional[float],
    event_vol: Optional[float] = None,
) -> float:
    """Log-scale liquidity & 24h volume reliability score in [0.20, 1.0]."""
    if event_liq is not None and event_liq > 0:
        s_liq = _clamp(
            math.log10(max(event_liq, 200.0) / 500.0) / math.log10(50000.0 / 500.0),
            0.20,
            1.0,
        )
    elif event_vol is not None and event_vol > 0:
        s_liq = _clamp(
            math.log10(max(event_vol * 0.5, 200.0) / 500.0) / math.log10(50000.0 / 500.0),
            0.20,
            0.85,
        )
    else:
        s_liq = 0.40

    eff_vol24 = max(float(event_vol24 or 0.0), float(event_vol or 0.0) / 7.0)
    if eff_vol24 > 0:
        s_vol24 = _clamp(
            math.log10(max(eff_vol24, 50.0) / 100.0) / math.log10(20000.0 / 100.0),
            0.20,
            1.0,
        )
    else:
        s_vol24 = 0.35

    return round(0.70 * s_liq + 0.30 * s_vol24, 4)


def score_horizon_alignment(days_to_expiry: Optional[float], target_horizon: int) -> float:
    """Horizon alignment factor in [0.25, 1.0] peaking when T_pm matches H."""
    if days_to_expiry is None or days_to_expiry <= 0:
        return 0.45
    ratio = abs(math.log(max(days_to_expiry, 1.0) / max(float(target_horizon), 1.0)))
    return round(max(0.25, math.exp(-0.45 * ratio)), 4)


# ============================================================
# Market Parsing Across Real Gamma Formats
# ============================================================

_HIT_TITLE_RE = re.compile(r"\b(what\s+(?:price\s+)?will\b.*\bhit\b|\bhit\b.*\bin\b|\bhit\b.*\bweek\b|\bhit\b.*\bbefore\b)", re.I)
_CLOSE_TITLE_RE = re.compile(r"\b(close\s+(?:above|below|over|under)|finish\s+(?:above|below)|above\s+___)\b", re.I)
_MCAP_TITLE_RE = re.compile(r"\bmarket\s*cap\b|\b(?:above|over|under|below)\s+\$?\d+(?:\.\d+)?\s*[tT]\b", re.I)
_DATE_LABEL_RE = re.compile(
    r"^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,?\s+\d{4})?$|^\d{4}-\d{2}-\d{2}$",
    re.I,
)
_STRIKE_RE = re.compile(
    r"^(?:[↑↓▲▼]|above|below|over|under)?\s*([↑↓▲▼])?\s*(\$)?\s*([\d,]+(?:\.\d+)?)\s*([kmb])?\s*$",
    re.I,
)
_STRIKE_EMBEDDED_RE = re.compile(
    r"(?:([↑↓▲▼])|\b(?:above|below|over|under|reach|hit)\b)\s*(\$)?\s*([\d,]+(?:\.\d+)?)\s*([kmb])?\b",
    re.I,
)
_MONTH_WORDS_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|june|july|august|september|october|november|december|q[1-4]|fy\d{2,4})\b",
    re.I,
)
_MCAP_STRIKE_RE = re.compile(r"\b(under|below|less\s+than|over|above|greater\s+than)\s+\$?\s*([\d,]+(?:\.\d+)?)\s*([tbm])\b", re.I)
_BARRIER_PRICE_RE = re.compile(r"\(\s*\$\s*([\d,]+(?:\.\d+)?)\s*\)|\b(?:below|under|above|over)\s+\$\s*([\d,]+(?:\.\d+)?)\b", re.I)


def _parse_strike_from_text(text: str, require_currency_or_arrow: bool = False) -> Tuple[Optional[str], Optional[float]]:
    if not text or "%" in text:
        return None, None
    s = text.strip()
    if _DATE_LABEL_RE.match(s) or _MONTH_WORDS_RE.search(s):
        # Allow parsing only if there is an explicit '$' price token inside text
        if "$" not in s:
            return None, None
    m = _STRIKE_RE.match(s)
    if m:
        arrow, dollar, num_str, suffix = m.groups()
        if not arrow and s[0] in ("↑", "▲", "↓", "▼"):
            arrow = s[0]
    else:
        m = _STRIKE_EMBEDDED_RE.search(s)
        if not m:
            return None, None
        arrow, dollar, num_str, suffix = m.groups()
    if suffix and suffix.lower() in ("b", "m"):
        return None, None
    if require_currency_or_arrow and not arrow and not dollar:
        return None, None
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None, None
    if suffix and suffix.lower() == "k":
        val *= 1000.0
    if val <= 0:
        return None, None
    direction = None
    if arrow in ("↑", "▲"):
        direction = "up"
    elif arrow in ("↓", "▼"):
        direction = "down"
    return direction, val


def _infer_event_polarity(text_lower: str) -> int:
    has_bear = any(k in text_lower for k in _BEARISH_EVENT_KW)
    has_bull = any(k in text_lower for k in _BULLISH_EVENT_KW)
    if has_bear and not has_bull:
        return -1
    if has_bull and not has_bear:
        return 1
    return 0


def parse_pm_markets(
    markets: List[Dict[str, Any]],
    current_price: float,
    market_cap: Optional[float],
    asof_date: str,
    proxy_spots: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Parse raw Gamma event cards into normalized Tier 1 / Tier 2 / Tier 3 / Macro objects.
    """
    proxy_spots = proxy_spots or {}
    parsed_ladders: List[Dict[str, Any]] = []
    parsed_barriers: List[Dict[str, Any]] = []
    parsed_events: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []

    for card in markets or []:
        if not isinstance(card, dict):
            continue
        title = str(card.get("title") or "").strip()
        title_l = title.lower()
        scope = str(card.get("scope") or "stock")

        if card.get("is_gossip") or any(g in title_l for g in _GOSSIP_KEYWORDS):
            dropped.append({"slug": card.get("slug", ""), "title": title, "reason": "gossip_filtered"})
            continue

        outcomes = card.get("all_outcomes") or card.get("outcomes") or []
        if not outcomes:
            continue

        ev_liq = card.get("event_liquidity")
        ev_vol24 = card.get("event_volume_24h")
        ev_vol = card.get("event_volume")
        q_liq = score_liquidity_quality(ev_liq, ev_vol24, ev_vol)
        proxy_meta = card.get("proxy_meta") or {}
        yf_ticker = proxy_meta.get("yf_ticker")

        ref_spot = float(current_price) if (scope == "stock" and current_price > 0) else 0.0
        if scope == "supply_chain_proxy" and yf_ticker and proxy_spots.get(yf_ticker):
            ref_spot = float(proxy_spots[yf_ticker])

        is_non_price = any(k in title_l for k in _NON_PRICE_TITLE_KW)
        is_mcap = bool(_MCAP_TITLE_RE.search(title) and ("market cap" in title_l or any("4t" in str(o.get("label", "")).lower() or "t" in str(o.get("label", "")).lower() for o in outcomes)))
        is_hit = bool(_HIT_TITLE_RE.search(title)) and not is_non_price and not is_mcap
        is_close = bool(_CLOSE_TITLE_RE.search(title)) and not is_non_price and not is_mcap

        # Check Format C: single barrier price in title + date labels in outcomes
        m_bar = _BARRIER_PRICE_RE.search(title)
        is_barrier_dates = bool(
            m_bar
            and not is_hit
            and not is_close
            and not is_mcap
            and not is_non_price
            and any(_DATE_LABEL_RE.match(str(o.get("label") or "").strip()) for o in outcomes)
        )

        # 1. Market Cap Threshold conversion (requires market_cap & current_price)
        if is_mcap and scope == "stock" and market_cap and market_cap > 0 and current_price > 0:
            mcap_pts: List[Dict[str, Any]] = []
            for o in outcomes:
                lbl = str(o.get("label") or "")
                q_txt = str(o.get("question") or "")
                m_mc = _MCAP_STRIKE_RE.search(f"{lbl} {q_txt}") or _MCAP_STRIKE_RE.search(title)
                if not m_mc:
                    continue
                word, val_s, unit = m_mc.groups()
                mult = {"t": 1e12, "b": 1e9, "m": 1e6}[unit.lower()]
                target_cap = float(val_s.replace(",", "")) * mult
                k_implied = current_price * (target_cap / float(market_cap))
                if not (0.20 * current_price <= k_implied <= 5.0 * current_price):
                    continue
                prob_raw = float(o.get("prob_pct") or 0.0) / 100.0
                is_under = word.lower() in ("under", "below", "less than")
                p_above = (1.0 - prob_raw) if is_under else prob_raw
                sp = o.get("spread")
                q_sp = score_spread_quality(sp)
                if q_sp <= 0:
                    dropped.append({"slug": card.get("slug", ""), "label": lbl, "reason": f"spread={sp}>0.25"})
                    continue
                t_days = _trading_days_between(asof_date, str(o.get("end_date") or card.get("close_date") or ""))
                mcap_pts.append({
                    "strike": k_implied,
                    "prob_above": _clamp(p_above, 0.005, 0.995),
                    "days_to_expiry": t_days or 20.0,
                    "q_spread": q_sp,
                    "delta_1d_pts": o.get("delta_1d_pts"),
                    "delta_1w_pts": o.get("delta_1w_pts"),
                    "label": lbl,
                })
            if mcap_pts:
                # Keep one clean consensus point per mcap market (prefer explicit "over/above" or average)
                mcap_pts.sort(key=lambda x: x["q_spread"], reverse=True)
                parsed_barriers.append({
                    "kind": "market_cap_threshold",
                    "slug": card.get("slug", ""),
                    "title": title,
                    "scope": scope,
                    "q_liq": q_liq,
                    "proxy_meta": proxy_meta,
                    "points": mcap_pts[:2],
                })
            continue

        # 2. Format C: Price Barrier across Dates (e.g., "below $125.53 by Dec 11 / Dec 18 / Dec 31")
        if is_barrier_dates and m_bar and scope == "stock":
            k_str = m_bar.group(1) or m_bar.group(2)
            k_val = float(k_str.replace(",", ""))
            if current_price > 0 and (0.15 * current_price <= k_val <= 6.0 * current_price):
                direction = "down" if any(w in title_l for w in ("below", "under", "drop")) else (
                    "down" if k_val < current_price else "up"
                )
                bar_pts: List[Dict[str, Any]] = []
                for o in outcomes:
                    t_days = _trading_days_between(asof_date, str(o.get("end_date") or card.get("close_date") or ""))
                    if t_days is None:
                        continue
                    sp = o.get("spread")
                    q_sp = score_spread_quality(sp)
                    if q_sp <= 0:
                        dropped.append({"slug": card.get("slug", ""), "label": o.get("label"), "reason": f"spread={sp}>0.25"})
                        continue
                    bar_pts.append({
                        "strike": k_val,
                        "direction": direction,
                        "prob": _clamp(float(o.get("prob_pct") or 0.0) / 100.0, 0.005, 0.995),
                        "days_to_expiry": t_days,
                        "q_spread": q_sp,
                        "delta_1d_pts": o.get("delta_1d_pts"),
                        "delta_1w_pts": o.get("delta_1w_pts"),
                        "label": str(o.get("label") or ""),
                    })
                if bar_pts:
                    parsed_barriers.append({
                        "kind": "price_barrier_dates",
                        "slug": card.get("slug", ""),
                        "title": title,
                        "scope": scope,
                        "q_liq": q_liq,
                        "proxy_meta": proxy_meta,
                        "points": bar_pts,
                    })
            continue

        # 3. Format A (hit ladder) & Format B (close above/below ladder)
        if is_hit or is_close:
            kind = "price_hit_ladder" if is_hit else "price_close_ladder"
            close_dir = "down" if any(w in title_l for w in ("below", "under")) else "up"
            strikes: List[Dict[str, Any]] = []
            for o in outcomes:
                lbl = str(o.get("label") or "")
                q_txt = str(o.get("question") or "")
                arrow_dir, k_val = _parse_strike_from_text(lbl, require_currency_or_arrow=False)
                if k_val is None:
                    arrow_dir, k_val = _parse_strike_from_text(q_txt, require_currency_or_arrow=True)
                if k_val is None:
                    continue
                if scope == "stock" and current_price > 0 and not (0.15 * current_price <= k_val <= 6.0 * current_price):
                    continue
                sp = o.get("spread")
                q_sp = score_spread_quality(sp)
                if q_sp <= 0:
                    dropped.append({"slug": card.get("slug", ""), "label": lbl, "reason": f"spread={sp}>0.25"})
                    continue

                if is_hit:
                    if arrow_dir:
                        s_dir = arrow_dir
                    elif any(w in q_txt.lower() for w in ("drop", "fall", "below", "dip", "low")):
                        s_dir = "down"
                    elif any(w in q_txt.lower() for w in ("reach", "above", "high", "rise")):
                        s_dir = "up"
                    elif ref_spot > 0:
                        s_dir = "up" if k_val >= ref_spot else "down"
                    else:
                        s_dir = "up"
                else:
                    s_dir = close_dir

                t_days = _trading_days_between(asof_date, str(o.get("end_date") or card.get("close_date") or ""))
                strikes.append({
                    "strike": k_val,
                    "direction": s_dir,
                    "prob": _clamp(float(o.get("prob_pct") or 0.0) / 100.0, 0.005, 0.995),
                    "days_to_expiry": t_days or 20.0,
                    "q_spread": q_sp,
                    "liquidity": o.get("liquidity"),
                    "delta_1d_pts": o.get("delta_1d_pts"),
                    "delta_1w_pts": o.get("delta_1w_pts"),
                    "label": lbl,
                })
            if strikes:
                t_med = float(np.median([s["days_to_expiry"] for s in strikes]))
                parsed_ladders.append({
                    "kind": kind,
                    "slug": card.get("slug", ""),
                    "title": title,
                    "scope": scope,
                    "q_liq": q_liq,
                    "days_to_expiry": t_med,
                    "ref_spot": ref_spot,
                    "proxy_meta": proxy_meta,
                    "strikes": strikes,
                })
                continue

        # 4. General Event Market (Earnings / Governance / Macro / Proxy Event)
        top_o = outcomes[0]
        sp_top = top_o.get("spread")
        q_sp_top = score_spread_quality(sp_top)
        if q_sp_top <= 0:
            dropped.append({"slug": card.get("slug", ""), "label": top_o.get("label"), "reason": f"spread={sp_top}>0.25"})
            continue
        t_days_ev = _trading_days_between(asof_date, str(top_o.get("end_date") or card.get("close_date") or ""))
        polarity = _infer_event_polarity(f"{title_l} {str(top_o.get('label', '')).lower()}")
        parsed_events.append({
            "kind": "macro_benchmark" if scope == "macro_fallback" else ("proxy_event" if scope == "supply_chain_proxy" else "stock_event"),
            "slug": card.get("slug", ""),
            "title": title,
            "scope": scope,
            "q_liq": q_liq,
            "q_spread": q_sp_top,
            "days_to_expiry": t_days_ev or 30.0,
            "prob": _clamp(float(top_o.get("prob_pct") or 50.0) / 100.0, 0.005, 0.995),
            "delta_1d_pts": top_o.get("delta_1d_pts"),
            "delta_1w_pts": top_o.get("delta_1w_pts"),
            "since_last_run_pts": card.get("since_last_run_pts"),
            "polarity": polarity,
            "proxy_meta": proxy_meta,
        })

    return {
        "ladders": parsed_ladders,
        "barriers": parsed_barriers,
        "events": parsed_events,
        "dropped": dropped,
    }


# ============================================================
# Proxy Dynamic Correlation & Effective Beta
# ============================================================

def _load_or_fetch_proxy_closes(yf_ticker: str) -> Optional[pd.Series]:
    """Fetch 90d daily close series for a proxy ticker with 12h local file cache."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", yf_ticker)
    PROXY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PROXY_CACHE_DIR / f"{safe_name}.json"

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if time.time() - float(cached.get("ts", 0.0)) <= PROXY_CACHE_TTL_SECONDS:
                dates = cached.get("dates") or []
                closes = cached.get("closes") or []
                if len(dates) >= 20 and len(dates) == len(closes):
                    return pd.Series(closes, index=pd.Index(dates, name="date"), dtype=float)
        except Exception:
            pass

    try:
        import yfinance as yf

        hist = yf.Ticker(yf_ticker).history(period="6mo", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        dates = pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d").tolist()
        closes = [float(x) for x in hist["Close"].tolist()]
        if len(dates) < 20:
            return None
        cache_path.write_text(
            json.dumps({"ts": time.time(), "ticker": yf_ticker, "dates": dates, "closes": closes}),
            encoding="utf-8",
        )
        return pd.Series(closes, index=pd.Index(dates, name="date"), dtype=float)
    except Exception as exc:
        logger.debug("Proxy ticker fetch failed (%s): %s", yf_ticker, exc)
        return None


def compute_proxy_effective_beta(
    stock_df: Optional[pd.DataFrame],
    market: str,
    proxy_meta: Dict[str, Any],
    enable_proxy_corr: bool = True,
    proxy_spots: Optional[Dict[str, float]] = None,
) -> Tuple[float, Optional[float], Optional[float], str]:
    """
    Compute dynamically calibrated proxy beta (and spot price if available).
    Returns: (beta_eff, corr_60d, proxy_spot, beta_source)
    """
    base_beta = float(proxy_meta.get("base_beta") or 0.35)
    direction = int(proxy_meta.get("direction") or 1)
    yf_ticker = proxy_meta.get("yf_ticker")
    proxy_spots = proxy_spots or {}
    spot_override = proxy_spots.get(str(yf_ticker)) if yf_ticker else None

    if not enable_proxy_corr or not yf_ticker or stock_df is None or len(stock_df) < 30:
        return round(_clamp(base_beta * 0.75, 0.10, 0.60), 4), None, spot_override, "static_fallback"

    proxy_close = _load_or_fetch_proxy_closes(str(yf_ticker))
    if proxy_close is None or len(proxy_close) < 25:
        return round(_clamp(base_beta * 0.75, 0.10, 0.60), 4), None, spot_override, "static_fallback"

    proxy_spot = spot_override if spot_override is not None else float(proxy_close.iloc[-1])

    try:
        s_df = stock_df[["date", "close"]].dropna().copy()
        s_df["dt"] = pd.to_datetime(s_df["date"])
        s_df = s_df.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
        s_df["s_ret"] = np.log(s_df["close"].astype(float) / s_df["close"].astype(float).shift(1))
        s_df["s_ret5"] = np.log(s_df["close"].astype(float) / s_df["close"].astype(float).shift(5))

        p_df = pd.DataFrame({"dt": pd.to_datetime(proxy_close.index), "p_close": proxy_close.to_numpy(dtype=float)})
        p_df = p_df.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
        p_df["p_ret"] = np.log(p_df["p_close"] / p_df["p_close"].shift(1))
        p_df["p_ret5"] = np.log(p_df["p_close"] / p_df["p_close"].shift(5))

        cands: List[float] = []
        # 1. Same calendar-date daily log returns
        s_1 = s_df.dropna(subset=["s_ret"]).set_index("dt")["s_ret"]
        p_1 = p_df.dropna(subset=["p_ret"]).set_index("dt")["p_ret"]
        j_same = pd.concat([s_1.rename("s"), p_1.rename("p")], axis=1, sort=True).dropna().tail(60)
        if len(j_same) >= 20:
            c_same = float(j_same["s"].corr(j_same["p"]))
            if math.isfinite(c_same):
                cands.append(c_same)

        # 2. Lagged backward alignment via merge_asof (latest overseas close strictly before local date)
        s_lag_in = s_df[["dt", "s_ret"]].dropna().sort_values("dt")
        p_lag_in = p_df[["dt", "p_ret"]].dropna().sort_values("dt")
        j_lag = pd.merge_asof(
            s_lag_in, p_lag_in, on="dt", direction="backward", allow_exact_matches=False
        ).dropna().tail(60)
        if len(j_lag) >= 20:
            c_lag = float(j_lag["s_ret"].corr(j_lag["p_ret"]))
            if math.isfinite(c_lag):
                cands.append(c_lag)

        # 3. 5-day rolling log return correlation (immune to timezone lag)
        s_5 = s_df.dropna(subset=["s_ret5"]).set_index("dt")["s_ret5"]
        p_5 = p_df.dropna(subset=["p_ret5"]).set_index("dt")["p_ret5"]
        j_5 = pd.concat([s_5.rename("s"), p_5.rename("p")], axis=1, sort=True).dropna().tail(60)
        if len(j_5) >= 20:
            c_5 = float(j_5["s"].corr(j_5["p"]))
            if math.isfinite(c_5):
                cands.append(c_5)

        if not cands:
            return round(_clamp(base_beta * 0.75, 0.10, 0.60), 4), None, proxy_spot, "static_insufficient_overlap"

        best_corr = max(cands, key=lambda c: c * direction)
        if best_corr * direction > 0.10:
            beta_eff = _clamp(base_beta * max(0.25, abs(best_corr) / 0.50), 0.10, 0.65)
            return round(beta_eff, 4), round(best_corr, 3), proxy_spot, "corr_60d_calibrated"
        return round(max(0.10, base_beta * 0.40), 4), round(best_corr, 3), proxy_spot, "corr_weak_dampened"
    except Exception as exc:
        logger.debug("Proxy correlation calibration failed: %s", exc)
        return round(_clamp(base_beta * 0.75, 0.10, 0.60), 4), None, proxy_spot, "static_fallback"


# ============================================================
# Ladder Implied Volatility & Bounds Extraction
# ============================================================

def _extract_hit_ladder_side(
    strikes: List[Dict[str, Any]],
    ref_spot: float,
    direction: str,
    target_horizon: int,
    t_pm: float,
) -> Optional[Dict[str, Any]]:
    """
    Fit PAV isotonic survival curve on one side of a hit ladder (up or down) and
    compute implied side volatility & target quantile bounds (80%: p=0.10, 95%: p=0.025).
    """
    side_pts = [s for s in strikes if s["direction"] == direction]
    if not side_pts or ref_spot <= 0:
        return None

    # Keep strikes strictly on the expected side of spot (tolerance 0.5%)
    if direction == "up":
        valid = [s for s in side_pts if s["strike"] > ref_spot * 1.002]
        valid.sort(key=lambda x: x["strike"])  # ascending K
    else:
        valid = [s for s in side_pts if s["strike"] < ref_spot * 0.998]
        valid.sort(key=lambda x: x["strike"], reverse=True)  # closest to spot first

    if not valid:
        return None

    probs_raw = np.array([s["prob"] for s in valid], dtype=float)
    weights = np.array([s["q_spread"] for s in valid], dtype=float)
    probs_iso = _pav_isotonic_decreasing(probs_raw, weights)
    iso_mae = float(np.mean(np.abs(probs_raw - probs_iso)))

    sigmas: List[float] = []
    sigma_weights: List[float] = []
    z_list: List[float] = []
    log_dist_list: List[float] = []

    sqrt_t = math.sqrt(max(t_pm, 1.0))
    for pt, p_iso in zip(valid, probs_iso):
        log_dist = abs(math.log(pt["strike"] / ref_spot))
        if log_dist < 1e-4 or p_iso > 0.92 or p_iso < 0.008:
            continue
        z = _one_touch_z(float(p_iso))
        sig_i = log_dist / (z * sqrt_t)
        if 0.002 <= sig_i <= 0.25:
            sigmas.append(sig_i)
            sigma_weights.append(pt["q_spread"] * (1.0 if 0.05 <= p_iso <= 0.50 else 0.6))
            z_list.append(z)
            log_dist_list.append(log_dist)

    if not sigmas:
        return None

    w_arr = np.array(sigma_weights, dtype=float)
    sig_side = float(np.sum(np.array(sigmas) * w_arr) / np.sum(w_arr))
    sqrt_h = math.sqrt(max(float(target_horizon), 1.0))

    def _project_log_dist(p_tail: float) -> float:
        z_t = _one_touch_z(p_tail)
        # If horizon aligns closely and target prob is bracketed, interpolate in (z, log_dist) space
        if 0.6 <= (t_pm / max(target_horizon, 1)) <= 1.6 and len(z_list) >= 2:
            pairs = sorted(zip(z_list, log_dist_list), key=lambda x: x[0])
            zs = [p[0] for p in pairs]
            lds = [p[1] for p in pairs]
            if zs[0] <= z_t <= zs[-1]:
                ld_interp = float(np.interp(z_t, zs, lds))
                return ld_interp * math.sqrt(target_horizon / max(t_pm, 1.0))
        return sig_side * sqrt_h * z_t

    ld_80 = _project_log_dist(0.10)
    ld_95 = max(ld_80, _project_log_dist(0.025))

    has_tail_coverage = any(0.03 <= float(p) <= 0.35 for p in probs_iso)
    n_k = len(valid)
    q_grid = 0.50 if n_k == 1 else (0.78 if n_k == 2 else 0.95)
    if has_tail_coverage and n_k >= 2:
        q_grid = min(1.0, q_grid + 0.05)
    q_grid = max(0.35, q_grid - min(0.25, iso_mae * 2.0))

    return {
        "sigma_daily": sig_side,
        "log_dist_80": ld_80,
        "log_dist_95": ld_95,
        "n_strikes": n_k,
        "q_grid": round(q_grid, 4),
        "q_spread_avg": round(float(np.mean(weights)), 4),
        "iso_mae": round(iso_mae, 4),
    }


def _extract_close_ladder(
    strikes: List[Dict[str, Any]],
    ref_spot: float,
    target_horizon: int,
    t_pm: float,
) -> Optional[Dict[str, Any]]:
    """Extract implied volatility & drift from binary close-above/below strikes."""
    if len(strikes) < 2 or ref_spot <= 0:
        return None
    pts = []
    for s in strikes:
        p_above = s["prob"] if s["direction"] == "up" else (1.0 - s["prob"])
        if 0.02 <= p_above <= 0.98:
            pts.append((s["strike"], p_above, s["q_spread"]))
    if len(pts) < 2:
        return None

    x = np.array([math.log(k / ref_spot) for k, _, _ in pts], dtype=float)
    y = np.array([_norm_ppf(1.0 - p) for _, p, _ in pts], dtype=float)
    w = np.array([qs for _, _, qs in pts], dtype=float)
    if np.ptp(y) < 0.08 or np.ptp(x) < 1e-4:
        return None

    # Weighted least squares: x = mu_T + sigma_T * y
    w_norm = w / np.sum(w)
    x_bar = float(np.sum(w_norm * x))
    y_bar = float(np.sum(w_norm * y))
    denom = float(np.sum(w_norm * (y - y_bar) ** 2))
    if denom <= 1e-9:
        return None
    sigma_t = float(np.sum(w_norm * (x - x_bar) * (y - y_bar)) / denom)
    mu_t = x_bar - sigma_t * y_bar
    sigma_daily = sigma_t / math.sqrt(max(t_pm, 1.0))
    if not (0.003 <= sigma_daily <= 0.25):
        return None

    mu_daily = mu_t / max(t_pm, 1.0)
    h_f = float(max(1, target_horizon))
    sig_h = sigma_daily * math.sqrt(h_f)
    mu_h = max(-0.40 * sig_h, min(0.40 * sig_h, mu_daily * h_f))
    # Extremum multipliers (~1.65 for 80% running extremum, ~2.24 for 95%)
    ld_up_80 = max(0.005, mu_h + 1.65 * sig_h)
    ld_dn_80 = max(0.005, -mu_h + 1.65 * sig_h)
    ld_up_95 = max(ld_up_80, mu_h + 2.24 * sig_h)
    ld_dn_95 = max(ld_dn_80, -mu_h + 2.24 * sig_h)

    return {
        "sigma_daily": sigma_daily,
        "mu_daily": mu_daily,
        "log_dist_up_80": ld_up_80,
        "log_dist_dn_80": ld_dn_80,
        "log_dist_up_95": ld_up_95,
        "log_dist_dn_95": ld_dn_95,
        "n_strikes": len(pts),
        "q_grid": 0.85 if len(pts) >= 3 else 0.65,
        "q_spread_avg": round(float(np.mean(w)), 4),
    }


# ============================================================
# Main Horizon Signal Synthesizer
# ============================================================

def compute_pm_horizon_signal(
    polymarket: Optional[Dict[str, Any]],
    current_price: float,
    market_cap: Optional[float],
    asof_date: str,
    horizon_days: int,
    stock_df: Optional[pd.DataFrame] = None,
    market: str = "us",
    enable_proxy_corr: bool = True,
    proxy_spots: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute quality-gated Polymarket implied bounds, dynamic weight, drift tilt,
    and asymmetric event jump variance for a target forecast horizon H.
    """
    empty_res: Dict[str, Any] = {
        "horizon_days": horizon_days,
        "tier": "none",
        "scope": "none",
        "effective_weight": 0.0,
        "weight_breakdown": {},
        "implied_bounds": None,
        "upper_available": False,
        "lower_available": False,
        "sigma_pm_up": None,
        "sigma_pm_dn": None,
        "drift_tilt_log": 0.0,
        "jump_var_up": 0.0,
        "jump_var_dn": 0.0,
        "used_markets": [],
        "dropped_markets": [],
        "warnings": [],
        "proxy_diagnostics": [],
    }
    if not polymarket or not polymarket.get("enabled") or current_price <= 0:
        return empty_res

    all_cards = list(polymarket.get("markets") or []) + list(polymarket.get("auxiliary_proxy_markets") or [])
    if not all_cards:
        return empty_res

    # Pre-resolve proxy spots and effective betas
    resolved_spots: Dict[str, float] = dict(proxy_spots or {})
    proxy_beta_map: Dict[str, Tuple[float, Optional[float], str]] = {}
    proxy_diag: List[Dict[str, Any]] = []
    seen_proxy_keys = set()
    for c in all_cards:
        pm_meta = c.get("proxy_meta") or {}
        if c.get("scope") == "supply_chain_proxy" and pm_meta:
            pkey = str(pm_meta.get("yf_ticker") or pm_meta.get("proxy_name") or "")
            if pkey and pkey not in seen_proxy_keys:
                seen_proxy_keys.add(pkey)
                b_eff, corr, p_spot, b_src = compute_proxy_effective_beta(
                    stock_df=stock_df,
                    market=market,
                    proxy_meta=pm_meta,
                    enable_proxy_corr=enable_proxy_corr,
                    proxy_spots=resolved_spots,
                )
                proxy_beta_map[pkey] = (b_eff, corr, b_src)
                if p_spot is not None and pm_meta.get("yf_ticker"):
                    resolved_spots[str(pm_meta["yf_ticker"])] = p_spot
                proxy_diag.append({
                    "proxy_name": pm_meta.get("proxy_name"),
                    "yf_ticker": pm_meta.get("yf_ticker"),
                    "base_beta": pm_meta.get("base_beta"),
                    "effective_beta": b_eff,
                    "corr_60d": corr,
                    "proxy_spot": round(p_spot, 4) if p_spot is not None else None,
                    "beta_source": b_src,
                })

    parsed = parse_pm_markets(
        all_cards,
        current_price=current_price,
        market_cap=market_cap,
        asof_date=asof_date,
        proxy_spots=resolved_spots,
    )

    used_markets: List[Dict[str, Any]] = []
    warnings: List[str] = []

    # Accumulators for Tier 1 direct & Tier 3 proxy price bounds
    up_80_lds: List[Tuple[float, float]] = []  # (log_dist, weight)
    up_95_lds: List[Tuple[float, float]] = []
    dn_80_lds: List[Tuple[float, float]] = []
    dn_95_lds: List[Tuple[float, float]] = []
    sigma_up_cands: List[Tuple[float, float]] = []
    sigma_dn_cands: List[Tuple[float, float]] = []

    tier1_ladder_q = 0.0
    tier1_anchor_q = 0.0
    tier3_proxy_q = 0.0

    # --- Process Ladders (Tier 1 Stock OR Tier 3 Proxy) ---
    for lad in parsed["ladders"]:
        t_pm = float(lad["days_to_expiry"])
        q_hor = score_horizon_alignment(t_pm, horizon_days)
        q_liq = float(lad["q_liq"])
        scope = lad["scope"]
        ref_spot = float(lad["ref_spot"])
        if ref_spot <= 0:
            continue

        scale_factor = 1.0
        if scope == "supply_chain_proxy":
            pm_meta = lad.get("proxy_meta") or {}
            pkey = str(pm_meta.get("yf_ticker") or pm_meta.get("proxy_name") or "")
            scale_factor = proxy_beta_map.get(pkey, (float(pm_meta.get("base_beta") or 0.35), None, ""))[0]

        if lad["kind"] == "price_hit_ladder":
            up_res = _extract_hit_ladder_side(lad["strikes"], ref_spot, "up", horizon_days, t_pm)
            dn_res = _extract_hit_ladder_side(lad["strikes"], ref_spot, "down", horizon_days, t_pm)
            q_sides = [r["q_grid"] for r in (up_res, dn_res) if r is not None]
            sp_sides = [r["q_spread_avg"] for r in (up_res, dn_res) if r is not None]
            if not q_sides:
                continue
            q_grid = float(np.mean(q_sides))
            q_sp = float(np.mean(sp_sides))
            q_tot = (0.30 * q_liq + 0.30 * q_sp + 0.25 * q_hor + 0.15 * q_grid) * (0.50 + 0.50 * min(q_liq, q_sp))

            if up_res:
                w_u = q_tot * up_res["n_strikes"]
                up_80_lds.append((up_res["log_dist_80"] * scale_factor, w_u))
                up_95_lds.append((up_res["log_dist_95"] * scale_factor, w_u))
                sigma_up_cands.append((up_res["sigma_daily"] * scale_factor, w_u))
            if dn_res:
                w_d = q_tot * dn_res["n_strikes"]
                dn_80_lds.append((dn_res["log_dist_80"] * scale_factor, w_d))
                dn_95_lds.append((dn_res["log_dist_95"] * scale_factor, w_d))
                sigma_dn_cands.append((dn_res["sigma_daily"] * scale_factor, w_d))

            if scope == "stock":
                tier1_ladder_q = max(tier1_ladder_q, q_tot)
            else:
                tier3_proxy_q = max(tier3_proxy_q, q_tot * scale_factor)

            used_markets.append({
                "slug": lad["slug"],
                "title": lad["title"],
                "role": "tier1_hit_ladder" if scope == "stock" else "tier3_proxy_ladder",
                "q_total": round(q_tot, 3),
                "q_liq": q_liq,
                "q_hor": q_hor,
                "q_grid": q_grid,
                "q_spread": q_sp,
                "scale_beta": round(scale_factor, 3),
            })

        elif lad["kind"] == "price_close_ladder":
            c_res = _extract_close_ladder(lad["strikes"], ref_spot, horizon_days, t_pm)
            if not c_res:
                continue
            q_sp_c = float(c_res["q_spread_avg"])
            q_tot = (0.30 * q_liq + 0.30 * q_sp_c + 0.25 * q_hor + 0.15 * float(c_res["q_grid"])) * (0.50 + 0.50 * min(q_liq, q_sp_c))
            w_c = q_tot * c_res["n_strikes"]
            up_80_lds.append((c_res["log_dist_up_80"] * scale_factor, w_c))
            up_95_lds.append((c_res["log_dist_up_95"] * scale_factor, w_c))
            dn_80_lds.append((c_res["log_dist_dn_80"] * scale_factor, w_c))
            dn_95_lds.append((c_res["log_dist_dn_95"] * scale_factor, w_c))
            sigma_up_cands.append((c_res["sigma_daily"] * scale_factor, w_c))
            sigma_dn_cands.append((c_res["sigma_daily"] * scale_factor, w_c))

            if scope == "stock":
                tier1_ladder_q = max(tier1_ladder_q, q_tot)
            else:
                tier3_proxy_q = max(tier3_proxy_q, q_tot * scale_factor)

            used_markets.append({
                "slug": lad["slug"],
                "title": lad["title"],
                "role": "tier1_close_ladder" if scope == "stock" else "tier3_proxy_close",
                "q_total": round(q_tot, 3),
                "q_liq": q_liq,
                "q_hor": q_hor,
                "q_grid": c_res["q_grid"],
                "q_spread": c_res["q_spread_avg"],
                "scale_beta": round(scale_factor, 3),
            })

    # --- Process Single Barriers & Market-Cap Thresholds (Tier 1 Anchors) ---
    sqrt_h = math.sqrt(max(float(horizon_days), 1.0))
    for bar in parsed["barriers"]:
        q_liq = float(bar["q_liq"])
        if bar["kind"] == "price_barrier_dates":
            # Pick point closest in expiry to target horizon
            best_pt = min(
                bar["points"],
                key=lambda pt: abs(math.log(max(pt["days_to_expiry"], 1.0) / max(float(horizon_days), 1.0))),
            )
            t_pm = float(best_pt["days_to_expiry"])
            q_hor = score_horizon_alignment(t_pm, horizon_days)
            q_sp = float(best_pt["q_spread"])
            q_tot = (0.35 * q_liq + 0.35 * q_sp + 0.30 * q_hor) * (0.50 + 0.50 * min(q_liq, q_sp)) * 0.85

            k_val = float(best_pt["strike"])
            p_hit = float(best_pt["prob"])
            log_d = abs(math.log(k_val / current_price))
            if log_d > 1e-4 and 0.02 <= p_hit <= 0.90:
                z = _one_touch_z(p_hit)
                sig_b = _clamp(log_d / (z * math.sqrt(max(t_pm, 1.0))), 0.004, 0.20)
                ld_80 = sig_b * sqrt_h * _one_touch_z(0.10)
                ld_95 = sig_b * sqrt_h * _one_touch_z(0.025)
                if best_pt["direction"] == "down":
                    dn_80_lds.append((ld_80, q_tot))
                    dn_95_lds.append((ld_95, q_tot))
                    sigma_dn_cands.append((sig_b, q_tot))
                else:
                    up_80_lds.append((ld_80, q_tot))
                    up_95_lds.append((ld_95, q_tot))
                    sigma_up_cands.append((sig_b, q_tot))
                tier1_anchor_q = max(tier1_anchor_q, q_tot)

            if p_hit >= 0.45:
                dir_zh = "跌破" if best_pt["direction"] == "down" else "触及"
                warnings.append(f"Polymarket盘口定价{dir_zh}{k_val:.2f}概率达{p_hit*100:.1f}%")

            used_markets.append({
                "slug": bar["slug"],
                "title": bar["title"],
                "role": "tier1_barrier",
                "q_total": round(q_tot, 3),
                "q_liq": q_liq,
                "q_hor": q_hor,
                "q_spread": q_sp,
            })

        elif bar["kind"] == "market_cap_threshold":
            pt = bar["points"][0]
            t_pm = float(pt["days_to_expiry"])
            q_hor = score_horizon_alignment(t_pm, horizon_days)
            q_sp = float(pt["q_spread"])
            q_tot = (0.35 * q_liq + 0.35 * q_sp + 0.30 * q_hor) * (0.50 + 0.50 * min(q_liq, q_sp)) * 0.85
            k_imp = float(pt["strike"])
            p_above = float(pt["prob_above"])
            if k_imp > current_price * 1.02 and 0.03 <= p_above <= 0.40:
                z_cap = max(0.20, _norm_ppf(1.0 - p_above))
                sig_cap = _clamp(math.log(k_imp / current_price) / (z_cap * math.sqrt(max(t_pm, 1.0))), 0.004, 0.15)
                ld_80 = sig_cap * sqrt_h * 1.65
                ld_95 = sig_cap * sqrt_h * 2.24
                up_80_lds.append((ld_80, q_tot))
                up_95_lds.append((ld_95, q_tot))
                sigma_up_cands.append((sig_cap, q_tot))
                tier1_anchor_q = max(tier1_anchor_q, q_tot)
            if k_imp > current_price and (1.0 - p_above) >= 0.60:
                warnings.append(f"市值阈值折算股价天花板≈{k_imp:.2f}(低于该位概率{(1.0-p_above)*100:.1f}%)")
            used_markets.append({
                "slug": bar["slug"],
                "title": bar["title"],
                "role": "tier1_mcap_anchor",
                "q_total": round(q_tot, 3),
                "q_liq": q_liq,
                "q_hor": q_hor,
                "q_spread": q_sp,
            })

    # --- Process Tier 2 Events, Tier 3 Proxy Events & Macro Benchmarks ---
    drift_tilt_num = 0.0
    drift_tilt_den = 0.0
    jump_var_up = 0.0
    jump_var_dn = 0.0
    tier2_event_q = 0.0
    macro_q = 0.0

    for ev in parsed["events"]:
        t_pm = float(ev["days_to_expiry"])
        q_hor = score_horizon_alignment(t_pm, horizon_days)
        q_tot = (0.35 * float(ev["q_liq"]) + 0.35 * float(ev["q_spread"]) + 0.30 * q_hor) * (0.50 + 0.50 * min(float(ev["q_liq"]), float(ev["q_spread"])))

        scale = 1.0
        if ev["scope"] == "supply_chain_proxy":
            pm_meta = ev.get("proxy_meta") or {}
            pkey = str(pm_meta.get("yf_ticker") or pm_meta.get("proxy_name") or "")
            scale = proxy_beta_map.get(pkey, (float(pm_meta.get("base_beta") or 0.35), None, ""))[0]
            scale *= int(pm_meta.get("direction") or 1)
            tier3_proxy_q = max(tier3_proxy_q, q_tot * abs(scale))
        elif ev["scope"] == "macro_fallback":
            scale = 0.35
            macro_q = max(macro_q, q_tot)
        else:
            tier2_event_q = max(tier2_event_q, q_tot)

        # Odds momentum -> bounded directional drift tilt
        d1 = float(ev.get("delta_1d_pts") or 0.0) / 100.0
        d7 = float(ev.get("delta_1w_pts") or 0.0) / 100.0
        d_run = float(ev.get("since_last_run_pts") or 0.0) / 100.0
        mom = 0.50 * d1 + 0.35 * d7 + 0.15 * d_run
        pol = int(ev["polarity"])
        # For high-probability downside risk even if steady, apply mild negative bias
        static_bias = 0.0
        if pol == -1 and ev["prob"] >= 0.50:
            static_bias = -(ev["prob"] - 0.50) * 0.04
        elif pol == 1 and ev["prob"] >= 0.70:
            static_bias = (ev["prob"] - 0.50) * 0.02

        signal_push = (pol * mom * 0.08 + static_bias) * scale
        drift_tilt_num += signal_push * q_tot
        drift_tilt_den += q_tot

        # Event entropy variance if event resolves within or near horizon
        if t_pm <= max(horizon_days * 1.8, 12.0):
            entropy = 4.0 * ev["prob"] * (1.0 - ev["prob"])  # in [0, 1]
            base_jump = (0.045 if ev["scope"] == "stock" else 0.025) * abs(scale)
            j_var = q_tot * entropy * (base_jump ** 2)
            if pol == -1:
                jump_var_dn += j_var * 1.4
            elif pol == 1:
                jump_var_up += j_var * 0.8
                jump_var_dn += j_var * 0.6
            else:
                jump_var_up += j_var
                jump_var_dn += j_var

        used_markets.append({
            "slug": ev["slug"],
            "title": ev["title"],
            "role": ev["kind"],
            "q_total": round(q_tot, 3),
            "q_liq": ev["q_liq"],
            "q_hor": q_hor,
            "q_spread": ev["q_spread"],
        })

    # Determine dominant tier & capped dynamic weight
    top_scope = str(polymarket.get("scope") or "none")
    if tier1_ladder_q > 0:
        tier = "tier1_ladder"
        eff_weight = _clamp(0.65 * max(0.30, tier1_ladder_q), 0.15, 0.65)
    elif tier1_anchor_q > 0:
        tier = "tier1_anchor"
        eff_weight = _clamp(0.38 * max(0.35, tier1_anchor_q), 0.10, 0.38)
    elif tier2_event_q > 0 and top_scope == "stock":
        tier = "tier2_event"
        eff_weight = _clamp(0.30 * max(0.30, tier2_event_q), 0.08, 0.30)
    elif tier3_proxy_q > 0:
        tier = "tier3_proxy"
        eff_weight = _clamp(0.25 * max(0.35, min(1.0, tier3_proxy_q * 1.8)), 0.06, 0.25)
    elif macro_q > 0:
        tier = "macro_fallback"
        eff_weight = _clamp(0.12 * max(0.35, macro_q), 0.03, 0.12)
    else:
        tier = "none"
        eff_weight = 0.0

    # Combine directional implied bounds if available
    def _wavg(pairs: List[Tuple[float, float]]) -> Optional[float]:
        if not pairs:
            return None
        tot_w = sum(w for _, w in pairs)
        if tot_w <= 0:
            return None
        return sum(v * w for v, w in pairs) / tot_w

    u80_ld = _wavg(up_80_lds)
    u95_ld = _wavg(up_95_lds)
    d80_ld = _wavg(dn_80_lds)
    d95_ld = _wavg(dn_95_lds)

    implied_bounds: Optional[Dict[str, Optional[float]]] = None
    if u80_ld is not None or d80_ld is not None:
        implied_bounds = {
            "upper_80": round(current_price * math.exp(u80_ld), 4) if u80_ld is not None else None,
            "upper_95": round(current_price * math.exp(max(u80_ld or 0.0, u95_ld or 0.0)), 4) if u95_ld is not None else None,
            "lower_80": round(current_price * math.exp(-d80_ld), 4) if d80_ld is not None else None,
            "lower_95": round(current_price * math.exp(-max(d80_ld or 0.0, d95_ld or 0.0)), 4) if d95_ld is not None else None,
        }

    sig_up = _wavg(sigma_up_cands)
    sig_dn = _wavg(sigma_dn_cands)
    drift_tilt = _clamp(drift_tilt_num / drift_tilt_den, -0.06, 0.06) if drift_tilt_den > 0 else 0.0

    q_liqs = [m["q_liq"] for m in used_markets if m.get("q_liq") is not None]
    q_hors = [m["q_hor"] for m in used_markets if m.get("q_hor") is not None]
    q_sps = [m["q_spread"] for m in used_markets if m.get("q_spread") is not None]

    return {
        "horizon_days": horizon_days,
        "tier": tier,
        "scope": top_scope,
        "effective_weight": round(eff_weight, 4),
        "weight_breakdown": {
            "tier": tier,
            "q_liq_avg": round(float(np.mean(q_liqs)), 3) if q_liqs else None,
            "q_horizon_avg": round(float(np.mean(q_hors)), 3) if q_hors else None,
            "q_spread_avg": round(float(np.mean(q_sps)), 3) if q_sps else None,
        },
        "implied_bounds": implied_bounds,
        "upper_available": u80_ld is not None,
        "lower_available": d80_ld is not None,
        "sigma_pm_up": round(sig_up, 5) if sig_up is not None else None,
        "sigma_pm_dn": round(sig_dn, 5) if sig_dn is not None else None,
        "drift_tilt_log": round(drift_tilt, 5),
        "jump_var_up": round(min(0.015, jump_var_up), 6),
        "jump_var_dn": round(min(0.015, jump_var_dn), 6),
        "used_markets": used_markets[:6],
        "dropped_markets": parsed["dropped"][:6],
        "warnings": list(dict.fromkeys(warnings)),
        "proxy_diagnostics": proxy_diag,
    }
