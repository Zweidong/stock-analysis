# -*- coding: utf-8 -*-
"""
Automatic Optimal Trading Strategy Matcher (Strategy Router).

Scores all 20 built-in YAML strategies against a stock's live market regime,
100-pt trend state, 14-group institutional quant factors, K-line patterns,
fundamentals, Polymarket prediction-market odds, and social buzz, then
automatically selects the optimal primary strategy (plus optional complementary
strategy and ranked top candidates).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.strategy_loader import StrategySpec, load_all_strategies


REGIME_LABELS_ZH: Dict[str, str] = {
    "trending_up": "多头趋势",
    "trending_down": "空头下跌",
    "sideways": "横盘震荡",
    "volatile": "高波变盘",
    "sector_hot": "高热催化",
}

CATEGORY_LABELS_ZH: Dict[str, str] = {
    "trend": "趋势",
    "quant": "量化因子",
    "reversal": "反转",
    "pattern": "形态",
    "framework": "框架",
}


def _f(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


@dataclass
class StrategyCandidateScore:
    name: str
    display_name: str
    category: str
    fit_score: float
    regime_bonus: float
    signal_score: float
    confidence: str
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    market_regimes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "category": self.category,
            "category_zh": CATEGORY_LABELS_ZH.get(self.category, self.category),
            "fit_score": round(self.fit_score, 1),
            "regime_bonus": round(self.regime_bonus, 1),
            "signal_score": round(self.signal_score, 1),
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "market_regimes": list(self.market_regimes),
        }


@dataclass
class StrategyRoutingResult:
    mode: str  # "auto" | "manual" | "none"
    primary: Optional[StrategyCandidateScore]
    secondary: Optional[StrategyCandidateScore]
    detected_regime: str
    detected_regime_zh: str
    regime_weights: Dict[str, float]
    top_candidates: List[StrategyCandidateScore]
    all_candidates: List[StrategyCandidateScore]
    fallback_used: bool = False
    summary: str = ""
    feature_snapshot: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "detected_regime": self.detected_regime,
            "detected_regime_zh": self.detected_regime_zh,
            "regime_weights": {k: round(v, 2) for k, v in self.regime_weights.items()},
            "primary": self.primary.to_dict() if self.primary else None,
            "secondary": self.secondary.to_dict() if self.secondary else None,
            "top_candidates": [c.to_dict() for c in self.top_candidates],
            "fallback_used": self.fallback_used,
            "summary": self.summary,
            "feature_snapshot": self.feature_snapshot,
        }


# ============================================================
# Step 1: Extra K-line / Structural / Contextual Features
# ============================================================

def extract_routing_features(
    df: Optional[pd.DataFrame],
    trend_dict: Dict[str, Any],
    quant_dict: Dict[str, Any],
    realtime: Optional[Dict[str, Any]] = None,
    fundamentals: Optional[Dict[str, Any]] = None,
    chip: Optional[Dict[str, Any]] = None,
    capital_flow: Optional[Dict[str, Any]] = None,
    polymarket: Optional[Dict[str, Any]] = None,
    social_intel: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract normalized technical, K-line pattern, fundamental, and event features."""
    rt = realtime or {}
    fund = fundamentals or {}
    fin = fund.get("financial_report") or {}
    pm = polymarket or {}
    soc = social_intel or {}

    feats: Dict[str, Any] = {
        "bars": 0,
        "close": _f(trend_dict.get("current_price"), 0.0) or 0.0,
        "pct_chg": 0.0,
        "candle_body_pct": 0.0,
        "close_pos_in_range": 0.5,
        "lower_shadow_ratio": 0.0,
        "gap_pct": 0.0,
        "is_bullish_candle": False,
        "ma5_cross_ma10_recent": False,
        "ma10_cross_ma20_recent": False,
        "one_yang_three_yin_score": 0.0,
        "drawdown_20d_pct": 0.0,
        "prior_volume_dryup": False,
        "box_width_pct": None,
        "box_pos": None,  # 0.0 = bottom, 1.0 = top
        "box_top_touches": 0,
        "box_bottom_touches": 0,
        "fib_retracement": None,
        "swing_60d_amp_pct": None,
        "macd_bull_divergence": False,
        "macd_bear_divergence": False,
        "near_resistance_breakout": False,
        "dist_to_donchian_high_20_pct": None,
        # Realtime & turnover
        "turnover_rate": _f(rt.get("turnover_rate")),
        "rt_volume_ratio": _f(rt.get("volume_ratio")),
        "pe_ratio": _f(rt.get("pe_ratio")),
        "pb_ratio": _f(rt.get("pb_ratio")),
        # Fundamentals
        "revenue_growth_pct": _f(fin.get("revenue_growth_pct")),
        "earnings_growth_pct": _f(fin.get("earnings_growth_pct")),
        "gross_margin_pct": _f(fin.get("gross_margin_pct")),
        "roe_pct": _f(fin.get("roe_pct")),
        "operating_cash_flow": _f(fin.get("operating_cash_flow")),
        "net_profit_parent": _f(fin.get("net_profit_parent")),
        "analyst_target_mean": _f(fin.get("analyst_target_mean")),
        "analyst_upside_pct": None,
        # Chip & capital flow
        "chip_profit_ratio": _f((chip or {}).get("profit_ratio")),
        "chip_concentration_90": _f((chip or {}).get("concentration_90")),
        "main_net_inflow": _f((capital_flow or {}).get("main_net_inflow")),
        # Polymarket
        "pm_stock_active": bool(pm.get("enabled") and pm.get("scope") == "stock" and (pm.get("markets") or [])),
        "pm_stock_count": len(pm.get("markets") or []) if pm.get("scope") == "stock" else 0,
        "pm_risk_flag_count": len(pm.get("risk_flags") or []),
        "pm_max_1d_shift": 0.0,
        "pm_max_1w_shift": 0.0,
        # Social
        "social_active": bool(soc.get("enabled") and ((soc.get("reddit") or []) or (soc.get("tiktok") or []))),
        "social_posts_total": int((soc.get("stats") or {}).get("reddit_total", 0))
        + int((soc.get("stats") or {}).get("tiktok_total", 0)),
    }

    # Polymarket odds shift magnitude
    if feats["pm_stock_active"]:
        for m in pm.get("markets") or []:
            for o in (m.get("outcomes") or [])[:2]:
                d1 = abs(_f(o.get("delta_1d_pts"), 0.0) or 0.0)
                dw = abs(_f(o.get("delta_1w_pts"), 0.0) or 0.0)
                if d1 > feats["pm_max_1d_shift"]:
                    feats["pm_max_1d_shift"] = d1
                if dw > feats["pm_max_1w_shift"]:
                    feats["pm_max_1w_shift"] = dw

    # Analyst upside
    close_price = feats["close"]
    if close_price > 0 and feats["analyst_target_mean"] is not None:
        feats["analyst_upside_pct"] = round((feats["analyst_target_mean"] / close_price - 1.0) * 100.0, 2)

    # Donchian distance
    dh20 = _f(quant_dict.get("donchian_high_20"))
    if close_price > 0 and dh20 and dh20 > 0:
        feats["dist_to_donchian_high_20_pct"] = round((close_price / dh20 - 1.0) * 100.0, 2)

    # K-line DataFrame structural extraction
    if df is None or df.empty:
        return feats

    work = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    n = len(work)
    feats["bars"] = n
    if n < 2:
        return feats

    o = work["open"].to_numpy(dtype=float)
    h = work["high"].to_numpy(dtype=float)
    l = work["low"].to_numpy(dtype=float)
    c = work["close"].to_numpy(dtype=float)
    v = work["volume"].fillna(0.0).to_numpy(dtype=float) if "volume" in work.columns else np.zeros(n)

    last_o, last_h, last_l, last_c = o[-1], h[-1], l[-1], c[-1]
    prev_c = c[-2]
    if close_price <= 0:
        feats["close"] = float(last_c)
        close_price = float(last_c)

    if prev_c > 0:
        feats["pct_chg"] = round((last_c / prev_c - 1.0) * 100.0, 2)
        feats["gap_pct"] = round((last_o / prev_c - 1.0) * 100.0, 2)
    if last_o > 0:
        feats["candle_body_pct"] = round((last_c - last_o) / last_o * 100.0, 2)
    feats["is_bullish_candle"] = bool(last_c > last_o)
    bar_range = last_h - last_l
    if bar_range > 1e-9:
        feats["close_pos_in_range"] = round((last_c - last_l) / bar_range, 3)
        body_abs = max(abs(last_c - last_o), last_c * 0.002)
        lower_shadow = min(last_o, last_c) - last_l
        feats["lower_shadow_ratio"] = round(lower_shadow / body_abs, 2)

    # Recent MA golden cross check (within last 3 trading days)
    if n >= 23:
        s_c = pd.Series(c)
        ma5 = s_c.rolling(5).mean().to_numpy()
        ma10 = s_c.rolling(10).mean().to_numpy()
        ma20 = s_c.rolling(20).mean().to_numpy()
        for k in range(max(1, n - 3), n):
            if np.isfinite(ma5[k - 1]) and np.isfinite(ma10[k - 1]) and np.isfinite(ma5[k]) and np.isfinite(ma10[k]):
                if ma5[k - 1] <= ma10[k - 1] and ma5[k] > ma10[k]:
                    feats["ma5_cross_ma10_recent"] = True
            if np.isfinite(ma10[k - 1]) and np.isfinite(ma20[k - 1]) and np.isfinite(ma10[k]) and np.isfinite(ma20[k]):
                if ma10[k - 1] <= ma20[k - 1] and ma10[k] > ma20[k]:
                    feats["ma10_cross_ma20_recent"] = True

    # Exact 5-bar "一阳夹三阴" (One Yang Three Yin) pattern detector
    if n >= 6:
        o5, c5, v5 = o[-5:], c[-5:], v[-5:]
        l5 = l[-5:]
        body1_pct = (c5[0] - o5[0]) / o5[0] * 100.0 if o5[0] > 0 else 0.0
        cond_bar1 = c5[0] > o5[0] and body1_pct >= 1.8
        cond_mid_lows = all(l5[idx] >= o5[0] * 0.992 for idx in (1, 2, 3))
        cond_mid_bear_or_small = sum(
            1 for idx in (1, 2, 3) if (c5[idx] <= o5[idx] or abs(c5[idx] - o5[idx]) / max(o5[idx], 1e-6) < 0.012)
        ) >= 2
        cond_mid_inside = all(c5[idx] <= c5[0] * 1.01 and c5[idx] >= o5[0] * 0.995 for idx in (1, 2, 3))
        cond_mid_vol_shrink = (
            float(np.mean(v5[1:4])) < v5[0] * 0.85 if v5[0] > 0 else True
        )
        cond_bar5 = c5[4] > o5[4] and c5[4] > c5[0] * 0.998
        if cond_bar1 and cond_bar5:
            score_oyty = 0.45
            if cond_mid_lows:
                score_oyty += 0.20
            if cond_mid_bear_or_small:
                score_oyty += 0.15
            if cond_mid_inside:
                score_oyty += 0.10
            if cond_mid_vol_shrink:
                score_oyty += 0.10
            feats["one_yang_three_yin_score"] = round(score_oyty, 2)

    # 20-day drawdown & prior volume dryup (for bottom_volume)
    if n >= 20:
        high_20 = float(np.max(h[-20:]))
        low_recent_5 = float(np.min(l[-5:]))
        if high_20 > 0:
            feats["drawdown_20d_pct"] = round((low_recent_5 / high_20 - 1.0) * 100.0, 2)
        # Prior 20d resistance breakout check (excluding today)
        prev_high_20 = float(np.max(h[-21:-1])) if n >= 21 else float(np.max(h[-20:-1]))
        if prev_high_20 > 0 and last_c >= prev_high_20 * 0.995:
            feats["near_resistance_breakout"] = True
        if n >= 25 and float(np.mean(v[-25:-6])) > 0:
            prior_5_vol = float(np.mean(v[-6:-1]))
            base_vol = float(np.mean(v[-25:-6]))
            if prior_5_vol <= base_vol * 0.8:
                feats["prior_volume_dryup"] = True

    # 60-day Box Oscillation & Fibonacci swing structure
    win = min(n, 60)
    if win >= 25:
        w_h = h[-win:]
        w_l = l[-win:]
        w_c = c[-win:]
        # Use 95th / 5th percentile to resist single-bar outlier spikes
        box_top = float(np.percentile(w_h, 95))
        box_bot = float(np.percentile(w_l, 5))
        if box_bot > 0 and box_top > box_bot:
            width_pct = (box_top - box_bot) / box_bot * 100.0
            pos = (last_c - box_bot) / (box_top - box_bot)
            feats["box_width_pct"] = round(width_pct, 2)
            feats["box_pos"] = round(pos, 3)
            tol = (box_top - box_bot) * 0.12
            # Count distinct touch clusters (spaced >= 3 bars)
            top_touches, last_t = 0, -10
            bot_touches, last_b = 0, -10
            for idx in range(win):
                if w_h[idx] >= box_top - tol and idx - last_t >= 3:
                    top_touches += 1
                    last_t = idx
                if w_l[idx] <= box_bot + tol and idx - last_b >= 3:
                    bot_touches += 1
                    last_b = idx
            feats["box_top_touches"] = top_touches
            feats["box_bottom_touches"] = bot_touches

        swing_hi = float(np.max(w_h))
        swing_lo = float(np.min(w_l))
        if swing_lo > 0 and swing_hi > swing_lo:
            feats["swing_60d_amp_pct"] = round((swing_hi - swing_lo) / swing_lo * 100.0, 2)
            hi_idx = int(np.argmax(w_h))
            lo_idx = int(np.argmin(w_l))
            if hi_idx > lo_idx:
                # Upward swing followed by pullback retracement ratio
                feats["fib_retracement"] = round((swing_hi - last_c) / (swing_hi - swing_lo), 3)
            else:
                # Downward swing followed by rebound retracement ratio
                feats["fib_retracement"] = round((last_c - swing_lo) / (swing_hi - swing_lo), 3)

    # MACD price-histogram divergence check (20-bar window)
    if n >= 35:
        s_c = pd.Series(c)
        ema12 = s_c.ewm(span=12, adjust=False).mean()
        ema26 = s_c.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        bar = ((dif - dea) * 2.0).to_numpy()
        c_p1, c_p2 = c[-20:-10], c[-10:]
        b_p1, b_p2 = bar[-20:-10], bar[-10:]
        if float(np.min(c_p2)) < float(np.min(c_p1)) * 0.99 and float(np.min(b_p2)) > float(np.min(b_p1)) and float(np.min(b_p1)) < 0:
            feats["macd_bull_divergence"] = True
        if float(np.max(c_p2)) > float(np.max(c_p1)) * 1.01 and float(np.max(b_p2)) < float(np.max(b_p1)) and float(np.max(b_p1)) > 0:
            feats["macd_bear_divergence"] = True

    return feats


# ============================================================
# Step 2: Market Regime Classifier
# ============================================================

def detect_stock_regime(
    trend_dict: Dict[str, Any],
    quant_dict: Dict[str, Any],
    feats: Dict[str, Any],
) -> Tuple[str, Dict[str, float]]:
    """
    Classify the stock's current regime into weighted scores across the 5 canonical
    YAML market_regimes: trending_up, trending_down, sideways, volatile, sector_hot.
    """
    weights: Dict[str, float] = {
        "trending_up": 0.15,
        "trending_down": 0.10,
        "sideways": 0.15,
        "volatile": 0.10,
        "sector_hot": 0.05,
    }

    t_status = str(trend_dict.get("trend_status") or "")
    adx_regime = str(quant_dict.get("adx_regime") or "unknown")
    adx_dir = str(quant_dict.get("adx_direction") or "neutral")
    q_regime = str(quant_dict.get("quant_regime") or "")
    hv20 = _f(quant_dict.get("hv_20_annualized_pct"))
    atr_pct = _f(quant_dict.get("atr_pct"))
    roc20 = _f(quant_dict.get("roc_20_pct"))
    roc5 = _f(quant_dict.get("roc_5_pct"))
    turnover = feats.get("turnover_rate")
    vol_ratio = _f(trend_dict.get("volume_ratio_5d"), 1.0) or 1.0

    # Trend structure
    if t_status in ("强势多头", "多头排列"):
        weights["trending_up"] += 0.55 if t_status == "强势多头" else 0.45
    elif t_status == "弱势多头":
        weights["trending_up"] += 0.25
        weights["sideways"] += 0.20
    elif t_status in ("强势空头", "空头排列"):
        weights["trending_down"] += 0.55 if t_status == "强势空头" else 0.45
    elif t_status == "弱势空头":
        weights["trending_down"] += 0.25
        weights["sideways"] += 0.20
    else:
        weights["sideways"] += 0.40

    # ADX & quant regime
    if adx_regime == "strong_trend":
        if adx_dir == "bullish":
            weights["trending_up"] += 0.30
        elif adx_dir == "bearish":
            weights["trending_down"] += 0.30
    elif adx_regime == "range_bound":
        weights["sideways"] += 0.35

    if q_regime == "volatility_squeeze":
        weights["sideways"] += 0.20
        weights["volatile"] += 0.20
    elif q_regime == "oversold_rebound":
        weights["trending_down"] += 0.15
        weights["sideways"] += 0.15
    elif q_regime == "overbought_extension":
        weights["sector_hot"] += 0.25
        weights["volatile"] += 0.15

    # Volatility & event shocks
    if (hv20 is not None and hv20 >= 55.0) or (atr_pct is not None and atr_pct >= 4.5):
        weights["volatile"] += 0.35
    elif (hv20 is not None and hv20 >= 40.0) or (atr_pct is not None and atr_pct >= 3.2):
        weights["volatile"] += 0.18

    if abs(feats.get("pct_chg", 0.0)) >= 5.0 or abs(feats.get("gap_pct", 0.0)) >= 3.0:
        weights["volatile"] += 0.22
        weights["sector_hot"] += 0.15

    if feats.get("pm_stock_active") and (
        feats.get("pm_risk_flag_count", 0) > 0 or feats.get("pm_max_1w_shift", 0.0) >= 8.0
    ):
        weights["volatile"] += 0.28
        weights["sector_hot"] += 0.22

    # Hot / high-activity signals
    if (turnover is not None and turnover >= 5.0) or (vol_ratio >= 2.0 and (roc5 is not None and roc5 >= 6.0)):
        weights["sector_hot"] += 0.35
    if roc20 is not None and roc20 >= 18.0:
        weights["sector_hot"] += 0.20
        weights["trending_up"] += 0.10
    if feats.get("social_active") and feats.get("social_posts_total", 0) >= 8:
        weights["sector_hot"] += 0.20

    # Normalize to [0, 1] relative to max
    max_w = max(weights.values()) or 1.0
    norm_weights = {k: round(v / max_w, 3) for k, v in weights.items()}
    primary_regime = max(norm_weights.items(), key=lambda kv: kv[1])[0]
    return primary_regime, norm_weights


# ============================================================
# Step 3: Dedicated Fit Scorers for All 20 Built-in Strategies
# ============================================================

def _score_vcp_breakout(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    t_status = str(t.get("trend_status") or "")
    vcp = _f(q.get("vcp_contraction_ratio"))
    dist60 = _f(q.get("dist_from_high_60_pct"))
    roc60 = _f(q.get("roc_60_pct"))
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0
    close = _f(t.get("current_price"), 0.0) or 0.0
    ma20 = _f(t.get("ma20"), 0.0) or 0.0
    ma60 = _f(t.get("ma60"), 0.0) or 0.0

    # Stage-2 template
    if t_status in ("强势多头", "多头排列", "弱势多头") or (ma20 > 0 and close > ma20 and (ma60 <= 0 or close > ma60)):
        score += 18.0
        reasons.append(f"满足Stage-2上升模板（{t_status or '站上MA20/MA60'}）")
    else:
        score -= 22.0
        warnings.append("非多头Stage-2结构，不符合VCP前置模板")

    if roc60 is not None and roc60 > 0:
        score += 6.0

    # Distance from 60d high
    if dist60 is not None:
        if dist60 >= -8.0:
            score += 20.0
            reasons.append(f"紧贴60日高点（距高点 {dist60:+.1f}%）")
        elif dist60 >= -12.0:
            score += 13.0
            reasons.append(f"靠近60日高点右侧蓄势（{dist60:+.1f}%）")
        elif dist60 < -20.0:
            score -= 18.0
            warnings.append(f"距60日高点过远（{dist60:+.1f}%）")

    # VCP contraction ratio
    if vcp is not None:
        if vcp < 0.55:
            score += 30.0
            reasons.append(f"极度波动收敛（VCP收缩比 {vcp:.2f} < 0.55）")
        elif vcp < 0.70:
            score += 22.0
            reasons.append(f"波动逐级收敛（VCP收缩比 {vcp:.2f} < 0.70）")
        elif vcp > 1.05:
            score -= 15.0
            warnings.append(f"振幅反而扩张（VCP比 {vcp:.2f} > 1.05）")
    else:
        score -= 10.0

    # Pivot breakout or dry-up squeeze
    if (q.get("donchian_signal") == "breakout_20_high" or q.get("boll_squeeze_breakout")) and vol_r >= 1.4:
        score += 14.0
        reasons.append(f"放量突破枢轴点（5日量比 {vol_r:.2f}x）")
    elif (q.get("boll_squeeze") or q.get("boll_squeeze_prior")) and vol_r <= 0.85:
        score += 10.0
        reasons.append(f"布林收口叠加末端缩量（量比 {vol_r:.2f}x）")

    return _clamp(score), reasons, warnings


def _score_bollinger_squeeze(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    if not q.get("sufficient_data"):
        return 10.0, [], ["量化样本不足，无法评估布林带收口"]

    bw = _f(q.get("boll_bandwidth_pct"), 15.0) or 15.0
    prev_bw = _f(q.get("prev_boll_bandwidth_pct"))
    pct_b = _f(q.get("boll_pct_b"), 0.5) or 0.5
    vcp = _f(q.get("vcp_contraction_ratio"))
    adx = _f(q.get("adx_14"))
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0

    if q.get("boll_squeeze_breakout"):
        score += 56.0
        reasons.append(f"触发布林收口突破信号（%B={pct_b:.2f}, 前日BW={prev_bw or bw:.1f}%）")
        if vol_r >= 1.4 or q.get("obv_trend") == "rising":
            score += 18.0
            reasons.append("放量/OBV上行确认突破方向")
        if q.get("adx_direction") == "bullish":
            score += 10.0
            reasons.append("ADX多头方向配合趋势启动")
    elif q.get("boll_squeeze"):
        score += 38.0
        reasons.append(f"布林带宽极值收口蓄势（BW={bw:.1f}%）")
        if bw < 8.0:
            score += 10.0
            reasons.append("带宽低于8%极窄压缩区")
        if vcp is not None and vcp < 0.75:
            score += 10.0
            reasons.append(f"与VCP振幅收敛共振（{vcp:.2f}）")
        if adx is not None and adx < 25.0:
            score += 8.0
            reasons.append(f"ADX={adx:.1f} 低位蓄势待变盘")
    elif q.get("boll_squeeze_prior") or (prev_bw is not None and prev_bw < 8.0):
        score += 30.0
        reasons.append(f"前日处于布林收口（前BW={prev_bw:.1f}%），今日开始扩口")
        if pct_b >= 0.75 or pct_b <= 0.15:
            score += 14.0
    else:
        if bw > 22.0:
            score -= 10.0
            warnings.append(f"当前布林带宽较宽（{bw:.1f}%），未见收口形态")
        elif bw < 10.0:
            score += 16.0
            reasons.append(f"布林带宽偏窄（{bw:.1f}%），接近收口临界")

    return _clamp(score), reasons, warnings


def _score_turtle_donchian(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 12.0
    reasons: List[str] = []
    warnings: List[str] = []

    if not q.get("sufficient_data"):
        return 10.0, [], ["样本不足，无法计算唐奇安通道"]

    dc_sig = str(q.get("donchian_signal") or "inside")
    adx = _f(q.get("adx_14"))
    adx_dir = str(q.get("adx_direction") or "neutral")
    dist_dh20 = f.get("dist_to_donchian_high_20_pct")

    if dc_sig == "breakout_20_high":
        score += 46.0
        reasons.append("触发20日唐奇安高点突破（海龟System-1入场信号）")
        if adx_dir == "bullish":
            score += 14.0
            reasons.append(f"ADX方向看多（ADX={adx:.1f}）确认趋势突破" if adx else "ADX方向看多")
        if q.get("obv_trend") == "rising":
            score += 10.0
            reasons.append("OBV资金同步上行")
    elif dc_sig in ("breakdown_20_low", "breakdown_10_low") or q.get("atr_trailing_stop_breached"):
        score += 28.0
        exit_lbl = (
            "吊灯2xATR追踪止损跌破"
            if dc_sig == "inside"
            else (
                "跌破20日唐奇安低点"
                if dc_sig == "breakdown_20_low"
                else "跌破10日唐奇安低点"
            )
        )
        reasons.append(f"触发海龟趋势离场风控信号（{exit_lbl}）")
        if adx is not None and adx >= 25.0:
            score += 10.0
            reasons.append(f"强趋势环境（ADX={adx:.1f}）适合ATR通道风控")
    elif dist_dh20 is not None and -3.5 <= dist_dh20 <= 0.5 and str(t.get("trend_status") or "") in ("强势多头", "多头排列"):
        score += 32.0
        reasons.append(f"多头贴近20日唐奇安上沿（距突破 {abs(dist_dh20):.1f}%）")
        if adx is not None and adx >= 22.0 and adx_dir == "bullish":
            score += 14.0
            reasons.append(f"ADX={adx:.1f} 多头趋势强劲")
    else:
        if adx is not None and adx < 18.0:
            warnings.append(f"ADX={adx:.1f} 偏低，震荡市海龟通道易产生假突破")
            score -= 8.0

    return _clamp(score), reasons, warnings


def _score_rsi_mean_reversion(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 12.0
    reasons: List[str] = []
    warnings: List[str] = []

    adx = _f(q.get("adx_14"))
    adx_dir = str(q.get("adx_direction") or "neutral")
    rsi6 = _f(t.get("rsi_6"), 50.0) or 50.0
    rsi12 = _f(t.get("rsi_12"), 50.0) or 50.0
    mfi = _f(q.get("mfi_14"))
    kdj_j = _f(q.get("kdj_j"), 50.0) or 50.0
    kdj_st = str(q.get("kdj_status") or "neutral")
    pct_b = _f(q.get("boll_pct_b"), 0.5) or 0.5
    vwap_b = _f(q.get("vwap_bias_pct"))

    # Critical Regime Guard: strong bearish waterfall disables mean reversion!
    if adx is not None and adx >= 28.0 and adx_dir == "bearish":
        warnings.append(f"ADX={adx:.1f}强空头主跌浪，禁用逆势均值回归接飞刀")
        return 14.0, [], warnings

    if adx is not None and adx < 22.0:
        score += 18.0
        reasons.append(f"非强趋势环境（ADX={adx:.1f} < 22），适合均值回归")
    elif adx is not None and adx < 28.0:
        score += 8.0

    # Oversold extremes
    oversold_hits = 0
    if rsi6 < 30.0 or rsi12 < 32.0:
        score += 18.0
        oversold_hits += 1
        reasons.append(f"RSI进入超卖区（RSI6={rsi6:.1f}, RSI12={rsi12:.1f}）")
    if kdj_j < 15.0 or kdj_st == "oversold":
        score += 12.0
        oversold_hits += 1
        reasons.append(f"KDJ超卖（J={kdj_j:.1f}）")
    if mfi is not None and mfi <= 25.0:
        score += 10.0
        oversold_hits += 1
        reasons.append(f"MFI资金超卖（MFI14={mfi:.1f}）")
    if pct_b <= 0.12 or (vwap_b is not None and vwap_b <= -4.0):
        score += 14.0
        oversold_hits += 1
        reasons.append(f"价格显著偏离下轨/均值（%B={pct_b:.2f}）")

    # Right-side turning confirmation
    if kdj_st == "golden_cross_low":
        score += 18.0
        reasons.append("KDJ低位金叉确认右侧止跌拐点")
    if q.get("obv_divergence") == "bullish_divergence":
        score += 14.0
        reasons.append("OBV底背离共振")

    # Overbought range-bound mean reversion (sell/trim signal)
    if oversold_hits == 0 and adx is not None and adx < 22.0 and pct_b >= 0.92 and rsi6 >= 75.0:
        score += 24.0
        reasons.append(f"震荡市高位超买（%B={pct_b:.2f}, RSI6={rsi6:.1f}），关注向中轨回归")

    if oversold_hits == 0 and kdj_st != "golden_cross_low" and not (pct_b >= 0.92 and rsi6 >= 75.0):
        score = min(score, 32.0)

    return _clamp(score), reasons, warnings


def _score_momentum_quality(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    roc20 = _f(q.get("roc_20_pct"))
    roc60 = _f(q.get("roc_60_pct"))
    sharpe = _f(q.get("sharpe_60"))
    mdd = _f(q.get("max_drawdown_60_pct"))
    hv20 = _f(q.get("hv_20_annualized_pct"))
    vwap_b = _f(q.get("vwap_bias_pct"))
    mfi = _f(q.get("mfi_14"))

    if roc20 is None or roc60 is None:
        return 18.0, [], ["历史不足60日，动量低波因子样本受限"]

    if roc20 > 0 and roc60 > 0:
        score += 16.0
        reasons.append(f"中短期动量同向为正（ROC20={roc20:+.1f}%, ROC60={roc60:+.1f}%）")
    elif roc20 < -5.0:
        score -= 20.0
        warnings.append(f"中期动量转负（ROC20={roc20:+.1f}%）")

    if sharpe is not None:
        if sharpe >= 1.5:
            score += 18.0
            reasons.append(f"60日夏普比率优异（Sharpe={sharpe:.2f}）")
        elif sharpe >= 1.0:
            score += 12.0
            reasons.append(f"风险调整收益良好（Sharpe={sharpe:.2f}）")
        elif sharpe < 0.0:
            score -= 14.0

    if mdd is not None and hv20 is not None:
        if mdd >= -15.0 and hv20 <= 42.0:
            score += 18.0
            reasons.append(f"低波稳健机构结构（60日最大回撤 {mdd:.1f}%, HV20={hv20:.1f}%）")
        elif mdd < -25.0 or hv20 > 65.0:
            score -= 18.0
            warnings.append(f"高波大回撤（回撤 {mdd:.1f}%, HV20={hv20:.1f}%），不符合低波质量约束")

    if vwap_b is not None and 0.0 <= vwap_b <= 5.0 and q.get("obv_trend") == "rising":
        score += 12.0
        reasons.append(f"站稳VWAP20上方（偏离 {vwap_b:+.1f}%）且OBV上行")
    if mfi is not None and 50.0 <= mfi <= 78.0:
        score += 5.0

    return _clamp(score), reasons, warnings


def _score_bull_trend(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 22.0
    reasons: List[str] = []
    warnings: List[str] = []

    t_status = str(t.get("trend_status") or "")
    bias5 = _f(t.get("bias_ma5"), 0.0) or 0.0
    strength = _f(t.get("trend_strength"), 50.0) or 50.0
    macd_st = str(t.get("macd_status") or "")

    if t_status == "强势多头":
        score += 32.0
        reasons.append("强势多头排列（MA5>MA10>MA20发散上行）")
    elif t_status == "多头排列":
        score += 28.0
        reasons.append("标准多头排列（MA5>MA10>MA20）")
    elif t_status == "弱势多头":
        score += 14.0
        reasons.append("弱势多头初成，需观察均线修复")
    elif t_status in ("空头排列", "强势空头"):
        score -= 18.0
        warnings.append(f"当前为{t_status}，不满足多头趋势做多前提")

    if -2.0 <= bias5 <= 4.5:
        score += 10.0
        reasons.append(f"MA5乖离率健康（{bias5:+.2f}%），处于不追高区间")
    elif bias5 > 7.5:
        score -= 8.0
        warnings.append(f"MA5乖离率过高（{bias5:+.2f}%）")

    if macd_st in ("零轴上金叉", "金叉", "多头", "上穿零轴"):
        score += 8.0
    if strength >= 70:
        score += 6.0

    return _clamp(score), reasons, warnings


def _score_shrink_pullback(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    t_status = str(t.get("trend_status") or "")
    vol_st = str(t.get("volume_status") or "")
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0
    bias5 = _f(t.get("bias_ma5"), 0.0) or 0.0
    bias10 = _f(t.get("bias_ma10"), 0.0) or 0.0
    sup5 = bool(t.get("support_ma5"))
    sup10 = bool(t.get("support_ma10"))

    if t_status in ("强势多头", "多头排列"):
        score += 24.0
        reasons.append(f"上升趋势完好（{t_status}）")
    elif t_status == "弱势多头":
        score += 12.0
    else:
        warnings.append("非多头上升趋势，缩量回踩前提不成立")
        return 15.0, [], warnings

    # Shrink volume check
    if vol_st == "缩量回调" or vol_r <= 0.72:
        score += 32.0
        reasons.append(f"回调显著缩量（5日量比 {vol_r:.2f}x，{vol_st}）")
    elif vol_r <= 0.85 and f.get("pct_chg", 0.0) <= 0.5:
        score += 18.0
        reasons.append(f"温和缩量整理（5日量比 {vol_r:.2f}x）")
    else:
        score -= 14.0
        warnings.append(f"未见明显缩量回调特征（量比 {vol_r:.2f}x）")

    # Pullback to MA5 / MA10 support
    if sup5 or (-1.2 <= bias5 <= 1.8):
        score += 24.0
        reasons.append(f"精准回踩MA5支撑（乖离 {bias5:+.2f}%）")
    elif sup10 or (-2.0 <= bias10 <= 2.2):
        score += 20.0
        reasons.append(f"回踩MA10支撑附近（MA10乖离 {bias10:+.2f}%）")
    elif bias5 > 4.0:
        score -= 12.0

    # Chip bonus (A-share)
    prof = f.get("chip_profit_ratio")
    if prof is not None and 0.50 <= prof <= 0.82:
        score += 6.0
        reasons.append(f"筹码获利比例健康（{prof * 100:.0f}%）")

    return _clamp(score), reasons, warnings


def _score_ma_golden_cross(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    c5_10 = bool(f.get("ma5_cross_ma10_recent"))
    c10_20 = bool(f.get("ma10_cross_ma20_recent"))
    macd_st = str(t.get("macd_status") or "")
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0
    bias5 = _f(t.get("bias_ma5"), 0.0) or 0.0

    if not c5_10 and not c10_20 and macd_st not in ("零轴上金叉", "金叉", "上穿零轴"):
        return 14.0, [], ["近3日未触发均线金叉或MACD金叉信号"]

    if c5_10 and c10_20:
        score += 44.0
        reasons.append("近3日触发 MA5/MA10 与 MA10/MA20 双重金叉")
    elif c5_10:
        score += 34.0
        reasons.append("近3日触发 MA5 上穿 MA10 金叉")
    elif c10_20:
        score += 36.0
        reasons.append("近3日触发 MA10 上穿 MA20 中期金叉")

    if macd_st == "零轴上金叉":
        score += 18.0
        reasons.append("MACD零轴上方金叉共振")
    elif macd_st in ("金叉", "上穿零轴"):
        score += 12.0
        reasons.append(f"MACD {macd_st}确认")

    if vol_r >= 1.2:
        score += 10.0
        reasons.append(f"量能放大确认（5日量比 {vol_r:.2f}x）")
    if 0.0 <= bias5 < 5.0:
        score += 6.0
    elif bias5 >= 6.0:
        score -= 10.0
        warnings.append(f"金叉后乖离偏大（{bias5:+.2f}%）")

    return _clamp(score), reasons, warnings


def _score_volume_breakout(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    vol_r = max(_f(t.get("volume_ratio_5d"), 0.0) or 0.0, _f(f.get("rt_volume_ratio"), 0.0) or 0.0)
    pct = f.get("pct_chg", 0.0)
    close_pos = f.get("close_pos_in_range", 0.5)
    bias5 = _f(t.get("bias_ma5"), 0.0) or 0.0
    dc_sig = str(q.get("donchian_signal") or "inside")
    near_res = bool(f.get("near_resistance_breakout"))

    if vol_r >= 2.0 and pct > 1.5:
        score += 34.0
        reasons.append(f"显著放量上涨（量比 {vol_r:.2f}x, 涨幅 {pct:+.2f}%）")
    elif vol_r >= 1.6 and pct > 1.5:
        score += 20.0
        reasons.append(f"温和放量上攻（量比 {vol_r:.2f}x）")
    else:
        return 14.0, [], [f"未满足放量突破量能条件（量比 {vol_r:.2f}x, 涨跌 {pct:+.2f}%）"]

    if dc_sig == "breakout_20_high" or near_res:
        score += 28.0
        reasons.append("收盘站上/突破20日阻力位")
    else:
        score += 4.0

    if close_pos >= 0.70:
        score += 12.0
        reasons.append(f"收盘位于当日振幅上沿（{close_pos * 100:.0f}%位置），多头承接强")
    if bias5 <= 5.5:
        score += 8.0
    elif bias5 > 8.0:
        score -= 10.0
        warnings.append(f"突破后MA5乖离率达 {bias5:+.2f}%，注意短线追高风险")

    return _clamp(score), reasons, warnings


def _score_one_yang_three_yin(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    pat = float(f.get("one_yang_three_yin_score") or 0.0)
    if pat < 0.65:
        return 8.0, [], ["近5根K线未形成一阳夹三阴结构"]

    score = 48.0 + pat * 35.0
    reasons = [f"近5日K线精准命中「一阳夹三阴」整理突破形态（形态匹配度 {pat * 100:.0f}%）"]
    warnings: List[str] = []
    t_status = str(t.get("trend_status") or "")
    if t_status in ("强势多头", "多头排列"):
        score += 14.0
        reasons.append(f"叠加{t_status}背景，延续胜率高")
    elif t_status in ("空头排列", "强势空头"):
        score -= 18.0
        warnings.append("大趋势仍为空头，形态可靠性降低")
    return _clamp(score), reasons, warnings


def _score_bottom_volume(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    t_status = str(t.get("trend_status") or "")
    dd20 = float(f.get("drawdown_20d_pct") or 0.0)
    dist60 = _f(q.get("dist_from_high_60_pct"), 0.0) or 0.0
    vol_r = max(_f(t.get("volume_ratio_5d"), 0.0) or 0.0, _f(f.get("rt_volume_ratio"), 0.0) or 0.0)

    # Requires extended decline + massive volume surge
    deep_decline = dd20 <= -12.0 or dist60 <= -18.0
    if not deep_decline or vol_r < 2.2:
        return 12.0, [], ["未同时满足深度下跌与底部巨量（>2.2x均量）反转条件"]

    score += 24.0
    reasons.append(f"经历持续深幅回调（20日回撤 {dd20:.1f}%, 距60日高点 {dist60:.1f}%）")
    if t_status in ("空头排列", "强势空头", "弱势空头"):
        score += 12.0

    if vol_r >= 3.0:
        score += 28.0
        reasons.append(f"底部放巨量异动（量比 {vol_r:.2f}x ≥ 3.0x）")
    else:
        score += 18.0
        reasons.append(f"底部显著放量（量比 {vol_r:.2f}x）")

    if f.get("prior_volume_dryup"):
        score += 10.0
        reasons.append("放量前经历地量萎缩阶段")

    if f.get("is_bullish_candle"):
        score += 12.0
        reasons.append("当日收阳企稳")
    elif f.get("lower_shadow_ratio", 0.0) >= 1.5:
        score += 10.0
        reasons.append("出现长下影线承接")
    else:
        score -= 18.0
        warnings.append("放量但收阴，警惕恐慌杀跌而非企稳")

    return _clamp(score), reasons, warnings


def _score_box_oscillation(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 12.0
    reasons: List[str] = []
    warnings: List[str] = []

    adx = _f(q.get("adx_14"))
    width = f.get("box_width_pct")
    pos = f.get("box_pos")
    t_touches = int(f.get("box_top_touches") or 0)
    b_touches = int(f.get("box_bottom_touches") or 0)
    roc20 = _f(q.get("roc_20_pct"))
    t_status = str(t.get("trend_status") or "")

    if adx is not None and adx >= 28.0:
        warnings.append(f"ADX={adx:.1f} 处于强单边趋势，不宜按箱体震荡操作")
        return 14.0, [], warnings

    if t_status == "盘整" or (adx is not None and adx < 20.0):
        score += 26.0
        reasons.append(f"无明显单边趋势（{t_status or '震荡'}, ADX={adx:.1f}）" if adx else "均线缠绕横盘震荡")
    elif adx is not None and adx < 25.0:
        score += 12.0

    if width is not None and 6.0 <= width <= 26.0:
        score += 18.0
        reasons.append(f"60日箱体区间清晰（箱体宽度 {width:.1f}%）")
    elif width is not None and width < 5.0:
        warnings.append(f"箱体宽度仅 {width:.1f}%，波段空间过窄")

    if t_touches >= 2 and b_touches >= 2:
        score += 16.0
        reasons.append(f"箱顶触碰 {t_touches} 次、箱底触碰 {b_touches} 次，边界有效")

    if pos is not None:
        if pos <= 0.25:
            score += 16.0
            reasons.append(f"现价位于箱底支撑区（箱体 {pos * 100:.0f}% 分位）")
        elif pos >= 0.78:
            score += 14.0
            reasons.append(f"现价逼近箱顶压力区（箱体 {pos * 100:.0f}% 分位），适合高抛风控")
        elif 0.35 <= pos <= 0.65:
            score += 4.0

    if roc20 is not None and abs(roc20) <= 8.0:
        score += 6.0

    return _clamp(score), reasons, warnings


def _score_chan_theory(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 16.0
    reasons: List[str] = []
    warnings: List[str] = []

    obv_div = str(q.get("obv_divergence") or "none")
    macd_bull_div = bool(f.get("macd_bull_divergence"))
    macd_bear_div = bool(f.get("macd_bear_divergence"))
    swing_amp = f.get("swing_60d_amp_pct")
    macd_st = str(t.get("macd_status") or "")

    if macd_bull_div or obv_div == "bullish_divergence":
        score += 34.0
        reasons.append("出现MACD/OBV底背驰结构（缠论一买高优先级信号）")
    elif macd_bear_div or obv_div == "bearish_divergence":
        score += 32.0
        reasons.append("出现MACD/OBV顶背驰结构（缠论一卖风控信号）")

    if swing_amp is not None and swing_amp >= 20.0:
        score += 14.0
        reasons.append(f"60日波动振幅 {swing_amp:.1f}%，具备清晰中枢与笔段结构")

    if macd_st in ("金叉", "零轴上金叉", "死叉"):
        score += 10.0
        reasons.append(f"MACD拐点（{macd_st}）配合中枢买卖点确认")

    if f.get("bars", 0) < 40:
        score -= 12.0
        warnings.append("日线样本较短，中枢划分置信度受限")

    return _clamp(score), reasons, warnings


def _score_wave_theory(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 14.0
    reasons: List[str] = []
    warnings: List[str] = []

    if f.get("bars", 0) < 55:
        return 12.0, [], ["K线长度不足60日，波浪计数依据不足"]

    swing_amp = f.get("swing_60d_amp_pct")
    fib = f.get("fib_retracement")
    roc60 = _f(q.get("roc_60_pct"))

    if swing_amp is not None and swing_amp >= 22.0:
        score += 18.0
        reasons.append(f"60日波段振幅达 {swing_amp:.1f}%，具备清晰推动/调整浪结构")
    else:
        return 16.0, [], ["波段振幅偏小，浪型结构不显著"]

    if fib is not None and 0.35 <= fib <= 0.65:
        score += 28.0
        reasons.append(f"处于60日波段黄金分割回调区（回撤 {fib * 100:.1f}%，对应0.382-0.618区间）")
    elif roc60 is not None and roc60 >= 30.0 and (f.get("macd_bear_divergence") or q.get("obv_divergence") == "bearish_divergence"):
        score += 24.0
        reasons.append(f"60日累计大涨 {roc60:+.1f}% 叠加顶背离，疑似第5浪末端")

    if str(t.get("trend_status") or "") in ("强势多头", "多头排列", "空头排列", "强势空头"):
        score += 8.0

    return _clamp(score), reasons, warnings


def _score_growth_quality(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    rev_g = f.get("revenue_growth_pct")
    earn_g = f.get("earnings_growth_pct")
    roe = f.get("roe_pct")
    gm = f.get("gross_margin_pct")
    ocf = f.get("operating_cash_flow")
    pe = f.get("pe_ratio")

    avail = sum(1 for x in (rev_g, earn_g, roe, gm, ocf) if x is not None)
    if avail < 2:
        return 10.0, [], ["缺少核心财报成长指标，无法启用成长质量策略"]

    score = 18.0
    reasons: List[str] = []
    warnings: List[str] = []

    if rev_g is not None and rev_g >= 15.0:
        score += 18.0
        reasons.append(f"营收高增长（同比 {rev_g:+.1f}%）")
    if earn_g is not None and earn_g >= 15.0:
        score += 18.0
        reasons.append(f"利润高增长（同比 {earn_g:+.1f}%）")
    elif rev_g is not None and rev_g >= 15.0 and earn_g is not None and earn_g < 0:
        score += 12.0
        reasons.append(f"出现增收不增利分化（营收 {rev_g:+.1f}% vs 净利 {earn_g:+.1f}%），需成长质量核验")

    if roe is not None and roe >= 15.0:
        score += 14.0
        reasons.append(f"高ROE盈利质量（ROE={roe:.1f}%）")
    if gm is not None and gm >= 40.0:
        score += 6.0
    if ocf is not None and ocf > 0:
        score += 8.0
        reasons.append("经营现金流为正")
    if pe is not None and pe > 50.0 and earn_g is not None and earn_g < 10.0:
        score += 10.0
        reasons.append(f"高估值（PE={pe:.1f}）叠加增速放缓，适合评估成长失速风险")

    # Moderate when stock is in severe short-term bear collapse (better handled by event/repricing)
    if str(t.get("trend_status") or "") in ("空头排列", "强势空头"):
        adx = _f(q.get("adx_14"), 0.0) or 0.0
        score -= 18.0 if (adx >= 30.0 and q.get("adx_direction") == "bearish") else 12.0
        warnings.append("技术面空头排列，基本面成长尚未获得右侧资金确认")

    return _clamp(score), reasons, warnings


def _score_event_driven(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    pm_active = bool(f.get("pm_stock_active"))
    pm_risks = int(f.get("pm_risk_flag_count") or 0)
    pm_1d = float(f.get("pm_max_1d_shift") or 0.0)
    pm_1w = float(f.get("pm_max_1w_shift") or 0.0)
    pct = abs(float(f.get("pct_chg") or 0.0))
    gap = abs(float(f.get("gap_pct") or 0.0))
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0

    if pm_active:
        score += 30.0
        reasons.append(f"存在 {f.get('pm_stock_count', 1)} 个个股直接Polymarket事件盘口")
        if pm_risks > 0:
            score += 26.0
            reasons.append(f"触发 {pm_risks} 项高风险预测市场事件预警")
        if pm_1w >= 10.0 or pm_1d >= 5.0:
            score += 22.0
            reasons.append(f"预测市场赔率剧烈异动（1日最大 {pm_1d:.1f}pct / 1周最大 {pm_1w:.1f}pct）")
        elif pm_1w >= 4.0:
            score += 10.0

    if gap >= 3.0 or (pct >= 5.0 and vol_r >= 1.8):
        score += 24.0
        reasons.append(f"出现跳空/事件级异动（涨跌 {f.get('pct_chg'):+.1f}%, 跳空 {f.get('gap_pct'):+.1f}%, 量比 {vol_r:.2f}x）")

    if f.get("social_active") and f.get("social_posts_total", 0) >= 8:
        score += 10.0
        reasons.append(f"跨平台社媒事件讨论度高（{f.get('social_posts_total')} 条）")

    if not reasons:
        warnings.append("暂未检测到显著事件盘口或跳空放量催化")

    return _clamp(score), reasons, warnings


def _score_expectation_repricing(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 12.0
    reasons: List[str] = []
    warnings: List[str] = []

    upside = f.get("analyst_upside_pct")
    pe = f.get("pe_ratio")
    rev_g = f.get("revenue_growth_pct")
    earn_g = f.get("earnings_growth_pct")
    roc20 = _f(q.get("roc_20_pct"))
    roc60 = _f(q.get("roc_60_pct"))
    pm_1w = float(f.get("pm_max_1w_shift") or 0.0)

    if upside is not None and abs(upside) >= 25.0:
        score += 24.0
        reasons.append(f"现价与分析师目标均价存在显著预期差（潜在空间 {upside:+.1f}%）")
    elif upside is not None and abs(upside) >= 15.0:
        score += 12.0

    # Valuation vs growth divergence (deep value + hyper growth OR bubble + shrinking)
    if pe is not None and pe > 0:
        if pe <= 22.0 and ((rev_g is not None and rev_g >= 25.0) or (earn_g is not None and earn_g >= 25.0)):
            score += 22.0
            reasons.append(f"低估值高成长显著错配（PE={pe:.1f}x, 营收增速 {rev_g or 0:+.1f}%），存在估值重估预期差")
        elif pe >= 45.0 and earn_g is not None and earn_g < 0:
            score += 20.0
            reasons.append(f"高估值遭遇盈利负增长（PE={pe:.1f}x, 净利 {earn_g:+.1f}%），面临下修重估")

    if pm_1w >= 8.0:
        score += 18.0
        reasons.append(f"Polymarket 1周赔率重定价达 {pm_1w:.1f}pct")

    if roc20 is not None and roc60 is not None and (roc20 * roc60 < 0) and abs(roc20) >= 10.0:
        score += 14.0
        reasons.append(f"20日与60日走势出现方向切换（ROC20={roc20:+.1f}% vs ROC60={roc60:+.1f}%）")

    if not reasons:
        warnings.append("估值、预期与趋势未呈现明显预期差重估特征")

    return _clamp(score), reasons, warnings


def _score_emotion_cycle(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 10.0
    reasons: List[str] = []
    warnings: List[str] = []

    turnover = f.get("turnover_rate")
    bias5 = _f(t.get("bias_ma5"), 0.0) or 0.0
    rsi6 = _f(t.get("rsi_6"), 50.0) or 50.0
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0
    dist60 = _f(q.get("dist_from_high_60_pct"), 0.0) or 0.0

    # Euphoria / overheating top
    hot_hits = 0
    if turnover is not None and turnover >= 8.0:
        score += 28.0
        hot_hits += 1
        reasons.append(f"高换手过热信号（换手率 {turnover:.1f}% ≥ 8%）")
    if bias5 >= 7.5 and rsi6 >= 78.0:
        score += 22.0
        hot_hits += 1
        reasons.append(f"情绪亢奋高位乖离（MA5乖离 {bias5:+.1f}%, RSI6={rsi6:.1f}）")
    if q.get("quant_regime") == "overbought_extension":
        score += 16.0
        hot_hits += 1
        reasons.append("多因子判定高位超买延伸区")
    if vol_r >= 2.5 and bias5 >= 5.0:
        score += 12.0
        hot_hits += 1
        reasons.append(f"高位脉冲放量（量比 {vol_r:.2f}x）")

    # Panic / freezing bottom
    cold_hits = 0
    if hot_hits == 0:
        if turnover is not None and 0 < turnover <= 0.6:
            score += 22.0
            cold_hits += 1
            reasons.append(f"极度冷淡换手（换手率 {turnover:.2f}%），疑似情绪冰点")
        if vol_r <= 0.55 and dist60 <= -20.0:
            score += 24.0
            cold_hits += 1
            reasons.append(f"深跌后极度缩量（量比 {vol_r:.2f}x, 距高点 {dist60:.1f}%）")
        if rsi6 <= 25.0 and dist60 <= -20.0:
            score += 16.0
            cold_hits += 1

    if f.get("social_active") and f.get("social_posts_total", 0) >= 10:
        score += 12.0
        reasons.append(f"社媒散户讨论高度活跃（{f.get('social_posts_total')} 条）")

    if hot_hits == 0 and cold_hits == 0:
        warnings.append("当前情绪指标平稳，未达极度狂热或极度恐慌区")

    return _clamp(score), reasons, warnings


def _score_dragon_head(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 8.0
    reasons: List[str] = []
    warnings: List[str] = []

    t_status = str(t.get("trend_status") or "")
    roc20 = _f(q.get("roc_20_pct"), 0.0) or 0.0
    roc5 = _f(q.get("roc_5_pct"), 0.0) or 0.0
    dist60 = _f(q.get("dist_from_high_60_pct"), -50.0) or -50.0
    turnover = f.get("turnover_rate")
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0

    if t_status not in ("强势多头", "多头排列") or roc20 < 10.0:
        return 12.0, [], ["未处于强势多头领涨状态，不符合龙头战法"]

    score += 22.0
    reasons.append(f"强势多头主升领涨（20日涨幅 {roc20:+.1f}%）")
    if roc20 >= 20.0 or roc5 >= 10.0:
        score += 18.0
        reasons.append(f"短期加速动量强劲（5日 {roc5:+.1f}%）")
    if dist60 >= -5.0:
        score += 14.0
        reasons.append(f"紧贴60日新高（{dist60:+.1f}%）")
    if (turnover is not None and turnover >= 5.0) or vol_r >= 1.5:
        score += 18.0
        reasons.append("换手/量能高度活跃，资金抱团明显")
    if (_f(q.get("adx_14"), 0.0) or 0.0) >= 25.0 and q.get("adx_direction") == "bullish":
        score += 10.0

    return _clamp(score), reasons, warnings


def _score_hot_theme(t: Dict[str, Any], q: Dict[str, Any], f: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 8.0
    reasons: List[str] = []
    warnings: List[str] = []

    roc5 = _f(q.get("roc_5_pct"), 0.0) or 0.0
    hv20 = _f(q.get("hv_20_annualized_pct"), 0.0) or 0.0
    turnover = f.get("turnover_rate")
    vol_r = _f(t.get("volume_ratio_5d"), 1.0) or 1.0

    if roc5 >= 6.0 and (vol_r >= 1.6 or (turnover is not None and turnover >= 4.0)):
        score += 34.0
        reasons.append(f"短期资金脉冲活跃（5日涨 {roc5:+.1f}%, 量比 {vol_r:.2f}x）")
    if hv20 >= 45.0 and roc5 > 3.0:
        score += 14.0
        reasons.append(f"高弹性题材特征（年化波动率 {hv20:.1f}%）")
    if f.get("social_active") and f.get("social_posts_total", 0) >= 8:
        score += 16.0
        reasons.append("社媒热点讨论度攀升")
    if f.get("pm_stock_active") and roc5 >= 4.0:
        score += 12.0

    if not reasons:
        warnings.append("短期交投热度不足，暂非热点题材驱动")

    return _clamp(score), reasons, warnings


STRATEGY_SCORERS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Tuple[float, List[str], List[str]]]] = {
    "vcp_breakout": _score_vcp_breakout,
    "bollinger_squeeze": _score_bollinger_squeeze,
    "turtle_donchian": _score_turtle_donchian,
    "rsi_mean_reversion": _score_rsi_mean_reversion,
    "momentum_quality": _score_momentum_quality,
    "bull_trend": _score_bull_trend,
    "shrink_pullback": _score_shrink_pullback,
    "ma_golden_cross": _score_ma_golden_cross,
    "volume_breakout": _score_volume_breakout,
    "one_yang_three_yin": _score_one_yang_three_yin,
    "bottom_volume": _score_bottom_volume,
    "box_oscillation": _score_box_oscillation,
    "chan_theory": _score_chan_theory,
    "wave_theory": _score_wave_theory,
    "growth_quality": _score_growth_quality,
    "event_driven": _score_event_driven,
    "expectation_repricing": _score_expectation_repricing,
    "emotion_cycle": _score_emotion_cycle,
    "dragon_head": _score_dragon_head,
    "hot_theme": _score_hot_theme,
}


# Regime alignment corrections where upstream YAML metadata differs from instructions
STRATEGY_REGIME_OVERRIDES: Dict[str, List[str]] = {
    "shrink_pullback": ["trending_up", "sideways"],
    "one_yang_three_yin": ["trending_up", "sideways"],
}


# ============================================================
# Step 4: Main Auto-Matcher Entry Point
# ============================================================

def match_optimal_strategies(
    df: Optional[pd.DataFrame],
    trend_dict: Dict[str, Any],
    quant_dict: Optional[Dict[str, Any]] = None,
    realtime: Optional[Dict[str, Any]] = None,
    fundamentals: Optional[Dict[str, Any]] = None,
    chip: Optional[Dict[str, Any]] = None,
    capital_flow: Optional[Dict[str, Any]] = None,
    polymarket: Optional[Dict[str, Any]] = None,
    social_intel: Optional[Dict[str, Any]] = None,
    strategies_dir: Optional[Path] = None,
    top_k: int = 3,
    mode: str = "auto",
) -> StrategyRoutingResult:
    """
    Evaluate all loaded YAML strategies and return the optimal strategy selection,
    complementary secondary angle, detected market regime, and top-K candidates.
    """
    specs = load_all_strategies(strategies_dir)
    q_dict = quant_dict if quant_dict is not None else (trend_dict.get("quant_factors") or {})

    feats = extract_routing_features(
        df=df,
        trend_dict=trend_dict,
        quant_dict=q_dict,
        realtime=realtime,
        fundamentals=fundamentals,
        chip=chip,
        capital_flow=capital_flow,
        polymarket=polymarket,
        social_intel=social_intel,
    )
    detected_regime, regime_weights = detect_stock_regime(trend_dict, q_dict, feats)

    candidates: List[StrategyCandidateScore] = []
    for name, spec in specs.items():
        scorer = STRATEGY_SCORERS.get(name)
        if scorer is not None:
            sig_score, reasons, warnings = scorer(trend_dict, q_dict, feats)
        else:
            # Generic fallback for any future user-added custom YAML strategy
            sig_score, reasons, warnings = 35.0, ["自定义策略（按市场状态匹配）"], []

        effective_regimes = STRATEGY_REGIME_OVERRIDES.get(name, spec.market_regimes)

        # Regime alignment bonus (0 to 14 pts)
        if effective_regimes:
            best_reg_w = max(regime_weights.get(r, 0.0) for r in effective_regimes)
            regime_bonus = best_reg_w * 14.0
        else:
            regime_bonus = 6.0

        # Gentle tie-breaker from YAML default_priority (smaller number = slightly higher tie priority, max ~2.5 pts)
        prio_tie = max(0.0, (120.0 - float(spec.default_priority)) / 50.0)

        # Combine: only apply full regime bonus if strategy has actual positive signal relevance
        if sig_score <= 18.0:
            fit_score = sig_score + regime_bonus * 0.25
        else:
            fit_score = sig_score * 0.85 + regime_bonus + prio_tie
        fit_score = _clamp(fit_score, 0.0, 100.0)

        conf = "高" if fit_score >= 75.0 else ("中" if fit_score >= 55.0 else "低")
        candidates.append(
            StrategyCandidateScore(
                name=spec.name,
                display_name=spec.display_name,
                category=spec.category,
                fit_score=fit_score,
                regime_bonus=regime_bonus,
                signal_score=sig_score,
                confidence=conf,
                reasons=reasons,
                warnings=warnings,
                market_regimes=list(effective_regimes),
            )
        )

    candidates.sort(key=lambda c: (c.fit_score, c.signal_score), reverse=True)

    fallback_used = False
    primary = candidates[0] if candidates else None
    if primary is None or primary.fit_score < 42.0:
        fallback_used = True
        # Intelligent regime-aware fallback instead of blindly ignoring regime
        fallback_name = (
            "box_oscillation"
            if detected_regime == "sideways" and "box_oscillation" in specs
            else ("bull_trend" if "bull_trend" in specs else (primary.name if primary else ""))
        )
        fb = next((c for c in candidates if c.name == fallback_name), primary)
        if fb is not None:
            fb.reasons = list(fb.reasons) + [
                f"当前各专项形态信号均偏弱（最高分 {primary.fit_score:.1f}），按{REGIME_LABELS_ZH.get(detected_regime, detected_regime)}状态安全回退至基准策略"
            ]
            fb.confidence = "低"
            primary = fb

    # Optional complementary secondary strategy (different category & strong fit >= 60)
    secondary: Optional[StrategyCandidateScore] = None
    if primary is not None:
        for c in candidates:
            if c.name != primary.name and c.category != primary.category and c.fit_score >= 60.0:
                secondary = c
                break

    top_list = candidates[: max(1, top_k)]
    if primary is not None and all(c.name != primary.name for c in top_list):
        top_list = [primary] + top_list[: max(0, top_k - 1)]

    regime_zh = REGIME_LABELS_ZH.get(detected_regime, detected_regime)
    if primary is not None:
        top_reason = primary.reasons[0] if primary.reasons else "综合市场状态与多因子适配度最高"
        summary = (
            f"市场状态识别为【{regime_zh}】，自动匹配最优策略「{primary.display_name}」"
            f"（适配度 {primary.fit_score:.1f}/100，置信度：{primary.confidence}）：{top_reason}"
        )
        if secondary is not None:
            summary += f"；可辅以「{secondary.display_name}」（{secondary.fit_score:.1f}分）交叉验证。"
    else:
        summary = "未加载到可用策略。"

    feature_snapshot = {
        "bars": feats["bars"],
        "trend_status": trend_dict.get("trend_status"),
        "quant_regime": q_dict.get("quant_regime"),
        "adx_14": q_dict.get("adx_14"),
        "vcp_contraction_ratio": q_dict.get("vcp_contraction_ratio"),
        "boll_squeeze": q_dict.get("boll_squeeze"),
        "boll_squeeze_breakout": q_dict.get("boll_squeeze_breakout"),
        "donchian_signal": q_dict.get("donchian_signal"),
        "ma5_cross_ma10_recent": feats["ma5_cross_ma10_recent"],
        "one_yang_three_yin_score": feats["one_yang_three_yin_score"],
        "box_width_pct": feats["box_width_pct"],
        "box_pos": feats["box_pos"],
        "pm_stock_active": feats["pm_stock_active"],
        "pm_risk_flag_count": feats["pm_risk_flag_count"],
    }

    return StrategyRoutingResult(
        mode=mode,
        primary=primary,
        secondary=secondary,
        detected_regime=detected_regime,
        detected_regime_zh=regime_zh,
        regime_weights=regime_weights,
        top_candidates=top_list,
        all_candidates=candidates,
        fallback_used=fallback_used,
        summary=summary,
        feature_snapshot=feature_snapshot,
    )


def format_strategy_match_markdown(
    code: str,
    stock_name: str,
    routing: StrategyRoutingResult,
    top_n: int = 5,
) -> str:
    """Format a standalone Markdown summary of strategy matching rankings."""
    lines = [
        f"# 🧭 {stock_name} ({code}) 最优交易策略自动匹配结果",
        f"- **识别市场状态**: `{routing.detected_regime}`（{routing.detected_regime_zh}）",
        f"- **匹配结论**: {routing.summary}",
        "",
        f"## 🏆 策略适配度排名（Top {min(top_n, len(routing.all_candidates))} / {len(routing.all_candidates)}）",
        "| 排名 | 策略ID | 策略名称 | 分类 | 适配度 | 置信度 | 核心匹配依据 |",
        "|------|--------|----------|------|--------|--------|--------------|",
    ]
    for idx, c in enumerate(routing.all_candidates[:top_n], start=1):
        badge = "⭐ " if routing.primary and c.name == routing.primary.name else ""
        cat_zh = CATEGORY_LABELS_ZH.get(c.category, c.category)
        reason_str = "；".join(c.reasons[:2]) if c.reasons else ("；".join(c.warnings[:1]) if c.warnings else "常规适配")
        lines.append(
            f"| {idx} | `{c.name}` | {badge}{c.display_name} | {cat_zh} | **{c.fit_score:.1f}** | {c.confidence} | {reason_str} |"
        )
    if routing.secondary:
        s = routing.secondary
        lines.append(
            f"\n- **🔗 推荐辅助交叉验证策略**: `{s.name}`（{s.display_name}，分类：{CATEGORY_LABELS_ZH.get(s.category, s.category)}，适配度 {s.fit_score:.1f}/100）"
        )
    return "\n".join(lines)
