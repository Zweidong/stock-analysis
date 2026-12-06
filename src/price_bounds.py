# -*- coding: utf-8 -*-
"""
Regime-Adaptive Conformal Price Envelope (RACPE) Upper/Lower Bound Predictor.

Predicts future running extremum bounds [lower_80, upper_80] and [lower_95, upper_95]
for multiple horizons (default: 1d / 5d / 20d) by combining:
1. Yang-Zhang (20d/60d) + RiskMetrics EWMA blended volatility (with Squeeze protection)
2. Regime-adaptive bounded directional drift & mean-reversion damper
3. No-lookahead rolling weighted conformal quantile calibration
4. Quality-gated Polymarket fusion (Tier 1/2/3 & supply-chain proxies)
5. Structural support/resistance resonance soft-snapping & daily price-limit clamping
6. Walk-forward historical backtester (vs BOLL and 2xATR baselines)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.market_context import get_daily_price_limit_pct
from src.pm_quant import compute_pm_horizon_signal
from src.quant_factors import _prepare_ohlcv_frame


DEFAULT_HORIZONS: Tuple[int, ...] = (1, 5, 20)


# ============================================================
# Shared Metrics & Quantile Helpers
# ============================================================

def compute_log_winkler_score(
    ref_price: float,
    lower_bound: float,
    upper_bound: float,
    actual_low: float,
    actual_high: float,
    alpha: float = 0.20,
) -> Optional[float]:
    """
    Compute log-return Winkler Interval Score (scaled x100, lower is better).
    Rewards narrow intervals while penalizing boundary breaches by 2/alpha.
    """
    if min(ref_price, lower_bound, upper_bound, actual_low, actual_high) <= 0:
        return None
    if upper_bound < lower_bound:
        return None
    lo = math.log(lower_bound / ref_price)
    hi = math.log(upper_bound / ref_price)
    y_lo = math.log(actual_low / ref_price)
    y_hi = math.log(actual_high / ref_price)
    width = hi - lo
    miss = max(0.0, lo - y_lo) + max(0.0, y_hi - hi)
    score = (width + (2.0 / max(alpha, 1e-3)) * miss) * 100.0
    return round(score, 3)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted empirical quantile for q in [0, 1]."""
    n = len(values)
    if n == 0:
        return 1.65
    if n == 1:
        return float(values[0])
    order = np.argsort(values, kind="mergesort")
    v_s = values[order]
    w_s = np.maximum(weights[order], 1e-9)
    cum_w = np.cumsum(w_s)
    tot_w = float(cum_w[-1])
    if tot_w <= 0:
        return float(np.quantile(v_s, q))
    # Midpoint empirical CDF positions
    cdf = (cum_w - 0.5 * w_s) / tot_w
    return float(np.interp(q, cdf, v_s))


def _round_price(val: float, ref_price: float) -> float:
    digits = 2 if ref_price >= 5.0 else 4
    return round(float(val), digits)


# ============================================================
# Layer 1: Causal Volatility & Bounded Drift Series
# ============================================================

def _yang_zhang_rolling(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int,
) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < 3:
        return out

    prev_close = np.empty_like(close)
    prev_close[0] = open_[0]
    prev_close[1:] = close[:-1]

    o_ret = np.log(np.maximum(open_, 1e-9) / np.maximum(prev_close, 1e-9))
    c_ret = np.log(np.maximum(close, 1e-9) / np.maximum(open_, 1e-9))
    u = np.log(np.maximum(high, 1e-9) / np.maximum(open_, 1e-9))
    d = np.log(np.maximum(low, 1e-9) / np.maximum(open_, 1e-9))
    rs = np.maximum(0.0, u * (u - c_ret) + d * (d - c_ret))

    min_p = min(window, 10)
    k = 0.34 / (1.34 + (window + 1.0) / max(window - 1.0, 1.0))

    s_o = pd.Series(o_ret).rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0).to_numpy()
    s_c = pd.Series(c_ret).rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0).to_numpy()
    s_rs = pd.Series(rs).rolling(window, min_periods=min_p).mean().fillna(0.0).to_numpy()

    var_yz = np.maximum(s_o + k * s_c + (1.0 - k) * s_rs, 1e-8)
    out = np.sqrt(var_yz)
    return out


def _vol_series_for_horizon(
    horizon: int,
    ewma_vol: np.ndarray,
    yz20: np.ndarray,
    yz60: np.ndarray,
    yz120: np.ndarray,
    squeeze_arr: np.ndarray,
) -> np.ndarray:
    """Horizon-matched causal daily volatility term structure."""
    if horizon <= 1:
        blended = np.where(
            squeeze_arr,
            0.30 * ewma_vol + 0.30 * yz20 + 0.40 * yz60,
            0.50 * ewma_vol + 0.35 * yz20 + 0.15 * yz60,
        )
    elif horizon <= 5:
        blended = np.where(
            squeeze_arr,
            0.20 * ewma_vol + 0.25 * yz20 + 0.55 * yz60,
            0.30 * ewma_vol + 0.35 * yz20 + 0.35 * yz60,
        )
    else:
        blended = np.where(
            squeeze_arr,
            0.10 * ewma_vol + 0.20 * yz20 + 0.35 * yz60 + 0.35 * yz120,
            0.15 * ewma_vol + 0.25 * yz20 + 0.35 * yz60 + 0.25 * yz120,
        )
    return np.maximum(blended, 0.002)


def _compute_blended_daily_vol_series(
    work: pd.DataFrame,
    is_squeeze_now: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Compute causal volatility components (Yang-Zhang 20/60/120 + EWMA 0.94)."""
    o = work["open"].to_numpy(dtype=float)
    h = work["high"].to_numpy(dtype=float)
    l = work["low"].to_numpy(dtype=float)
    c = work["close"].to_numpy(dtype=float)
    n = len(c)

    yz20 = _yang_zhang_rolling(o, h, l, c, 20)
    yz60 = _yang_zhang_rolling(o, h, l, c, 60)
    yz60 = np.where(np.isfinite(yz60) & (yz60 > 0), yz60, yz20)
    yz120 = _yang_zhang_rolling(o, h, l, c, 120)
    yz120 = np.where(np.isfinite(yz120) & (yz120 > 0), yz120, yz60)

    log_ret = np.zeros(n, dtype=float)
    if n >= 2:
        log_ret[1:] = np.log(np.maximum(c[1:], 1e-9) / np.maximum(c[:-1], 1e-9))
    ewma_var = np.zeros(n, dtype=float)
    init_var = float(np.var(log_ret[1 : min(n, 15)], ddof=1)) if n >= 3 else 1e-4
    init_var = max(init_var, 1e-6)
    ewma_var[0] = init_var
    lam = 0.94
    for idx in range(1, n):
        ewma_var[idx] = lam * ewma_var[idx - 1] + (1.0 - lam) * (log_ret[idx] ** 2)
    ewma_vol = np.sqrt(np.maximum(ewma_var, 1e-8))

    # Causal rolling squeeze detector for historical bars
    close_s = pd.Series(c)
    mid20 = close_s.rolling(20, min_periods=20).mean()
    std20 = close_s.rolling(20, min_periods=20).std(ddof=0).fillna(0.0)
    bw = ((4.0 * std20) / mid20.replace(0.0, np.nan)) * 100.0
    bw_q25 = bw.rolling(60, min_periods=10).quantile(0.25)
    squeeze_arr = ((bw <= np.maximum(6.0, bw_q25 * 1.1)) & (bw < 12.0)).fillna(False).to_numpy(dtype=bool, copy=True)
    if n > 0 and is_squeeze_now:
        squeeze_arr[-1] = True

    comps = {
        "ewma": ewma_vol,
        "yz20": yz20,
        "yz60": yz60,
        "yz120": yz120,
        "squeeze": squeeze_arr,
    }
    s1 = _vol_series_for_horizon(1, ewma_vol, yz20, yz60, yz120, squeeze_arr)
    s5 = _vol_series_for_horizon(5, ewma_vol, yz20, yz60, yz120, squeeze_arr)
    s20 = _vol_series_for_horizon(20, ewma_vol, yz20, yz60, yz120, squeeze_arr)

    diag = {
        "sigma_ewma_pct": round(float(ewma_vol[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_yz20_pct": round(float(yz20[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_yz60_pct": round(float(yz60[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_yz120_pct": round(float(yz120[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_1d_pct": round(float(s1[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_5d_pct": round(float(s5[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_20d_pct": round(float(s20[-1]) * 100.0, 2) if n > 0 else 0.0,
        "sigma_blended_pct": round(float(s5[-1]) * 100.0, 2) if n > 0 else 0.0,
        "squeeze_reweighted": bool(squeeze_arr[-1]) if n > 0 else False,
    }
    return comps, diag


def _compute_causal_drift_series(
    work: pd.DataFrame,
    sigma_series: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Compute fast causal daily directional drift series (for historical calibration & backtesting)."""
    c = work["close"].to_numpy(dtype=float)
    n = len(c)
    s_c = pd.Series(c)
    ma5 = s_c.rolling(5, min_periods=1).mean().to_numpy()
    ma10 = s_c.rolling(10, min_periods=1).mean().to_numpy()
    ma20 = s_c.rolling(20, min_periods=1).mean().to_numpy()

    # Alignment score in [-1, 1]
    align = np.where((ma5 > ma10) & (ma10 > ma20), 0.7, np.where((ma5 < ma10) & (ma10 < ma20), -0.7, 0.0))
    roc20 = s_c.pct_change(20).fillna(0.0).to_numpy()
    mom_s = np.clip(roc20 / 0.15, -1.0, 1.0)
    bias5 = (c - ma5) / np.maximum(ma5, 1e-9) * 100.0

    raw_s = np.clip(0.55 * align + 0.45 * mom_s, -1.0, 1.0)
    mu_daily = raw_s * 0.10 * sigma_series

    # Mean-reversion pull when over-extended vs MA5/MA20
    rev_pull = np.where(
        (np.abs(bias5) > 5.0) | (np.abs(align) < 0.2),
        np.clip(np.log(np.maximum(ma20, 1e-9) / np.maximum(c, 1e-9)), -0.12, 0.12) * 0.18 / max(horizon, 5),
        0.0,
    )
    mu_h = (mu_daily + rev_pull) * float(horizon)
    cap_h = 0.40 * sigma_series * math.sqrt(float(horizon))
    return np.clip(mu_h, -cap_h, cap_h)


def _compute_current_drift(
    current_price: float,
    sigma_now: float,
    horizon: int,
    trend_dict: Dict[str, Any],
    quant_dict: Dict[str, Any],
    routing_dict: Optional[Dict[str, Any]],
    chip: Optional[Dict[str, Any]],
    pm_risk_count: int,
) -> float:
    """Compute full regime-adaptive bounded horizon drift for the live bar."""
    sig_score = float(trend_dict.get("signal_score") or 50.0)
    q_score = float(quant_dict.get("quant_composite_score") or 50.0)
    s_trend = (sig_score - 50.0) / 50.0
    s_quant = (q_score - 50.0) / 50.0

    reg_w = (routing_dict or {}).get("regime_weights") or {}
    s_reg = float(reg_w.get("trending_up", 0.0)) - float(reg_w.get("trending_down", 0.0))

    s_raw = max(-1.0, min(1.0, 0.35 * s_trend + 0.35 * s_quant + 0.30 * s_reg))
    mu_daily = s_raw * 0.12 * sigma_now

    # Mean-reversion anchors (MA20 / VWAP20 / CYQ avg_cost)
    anchors = []
    for cand in (trend_dict.get("ma20"), quant_dict.get("vwap_20"), (chip or {}).get("avg_cost")):
        try:
            v = float(cand)
            if math.isfinite(v) and v > 0:
                anchors.append(v)
        except (TypeError, ValueError):
            pass

    detected_reg = str((routing_dict or {}).get("detected_regime") or "")
    bias_ma5 = float(trend_dict.get("bias_ma5") or 0.0)
    kdj_j = float(quant_dict.get("kdj_j") or 50.0)
    boll_b = float(quant_dict.get("boll_pct_b") if quant_dict.get("boll_pct_b") is not None else 0.5)

    rev_daily = 0.0
    if anchors and current_price > 0:
        anchor = float(np.mean(anchors))
        is_overbought = bias_ma5 > 5.0 or kdj_j > 90.0
        is_oversold = boll_b < 0.05 and pm_risk_count == 0
        if detected_reg == "sideways" or is_overbought or is_oversold:
            strength = 0.25 if detected_reg == "sideways" else 0.18
            rev_daily = max(-0.15, min(0.15, math.log(anchor / current_price))) * strength / max(horizon, 5)

    mu_h = (mu_daily + rev_daily) * float(horizon)
    cap_h = 0.40 * sigma_now * math.sqrt(float(horizon))
    return max(-cap_h, min(cap_h, mu_h))


# ============================================================
# Layer 2: Rolling Weighted Conformal Calibration
# ============================================================

def _calibrate_conformal_quantiles(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    sigma_series: np.ndarray,
    mu_series_h: np.ndarray,
    end_idx: int,
    horizon: int,
) -> Dict[str, Any]:
    """
    Causal rolling weighted conformal quantile calibration using bars up to `end_idx` inclusive.
    Adjusts half-life, overlapping-block effective sample size, and empirical-Bayes shrinkage by horizon.
    """
    if horizon <= 1:
        half_life, prior_80, prior_95, q_floor = 60.0, 1.55, 2.15, 0.95
    elif horizon <= 5:
        half_life, prior_80, prior_95, q_floor = 120.0, 1.75, 2.35, 1.25
    else:
        half_life, prior_80, prior_95, q_floor = 240.0, 1.90, 2.55, 1.35

    max_t = end_idx - horizon
    start_t = 25
    if max_t - start_t + 1 < 20:
        return {
            "q_up_80": prior_80,
            "q_dn_80": prior_80,
            "q_up_95": prior_95,
            "q_dn_95": prior_95,
            "calibration_mode": "parametric_fallback",
            "n_samples": max(0, max_t - start_t + 1),
        }

    sqrt_h = math.sqrt(float(horizon))
    z_ups: List[float] = []
    z_dns: List[float] = []
    weights: List[float] = []

    for t in range(start_t, max_t + 1):
        sig_h = float(sigma_series[t]) * sqrt_h
        if sig_h <= 1e-6 or close[t] <= 0:
            continue
        fut_hi = float(np.max(high[t + 1 : t + 1 + horizon]))
        fut_lo = float(np.min(low[t + 1 : t + 1 + horizon]))
        mu_h = float(mu_series_h[t])
        z_u = (math.log(max(fut_hi, 1e-9) / close[t]) - mu_h) / sig_h
        z_d = (math.log(close[t] / max(fut_lo, 1e-9)) + mu_h) / sig_h
        if math.isfinite(z_u) and math.isfinite(z_d):
            z_ups.append(z_u)
            z_dns.append(z_d)
            age = float(max_t - t)
            weights.append(0.5 ** (age / half_life))

    if len(z_ups) < 15:
        return {
            "q_up_80": prior_80,
            "q_dn_80": prior_80,
            "q_up_95": prior_95,
            "q_dn_95": prior_95,
            "calibration_mode": "parametric_fallback",
            "n_samples": len(z_ups),
        }

    zu_arr = np.array(z_ups, dtype=float)
    zd_arr = np.array(z_dns, dtype=float)
    w_arr = np.array(weights, dtype=float)
    w_sum = float(np.sum(w_arr))
    w_sq = float(np.sum(w_arr ** 2))
    n_eff = (w_sum ** 2) / max(w_sq, 1e-9)
    n_indep = max(5.0, n_eff / (float(max(1, horizon)) ** 0.65))

    p_80 = min(0.985, 0.90 * (1.0 + 1.0 / n_indep))
    p_95 = min(0.995, 0.975 * (1.0 + 1.0 / n_indep))
    gam = n_indep / (n_indep + 5.0)

    q_u80 = float(np.clip(gam * _weighted_quantile(zu_arr, w_arr, p_80) + (1.0 - gam) * prior_80, q_floor, 2.65))
    q_d80 = float(np.clip(gam * _weighted_quantile(zd_arr, w_arr, p_80) + (1.0 - gam) * prior_80, q_floor, 2.65))
    q_u95 = float(np.clip(gam * _weighted_quantile(zu_arr, w_arr, p_95) + (1.0 - gam) * prior_95, q_u80 + 0.20, 3.35))
    q_d95 = float(np.clip(gam * _weighted_quantile(zd_arr, w_arr, p_95) + (1.0 - gam) * prior_95, q_d80 + 0.20, 3.35))

    return {
        "q_up_80": round(q_u80, 4),
        "q_dn_80": round(q_d80, 4),
        "q_up_95": round(q_u95, 4),
        "q_dn_95": round(q_d95, 4),
        "calibration_mode": "weighted_conformal",
        "n_samples": len(z_ups),
        "n_eff": round(n_eff, 1),
        "n_indep": round(n_indep, 1),
    }


# ============================================================
# Layer 3: Structural Level Clustering & Soft Snapping
# ============================================================

def _collect_structural_clusters(
    current_price: float,
    trend_dict: Dict[str, Any],
    quant_dict: Dict[str, Any],
    routing_dict: Optional[Dict[str, Any]],
    realtime: Optional[Dict[str, Any]],
    chip: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw_levels: List[Tuple[str, float]] = []
    feats = (routing_dict or {}).get("feature_snapshot") or {}

    candidates = [
        ("MA5", trend_dict.get("ma5")),
        ("MA10", trend_dict.get("ma10")),
        ("MA20", trend_dict.get("ma20")),
        ("MA60", trend_dict.get("ma60")),
        ("BOLL上轨", quant_dict.get("boll_upper")),
        ("BOLL下轨", quant_dict.get("boll_lower")),
        ("20日高点", quant_dict.get("donchian_high_20")),
        ("20日低点", quant_dict.get("donchian_low_20")),
        ("吊灯止损", quant_dict.get("atr_trailing_stop_long")),
        ("VWAP20", quant_dict.get("vwap_20")),
        ("52周高点", (realtime or {}).get("fifty_two_week_high")),
        ("52周低点", (realtime or {}).get("fifty_two_week_low")),
        ("筹码成本", (chip or {}).get("avg_cost")),
    ]
    # Add 60d box top/bot if available in features
    if feats.get("box_width_pct") is not None and quant_dict.get("donchian_low_20") is not None:
        pass  # donchian & 52w already cover swing boundaries cleanly

    for label, val in candidates:
        try:
            fv = float(val)
            if math.isfinite(fv) and fv > 0 and 0.25 * current_price <= fv <= 4.0 * current_price:
                raw_levels.append((label, fv))
        except (TypeError, ValueError):
            continue

    if not raw_levels:
        return []

    raw_levels.sort(key=lambda x: x[1])
    clusters: List[List[Tuple[str, float]]] = [[raw_levels[0]]]
    for lbl, price in raw_levels[1:]:
        anchor = clusters[-1][0][1]
        if abs(price - anchor) / max(anchor, 1e-9) <= 0.015:
            clusters[-1].append((lbl, price))
        else:
            clusters.append([(lbl, price)])

    out: List[Dict[str, Any]] = []
    for cl in clusters:
        avg_p = float(np.mean([p for _, p in cl]))
        names = [lbl for lbl, _ in cl]
        out.append({
            "price": avg_p,
            "count": len(cl),
            "label": "+".join(names[:3]),
        })
    return out


def _soft_snap_bound(
    bound: float,
    side: str,  # "upper" | "lower"
    current_price: float,
    atr_14: float,
    clusters: List[Dict[str, Any]],
) -> Tuple[float, Optional[str]]:
    tol = max(0.5 * atr_14, 0.015 * current_price) if atr_14 > 0 else 0.025 * current_price
    best_cl: Optional[Dict[str, Any]] = None
    best_dist = tol + 1.0
    for cl in clusters:
        if cl["count"] < 2:
            continue
        p = cl["price"]
        if side == "upper" and p <= current_price * 1.002:
            continue
        if side == "lower" and p >= current_price * 0.998:
            continue
        dist = abs(p - bound)
        if dist <= tol and dist < best_dist:
            best_dist = dist
            best_cl = cl
    if best_cl is None:
        return bound, None
    snapped = 0.70 * bound + 0.30 * best_cl["price"]
    return snapped, f"与{best_cl['label']}共振"


# ============================================================
# Main Predictor API
# ============================================================

def predict_price_bounds(
    df: Optional[pd.DataFrame],
    code: str,
    market: str = "cn",
    stock_name: str = "",
    trend_dict: Optional[Dict[str, Any]] = None,
    quant_dict: Optional[Dict[str, Any]] = None,
    routing_dict: Optional[Dict[str, Any]] = None,
    realtime: Optional[Dict[str, Any]] = None,
    fundamentals: Optional[Dict[str, Any]] = None,
    chip: Optional[Dict[str, Any]] = None,
    polymarket: Optional[Dict[str, Any]] = None,
    horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
    enable_proxy_corr: bool = True,
    proxy_spots: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute RACPE + Quality-Gated Polymarket multi-horizon price upper & lower bounds.
    """
    trend_dict = trend_dict or {}
    quant_dict = quant_dict or {}
    work = _prepare_ohlcv_frame(df)
    n = len(work)
    if n < 20:
        return {
            "code": code,
            "market": market,
            "sufficient_data": False,
            "reason": "历史日线不足20根，无法计算价格上下限预测区间",
            "horizons": {},
        }

    close = work["close"].to_numpy(dtype=float)
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)
    current_price = float(close[-1])
    asof_date = str(work["date"].iloc[-1]) if "date" in work.columns else ""
    atr_14 = float(quant_dict.get("atr_14") or 0.0)
    if atr_14 <= 0 and n >= 15:
        atr_14 = float(np.mean(high[-14:] - low[-14:]))

    is_squeeze = bool(
        quant_dict.get("boll_squeeze")
        or (quant_dict.get("vcp_contraction_ratio") is not None and float(quant_dict["vcp_contraction_ratio"]) < 0.65)
    )
    vol_comps, vol_diag = _compute_blended_daily_vol_series(work, is_squeeze_now=is_squeeze)

    pm_risk_flags = list((polymarket or {}).get("risk_flags") or [])
    market_cap = (realtime or {}).get("total_mv")
    daily_limit = get_daily_price_limit_pct(code, market, stock_name=stock_name)
    clusters = _collect_structural_clusters(
        current_price, trend_dict, quant_dict, routing_dict, realtime, chip
    )

    last_pct_chg = 0.0
    if n >= 2 and close[-2] > 0:
        last_pct_chg = (close[-1] / close[-2] - 1.0) * 100.0

    fin = (fundamentals or {}).get("financial_report") or {}
    analyst_ref = {
        "low": fin.get("analyst_target_low"),
        "mean": fin.get("analyst_target_mean"),
        "high": fin.get("analyst_target_high"),
    }

    horizon_outputs: Dict[str, Dict[str, Any]] = {}
    all_warnings: List[str] = []

    for h in horizons:
        h_int = int(h)
        sqrt_h = math.sqrt(float(h_int))
        sigma_series = _vol_series_for_horizon(
            h_int,
            vol_comps["ewma"],
            vol_comps["yz20"],
            vol_comps["yz60"],
            vol_comps["yz120"],
            vol_comps["squeeze"],
        )
        sigma_now = float(sigma_series[-1])
        mu_hist_series = _compute_causal_drift_series(work, sigma_series, h_int)
        mu_now_h = _compute_current_drift(
            current_price=current_price,
            sigma_now=sigma_now,
            horizon=h_int,
            trend_dict=trend_dict,
            quant_dict=quant_dict,
            routing_dict=routing_dict,
            chip=chip,
            pm_risk_count=len(pm_risk_flags),
        )
        cal = _calibrate_conformal_quantiles(
            high=high,
            low=low,
            close=close,
            sigma_series=sigma_series,
            mu_series_h=mu_hist_series,
            end_idx=n - 1,
            horizon=h_int,
        )

        sig_h = sigma_now * sqrt_h
        ld_q_u80 = max(0.003, mu_now_h + cal["q_up_80"] * sig_h)
        ld_q_d80 = max(0.003, -mu_now_h + cal["q_dn_80"] * sig_h)
        ld_q_u95 = max(ld_q_u80 + 0.002, mu_now_h + cal["q_up_95"] * sig_h)
        ld_q_d95 = max(ld_q_d80 + 0.002, -mu_now_h + cal["q_dn_95"] * sig_h)

        quant_bounds = {
            "lower_80": _round_price(current_price * math.exp(-ld_q_d80), current_price),
            "upper_80": _round_price(current_price * math.exp(ld_q_u80), current_price),
            "lower_95": _round_price(current_price * math.exp(-ld_q_d95), current_price),
            "upper_95": _round_price(current_price * math.exp(ld_q_u95), current_price),
        }

        # Polymarket quality-gated horizon fusion
        pm_sig = compute_pm_horizon_signal(
            polymarket=polymarket,
            current_price=current_price,
            market_cap=market_cap,
            asof_date=asof_date,
            horizon_days=h_int,
            stock_df=work,
            market=market,
            enable_proxy_corr=enable_proxy_corr,
            proxy_spots=proxy_spots,
        )

        ld_f_u80, ld_f_d80, ld_f_u95, ld_f_d95 = ld_q_u80, ld_q_d80, ld_q_u95, ld_q_d95
        w_pm = float(pm_sig["effective_weight"])
        ib = pm_sig.get("implied_bounds")

        if ib and w_pm > 0:
            if pm_sig.get("upper_available") and ib.get("upper_80"):
                pm_u80 = max(0.003, math.log(float(ib["upper_80"]) / current_price))
                pm_u95 = max(pm_u80 + 0.002, math.log(float(ib.get("upper_95") or ib["upper_80"]) / current_price))
                ld_f_u80 = (1.0 - w_pm) * ld_q_u80 + w_pm * pm_u80
                ld_f_u95 = (1.0 - w_pm) * ld_q_u95 + w_pm * pm_u95
            if pm_sig.get("lower_available") and ib.get("lower_80"):
                pm_d80 = max(0.003, math.log(current_price / float(ib["lower_80"])))
                pm_d95 = max(pm_d80 + 0.002, math.log(current_price / float(ib.get("lower_95") or ib["lower_80"])))
                ld_f_d80 = (1.0 - w_pm) * ld_q_d80 + w_pm * pm_d80
                ld_f_d95 = (1.0 - w_pm) * ld_q_d95 + w_pm * pm_d95

        # Tier 2/3 odds-momentum drift tilt & asymmetric jump variance
        tilt_scale = min(1.0, math.sqrt(float(h_int) / 5.0))
        drift_tilt = max(-0.35 * sig_h, min(0.35 * sig_h, float(pm_sig["drift_tilt_log"]) * tilt_scale))
        if drift_tilt != 0.0:
            ld_f_u80 = max(0.003, ld_f_u80 + drift_tilt)
            ld_f_u95 = max(ld_f_u80 + 0.002, ld_f_u95 + drift_tilt)
            ld_f_d80 = max(0.003, ld_f_d80 - drift_tilt)
            ld_f_d95 = max(ld_f_d80 + 0.002, ld_f_d95 - drift_tilt)

        base_var_h = max(sig_h ** 2, 1e-5)
        j_mult_up = min(1.25, math.sqrt(1.0 + float(pm_sig["jump_var_up"]) / base_var_h))
        j_mult_dn = min(1.30, math.sqrt(1.0 + float(pm_sig["jump_var_dn"]) / base_var_h))

        # Anomaly / Risk-shock multiplier
        if last_pct_chg <= -4.0 or pm_risk_flags:
            j_mult_dn = min(1.35, j_mult_dn * 1.10)
            j_mult_up = min(1.25, j_mult_up * 1.04)
        elif last_pct_chg >= 4.0:
            j_mult_up = min(1.25, j_mult_up * 1.08)
            j_mult_dn = min(1.25, j_mult_dn * 1.05)

        ld_f_u80 *= j_mult_up
        ld_f_u95 *= j_mult_up
        ld_f_d80 *= j_mult_dn
        ld_f_d95 *= j_mult_dn

        u80 = current_price * math.exp(ld_f_u80)
        u95 = current_price * math.exp(ld_f_u95)
        l80 = current_price * math.exp(-ld_f_d80)
        l95 = current_price * math.exp(-ld_f_d95)

        # Structural resonance soft-snapping
        anchors_used: List[str] = []
        u80, a_u80 = _soft_snap_bound(u80, "upper", current_price, atr_14, clusters)
        l80, a_l80 = _soft_snap_bound(l80, "lower", current_price, atr_14, clusters)
        for note in (a_u80, a_l80):
            if note and note not in anchors_used:
                anchors_used.append(note)

        # Daily price limit hard clamp (CN / TW / KR)
        limit_clamped = False
        if daily_limit is not None:
            max_up = current_price * ((1.0 + daily_limit) ** h_int)
            min_dn = current_price * ((1.0 - daily_limit) ** h_int)
            if u80 > max_up or u95 > max_up or l80 < min_dn or l95 < min_dn:
                limit_clamped = True
            u80 = min(u80, max_up)
            u95 = min(u95, max_up)
            l80 = max(l80, min_dn)
            l95 = max(l95, min_dn)

            quant_bounds = {
                "lower_80": _round_price(max(quant_bounds["lower_80"], min_dn), current_price),
                "upper_80": _round_price(min(quant_bounds["upper_80"], max_up), current_price),
                "lower_95": _round_price(max(quant_bounds["lower_95"], min_dn), current_price),
                "upper_95": _round_price(min(quant_bounds["upper_95"], max_up), current_price),
            }

        # Enforce strict monotonicity: l95 <= l80 < current_price < u80 <= u95
        eps = max(current_price * 0.001, 1e-4)
        l80 = min(l80, current_price - eps)
        l95 = min(l95, l80)
        u80 = max(u80, current_price + eps)
        u95 = max(u95, u80)

        fused_bounds = {
            "lower_80": _round_price(l80, current_price),
            "upper_80": _round_price(u80, current_price),
            "lower_95": _round_price(l95, current_price),
            "upper_95": _round_price(u95, current_price),
        }

        # Check PM strike vs pure-quant divergence
        for w_msg in pm_sig.get("warnings") or []:
            if w_msg not in all_warnings:
                all_warnings.append(w_msg)

        horizon_outputs[str(h_int)] = {
            "horizon_days": h_int,
            "current_price": _round_price(current_price, current_price),
            "quant_bounds": quant_bounds,
            "fused_bounds": fused_bounds,
            "lower_80": fused_bounds["lower_80"],
            "upper_80": fused_bounds["upper_80"],
            "lower_95": fused_bounds["lower_95"],
            "upper_95": fused_bounds["upper_95"],
            "downside_80_pct": round((fused_bounds["lower_80"] / current_price - 1.0) * 100.0, 2),
            "upside_80_pct": round((fused_bounds["upper_80"] / current_price - 1.0) * 100.0, 2),
            "downside_95_pct": round((fused_bounds["lower_95"] / current_price - 1.0) * 100.0, 2),
            "upside_95_pct": round((fused_bounds["upper_95"] / current_price - 1.0) * 100.0, 2),
            "pm_weight": pm_sig["effective_weight"],
            "pm_weight_pct": round(pm_sig["effective_weight"] * 100.0, 1),
            "pm_tier": pm_sig["tier"],
            "pm_weight_breakdown": pm_sig["weight_breakdown"],
            "pm_implied_bounds": ib,
            "pm_used_markets": pm_sig["used_markets"],
            "pm_dropped_markets": pm_sig["dropped_markets"],
            "pm_proxy_diagnostics": pm_sig["proxy_diagnostics"],
            "calibration_mode": cal["calibration_mode"],
            "calibration_samples": cal["n_samples"],
            "conformal_quantiles": {
                "q_up_80": cal["q_up_80"],
                "q_dn_80": cal["q_dn_80"],
                "q_up_95": cal["q_up_95"],
                "q_dn_95": cal["q_dn_95"],
            },
            "structural_anchors": anchors_used,
            "limit_clamped": limit_clamped,
            "analyst_target_ref": analyst_ref if h_int >= 20 and any(v is not None for v in analyst_ref.values()) else None,
        }

    # Summarize primary PM weight across horizons (using 5d or max)
    h_keys = list(horizon_outputs.keys())
    primary_h = horizon_outputs.get("5") or (horizon_outputs[h_keys[0]] if h_keys else {})

    return {
        "code": code,
        "market": market,
        "asof_date": asof_date,
        "current_price": _round_price(current_price, current_price),
        "sufficient_data": True,
        "bars_analyzed": n,
        "daily_price_limit_pct": round(daily_limit * 100.0, 1) if daily_limit is not None else None,
        "volatility": vol_diag,
        "pm_scope": str((polymarket or {}).get("scope") or "none"),
        "pm_proxy_theme": (polymarket or {}).get("proxy_theme"),
        "pm_primary_weight_pct": primary_h.get("pm_weight_pct", 0.0),
        "pm_primary_tier": primary_h.get("pm_tier", "none"),
        "warnings": all_warnings,
        "horizons": horizon_outputs,
    }


# ============================================================
# Walk-Forward Offline Backtester
# ============================================================

def backtest_price_bounds(
    df: pd.DataFrame,
    code: str,
    market: str = "cn",
    stock_name: str = "",
    horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
    min_train_bars: int = 100,
) -> Dict[str, Any]:
    """
    No-lookahead walk-forward backtest comparing RACPE pure-quant bounds
    against static Bollinger(20,2) and 2xATR(14) baselines.
    """
    work = _prepare_ohlcv_frame(df)
    n = len(work)
    max_h = max(int(h) for h in horizons) if horizons else 20
    eff_train = min(min_train_bars, max(55, n - max_h - 35))
    if n < eff_train + max_h + 5:
        return {
            "code": code,
            "market": market,
            "sufficient_data": False,
            "bars": n,
            "reason": f"历史K线不足 {eff_train + max_h + 5} 根 (当前 {n} 根)，无法完成 Walk-Forward 回测",
            "horizons": {},
        }

    close = work["close"].to_numpy(dtype=float)
    high = work["high"].to_numpy(dtype=float)
    low = work["low"].to_numpy(dtype=float)
    vol_comps, _ = _compute_blended_daily_vol_series(work)
    daily_limit = get_daily_price_limit_pct(code, market, stock_name=stock_name)

    # Precompute baseline BOLL(20,2) and ATR(14) causally
    s_close = pd.Series(close)
    b_mid = s_close.rolling(20, min_periods=20).mean().to_numpy()
    b_std = s_close.rolling(20, min_periods=20).std(ddof=0).fillna(0.0).to_numpy()
    boll_up = b_mid + 2.0 * b_std
    boll_lo = b_mid - 2.0 * b_std

    prev_c = np.empty_like(close)
    prev_c[0] = close[0]
    prev_c[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy()

    results_by_h: Dict[str, Any] = {}

    for h in horizons:
        h_int = int(h)
        sqrt_h = math.sqrt(float(h_int))
        sigma_series = _vol_series_for_horizon(
            h_int,
            vol_comps["ewma"],
            vol_comps["yz20"],
            vol_comps["yz60"],
            vol_comps["yz120"],
            vol_comps["squeeze"],
        )
        mu_series_h = _compute_causal_drift_series(work, sigma_series, h_int)

        racpe_hit80, racpe_hit95 = [], []
        racpe_w80, racpe_wink80 = [], []
        boll_hit, boll_w, boll_wink = [], [], []
        atr_hit, atr_w, atr_wink = [], [], []

        for t in range(eff_train, n - h_int):
            c_t = float(close[t])
            if c_t <= 0:
                continue
            cal = _calibrate_conformal_quantiles(
                high=high,
                low=low,
                close=close,
                sigma_series=sigma_series,
                mu_series_h=mu_series_h,
                end_idx=t,
                horizon=h_int,
            )
            sig_h = float(sigma_series[t]) * sqrt_h
            mu_h = float(mu_series_h[t])

            ld_u80 = max(0.003, mu_h + cal["q_up_80"] * sig_h)
            ld_d80 = max(0.003, -mu_h + cal["q_dn_80"] * sig_h)
            ld_u95 = max(ld_u80 + 0.002, mu_h + cal["q_up_95"] * sig_h)
            ld_d95 = max(ld_d80 + 0.002, -mu_h + cal["q_dn_95"] * sig_h)

            u80, l80 = c_t * math.exp(ld_u80), c_t * math.exp(-ld_d80)
            u95, l95 = c_t * math.exp(ld_u95), c_t * math.exp(-ld_d95)
            if daily_limit is not None:
                max_u = c_t * ((1.0 + daily_limit) ** h_int)
                min_l = c_t * ((1.0 - daily_limit) ** h_int)
                u80, u95 = min(u80, max_u), min(u95, max_u)
                l80, l95 = max(l80, min_l), max(l95, min_l)

            act_hi = float(np.max(high[t + 1 : t + 1 + h_int]))
            act_lo = float(np.min(low[t + 1 : t + 1 + h_int]))

            racpe_hit80.append(1.0 if (act_lo >= l80 and act_hi <= u80) else 0.0)
            racpe_hit95.append(1.0 if (act_lo >= l95 and act_hi <= u95) else 0.0)
            racpe_w80.append((u80 - l80) / c_t * 100.0)
            ws = compute_log_winkler_score(c_t, l80, u80, act_lo, act_hi, alpha=0.20)
            if ws is not None:
                racpe_wink80.append(ws)

            # Baseline 1: BOLL(20, 2)
            if np.isfinite(boll_up[t]) and np.isfinite(boll_lo[t]) and boll_lo[t] > 0:
                bu, bl = float(boll_up[t]), float(boll_lo[t])
                boll_hit.append(1.0 if (act_lo >= bl and act_hi <= bu) else 0.0)
                boll_w.append((bu - bl) / c_t * 100.0)
                b_ws = compute_log_winkler_score(c_t, bl, bu, act_lo, act_hi, alpha=0.20)
                if b_ws is not None:
                    boll_wink.append(b_ws)

            # Baseline 2: 2xATR scaled by sqrt(H/5)
            if np.isfinite(atr14[t]) and atr14[t] > 0:
                span = 2.0 * float(atr14[t]) * math.sqrt(float(h_int) / 5.0)
                au, al = c_t + span, max(c_t * 0.05, c_t - span)
                atr_hit.append(1.0 if (act_lo >= al and act_hi <= au) else 0.0)
                atr_w.append((au - al) / c_t * 100.0)
                a_ws = compute_log_winkler_score(c_t, al, au, act_lo, act_hi, alpha=0.20)
                if a_ws is not None:
                    atr_wink.append(a_ws)

        n_eval = len(racpe_hit80)
        results_by_h[str(h_int)] = {
            "horizon_days": h_int,
            "n_eval": n_eval,
            "racpe": {
                "coverage_80_pct": round(float(np.mean(racpe_hit80)) * 100.0, 1) if n_eval else 0.0,
                "coverage_95_pct": round(float(np.mean(racpe_hit95)) * 100.0, 1) if n_eval else 0.0,
                "avg_width_80_pct": round(float(np.mean(racpe_w80)), 2) if n_eval else 0.0,
                "winkler_80": round(float(np.mean(racpe_wink80)), 2) if racpe_wink80 else 0.0,
            },
            "boll_baseline": {
                "coverage_pct": round(float(np.mean(boll_hit)) * 100.0, 1) if boll_hit else 0.0,
                "avg_width_pct": round(float(np.mean(boll_w)), 2) if boll_w else 0.0,
                "winkler_80": round(float(np.mean(boll_wink)), 2) if boll_wink else 0.0,
            },
            "atr_2x_baseline": {
                "coverage_pct": round(float(np.mean(atr_hit)) * 100.0, 1) if atr_hit else 0.0,
                "avg_width_pct": round(float(np.mean(atr_w)), 2) if atr_w else 0.0,
                "winkler_80": round(float(np.mean(atr_wink)), 2) if atr_wink else 0.0,
            },
        }

    return {
        "code": code,
        "market": market,
        "sufficient_data": True,
        "bars": n,
        "horizons": results_by_h,
    }


# ============================================================
# Markdown Formatting for Context & Backtest CLI
# ============================================================

def _scope_label_zh(scope: str, proxy_theme: Optional[str] = None) -> str:
    if scope == "stock":
        return "个股盘口"
    if scope == "supply_chain_proxy":
        return f"产业链代理({proxy_theme})" if proxy_theme else "产业链代理"
    if scope == "macro_fallback":
        return "宏观兜底"
    return "无PM"


def format_price_bounds_markdown(pb: Dict[str, Any], track_record: Optional[Dict[str, Any]] = None) -> str:
    if not pb or not pb.get("sufficient_data"):
        return f"- {pb.get('reason', '价格上下限预测数据不足')}"

    vol = pb.get("volatility") or {}
    scope_zh = _scope_label_zh(str(pb.get("pm_scope") or "none"), pb.get("pm_proxy_theme"))
    lim_txt = f" | 涨跌停约束: ±{pb['daily_price_limit_pct']}%" if pb.get("daily_price_limit_pct") else ""
    sq_txt = " (波动率收敛重加权)" if vol.get("squeeze_reweighted") else ""

    lines = [
        f"- **波动率锚**: 1日={vol.get('sigma_1d_pct', 'N/A')}% | 5日={vol.get('sigma_5d_pct', vol.get('sigma_blended_pct', 'N/A'))}% | 20日={vol.get('sigma_20d_pct', 'N/A')}% (EWMA={vol.get('sigma_ewma_pct')}%, YZ20={vol.get('sigma_yz20_pct')}%, YZ60={vol.get('sigma_yz60_pct')}%, YZ120={vol.get('sigma_yz120_pct')}%){sq_txt}{lim_txt}",
        f"- **Polymarket 融合口径**: `{scope_zh}` · 主权重 **{pb.get('pm_primary_weight_pct', 0.0)}%** (`{pb.get('pm_primary_tier', 'none')}`)",
        "",
        "| 周期 | 核心预测区间 (80%) | 极端风控边界 (95%) | 纯量化基准 (80%) | PM融合权重 | 结构共振 / 校验说明 |",
        "|------|--------------------|--------------------|------------------|------------|---------------------|",
    ]

    for hk in ("1", "5", "20"):
        h = (pb.get("horizons") or {}).get(hk)
        if not h:
            continue
        qb = h.get("quant_bounds") or {}
        notes = list(h.get("structural_anchors") or [])
        if h.get("limit_clamped"):
            notes.append("触发涨跌停截断")
        if h.get("pm_implied_bounds"):
            notes.append(f"PM直接校准({h.get('pm_tier')})")
        if h.get("analyst_target_ref"):
            ref = h["analyst_target_ref"]
            if ref.get("low") or ref.get("high"):
                notes.append(f"机构目标 {ref.get('low', 'N/A')}–{ref.get('high', 'N/A')}")
        note_str = "；".join(notes) if notes else f"校准={h.get('calibration_mode', 'N/A')}({h.get('calibration_samples', 0)})"
        lines.append(
            f"| **{hk}日** | **{h['lower_80']} – {h['upper_80']}** ({h['downside_80_pct']:+.1f}% ~ {h['upside_80_pct']:+.1f}%) | "
            f"{h['lower_95']} – {h['upper_95']} ({h['downside_95_pct']:+.1f}% ~ {h['upside_95_pct']:+.1f}%) | "
            f"{qb.get('lower_80', 'N/A')} – {qb.get('upper_80', 'N/A')} | "
            f"**{h.get('pm_weight_pct', 0.0)}%** | {note_str} |"
        )

    # Proxy calibration & warnings
    h5 = (pb.get("horizons") or {}).get("5") or {}
    for pd_item in h5.get("pm_proxy_diagnostics") or []:
        corr_txt = f"60日相关性={pd_item['corr_60d']}" if pd_item.get("corr_60d") is not None else "静态回退"
        lines.append(
            f"- **代理校准 [{pd_item.get('proxy_name')}]**: 基础β={pd_item.get('base_beta')} → 有效β=**{pd_item.get('effective_beta')}** ({corr_txt}, {pd_item.get('beta_source')})"
        )

    dropped = h5.get("pm_dropped_markets") or []
    if dropped:
        drop_txt = "；".join(f"{d.get('label') or d.get('title', '')}({d.get('reason')})" for d in dropped[:3])
        lines.append(f"- **质量门控过滤**: {drop_txt}")

    for w in pb.get("warnings") or []:
        lines.append(f"- ⚠️ **模型-盘口校验预警**: {w}")

    if track_record and track_record.get("total_evaluated", 0) > 0:
        lines.append(
            f"- **历史双轨核验 (已到期 {track_record['total_evaluated']} 条)**: "
            f"纯量化80%命中率 **{track_record.get('quant_hit_80_pct', 0):.1f}%** (Winkler={track_record.get('quant_avg_winkler', 'N/A')}) | "
            f"PM融合80%命中率 **{track_record.get('fused_hit_80_pct', 0):.1f}%** (Winkler={track_record.get('fused_avg_winkler', 'N/A')})"
        )

    return "\n".join(lines)
