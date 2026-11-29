# -*- coding: utf-8 -*-
"""
Trend Trading Analyzer & Canonical Decision Scale.
Faithful port of ZhuLinsen/daily_stock_analysis/src/stock_analyzer.py & decision_scale.py.

Core Trading Principles:
1. Strict Entry (严进不追高): Do not buy if Bias(MA5) > 5% (7.5% for strong bull)
2. Trend Following (顺势而为): MA5 > MA10 > MA20 bullish alignment
3. Efficiency First (筹码与量能): Prefer low-volume pullback & healthy chip distribution
4. Entry Preference (买点偏好): Pullback to MA5/MA10 support
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd

from src.quant_factors import compute_quant_factors, format_quant_factors_summary
from src.rsi import wilder_rsi

logger = logging.getLogger(__name__)


# ============================================================
# Canonical Score-to-Decision Scale (decision-scale-v1)
# ============================================================

@dataclass(frozen=True)
class DecisionScaleBand:
    min_score: int
    max_score: int
    signal_key: str
    action: str
    decision_type: str
    label_zh: str
    description_zh: str


CANONICAL_DECISION_SCALE: tuple[DecisionScaleBand, ...] = (
    DecisionScaleBand(80, 100, "strong_buy", "buy", "buy", "强烈买入", "高胜率机会，可执行买入/加仓计划"),
    DecisionScaleBand(60, 79, "buy", "buy", "buy", "买入", "偏积极机会，允许少量待确认项"),
    DecisionScaleBand(40, 59, "watch", "watch", "hold", "观望", "信号分歧或确认不足，等待触发条件"),
    DecisionScaleBand(20, 39, "reduce", "reduce", "sell", "减仓", "风险明显抬升，优先降低暴露"),
    DecisionScaleBand(0, 19, "sell", "sell", "sell", "卖出", "趋势或风险显著恶化，优先退出"),
)


def decision_band_for_score(value: Any) -> Optional[DecisionScaleBand]:
    try:
        score = int(float(value))
    except (TypeError, ValueError):
        return None
    if not (0 <= score <= 100):
        return None
    for band in CANONICAL_DECISION_SCALE:
        if band.min_score <= score <= band.max_score:
            return band
    return None


def signal_key_for_score(value: Any) -> Optional[str]:
    band = decision_band_for_score(value)
    return band.signal_key if band else None


# ============================================================
# Trend / Volume / MACD / RSI / BuySignal Enums
# ============================================================

class TrendStatus(Enum):
    STRONG_BULL = "强势多头"
    BULL = "多头排列"
    WEAK_BULL = "弱势多头"
    CONSOLIDATION = "盘整"
    WEAK_BEAR = "弱势空头"
    BEAR = "空头排列"
    STRONG_BEAR = "强势空头"


class VolumeStatus(Enum):
    HEAVY_VOLUME_UP = "放量上涨"
    HEAVY_VOLUME_DOWN = "放量下跌"
    SHRINK_VOLUME_UP = "缩量上涨"
    SHRINK_VOLUME_DOWN = "缩量回调"
    NORMAL = "量能正常"


class BuySignal(Enum):
    STRONG_BUY = "强烈买入"
    BUY = "买入"
    HOLD = "持有"
    WAIT = "观望"
    SELL = "卖出"
    STRONG_SELL = "强烈卖出"


class MACDStatus(Enum):
    GOLDEN_CROSS_ZERO = "零轴上金叉"
    GOLDEN_CROSS = "金叉"
    BULLISH = "多头"
    CROSSING_UP = "上穿零轴"
    CROSSING_DOWN = "下穿零轴"
    BEARISH = "空头"
    DEATH_CROSS = "死叉"


class RSIStatus(Enum):
    OVERBOUGHT = "超买"
    STRONG_BUY = "强势买入"
    NEUTRAL = "中性"
    WEAK = "弱势"
    OVERSOLD = "超卖"


@dataclass
class TrendAnalysisResult:
    code: str

    trend_status: TrendStatus = TrendStatus.CONSOLIDATION
    ma_alignment: str = ""
    trend_strength: float = 0.0

    ma5: float = 0.0
    ma10: float = 0.0
    ma20: float = 0.0
    ma60: float = 0.0
    current_price: float = 0.0

    bias_ma5: float = 0.0
    bias_ma10: float = 0.0
    bias_ma20: float = 0.0

    volume_status: VolumeStatus = VolumeStatus.NORMAL
    volume_ratio_5d: float = 0.0
    volume_trend: str = ""

    support_ma5: bool = False
    support_ma10: bool = False
    resistance_levels: List[float] = field(default_factory=list)
    support_levels: List[float] = field(default_factory=list)

    macd_dif: float = 0.0
    macd_dea: float = 0.0
    macd_bar: float = 0.0
    macd_status: MACDStatus = MACDStatus.BULLISH
    macd_signal: str = ""

    rsi_6: float = 0.0
    rsi_12: float = 0.0
    rsi_24: float = 0.0
    rsi_status: RSIStatus = RSIStatus.NEUTRAL
    rsi_signal: str = ""

    buy_signal: BuySignal = BuySignal.WAIT
    signal_score: int = 0
    score_breakdown: Dict[str, int] = field(default_factory=dict)
    signal_reasons: List[str] = field(default_factory=list)
    risk_factors: List[str] = field(default_factory=list)
    quant_factors: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "code": self.code,
            "trend_status": self.trend_status.value,
            "ma_alignment": self.ma_alignment,
            "trend_strength": self.trend_strength,
            "ma5": round(self.ma5, 4),
            "ma10": round(self.ma10, 4),
            "ma20": round(self.ma20, 4),
            "ma60": round(self.ma60, 4),
            "current_price": round(self.current_price, 4),
            "bias_ma5": round(self.bias_ma5, 2),
            "bias_ma10": round(self.bias_ma10, 2),
            "bias_ma20": round(self.bias_ma20, 2),
            "volume_status": self.volume_status.value,
            "volume_ratio_5d": round(self.volume_ratio_5d, 2),
            "volume_trend": self.volume_trend,
            "support_ma5": self.support_ma5,
            "support_ma10": self.support_ma10,
            "support_levels": [round(x, 4) for x in self.support_levels],
            "resistance_levels": [round(x, 4) for x in self.resistance_levels],
            "buy_signal": self.buy_signal.value,
            "signal_score": self.signal_score,
            "score_breakdown": self.score_breakdown,
            "signal_reasons": self.signal_reasons,
            "risk_factors": self.risk_factors,
            "macd_dif": round(self.macd_dif, 4),
            "macd_dea": round(self.macd_dea, 4),
            "macd_bar": round(self.macd_bar, 4),
            "macd_status": self.macd_status.value,
            "macd_signal": self.macd_signal,
            "rsi_6": round(self.rsi_6, 2),
            "rsi_12": round(self.rsi_12, 2),
            "rsi_24": round(self.rsi_24, 2),
            "rsi_status": self.rsi_status.value,
            "rsi_signal": self.rsi_signal,
        }
        if self.quant_factors is not None:
            payload["quant_factors"] = self.quant_factors
        return payload


class StockTrendAnalyzer:
    """
    100-point technical trend analyzer identical to ZhuLinsen/daily_stock_analysis:
    - Trend (30 pts)
    - Bias from MA5 (20 pts, with strong-trend 1.5x threshold compensation)
    - Volume (15 pts)
    - MA5/MA10 Support (10 pts)
    - MACD 12/26/9 (15 pts)
    - Wilder RSI 6/12/24 (10 pts)
    """

    VOLUME_SHRINK_RATIO = 0.7
    VOLUME_HEAVY_RATIO = 1.5
    MA_SUPPORT_TOLERANCE = 0.02

    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9

    RSI_SHORT = 6
    RSI_MID = 12
    RSI_LONG = 24
    RSI_OVERBOUGHT = 70
    RSI_OVERSOLD = 30

    def __init__(self, bias_threshold: float = 5.0):
        self.bias_threshold = float(bias_threshold)

    def analyze(self, df: pd.DataFrame, code: str) -> TrendAnalysisResult:
        result = TrendAnalysisResult(code=code)
        if df is None or df.empty or len(df) < 20:
            result.risk_factors.append("历史日线数据不足20根，无法完成完整趋势分析")
            return result

        work = df.sort_values("date").reset_index(drop=True).copy()
        work = self._calculate_mas(work)
        work = self._calculate_macd(work)
        work = self._calculate_rsi(work)

        latest = work.iloc[-1]
        result.current_price = float(latest["close"])
        result.ma5 = float(latest["MA5"])
        result.ma10 = float(latest["MA10"])
        result.ma20 = float(latest["MA20"])
        result.ma60 = float(latest.get("MA60", result.ma20))

        self._analyze_trend(work, result)
        self._calculate_bias(result)
        self._analyze_volume(work, result)
        self._analyze_support_resistance(work, result)
        self._analyze_macd(work, result)
        self._analyze_rsi(work, result)
        self._generate_signal(result)

        try:
            qf = compute_quant_factors(work, code)
            if qf.sufficient_data:
                result.quant_factors = qf.to_dict()
        except Exception as exc:
            logger.warning("quant factor computation failed for %s: %s", code, exc)

        return result

    def _calculate_mas(self, df: pd.DataFrame) -> pd.DataFrame:
        df["MA5"] = df["close"].rolling(window=5).mean()
        df["MA10"] = df["close"].rolling(window=10).mean()
        df["MA20"] = df["close"].rolling(window=20).mean()
        df["MA60"] = df["close"].rolling(window=60).mean() if len(df) >= 60 else df["MA20"]
        return df

    def _calculate_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        ema_fast = df["close"].ewm(span=self.MACD_FAST, adjust=False).mean()
        ema_slow = df["close"].ewm(span=self.MACD_SLOW, adjust=False).mean()
        df["MACD_DIF"] = ema_fast - ema_slow
        df["MACD_DEA"] = df["MACD_DIF"].ewm(span=self.MACD_SIGNAL, adjust=False).mean()
        df["MACD_BAR"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2
        return df

    def _calculate_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        for period in (self.RSI_SHORT, self.RSI_MID, self.RSI_LONG):
            df[f"RSI_{period}"] = wilder_rsi(df["close"], period)
        return df

    def _analyze_trend(self, df: pd.DataFrame, result: TrendAnalysisResult) -> None:
        ma5, ma10, ma20 = result.ma5, result.ma10, result.ma20
        if ma5 > ma10 > ma20:
            prev = df.iloc[-5] if len(df) >= 5 else df.iloc[-1]
            prev_spread = (prev["MA5"] - prev["MA20"]) / prev["MA20"] * 100 if prev["MA20"] > 0 else 0
            curr_spread = (ma5 - ma20) / ma20 * 100 if ma20 > 0 else 0
            if curr_spread > prev_spread and curr_spread > 5:
                result.trend_status = TrendStatus.STRONG_BULL
                result.ma_alignment = "强势多头排列，均线发散上行"
                result.trend_strength = 90
            else:
                result.trend_status = TrendStatus.BULL
                result.ma_alignment = "多头排列 MA5>MA10>MA20"
                result.trend_strength = 75
        elif ma5 > ma10 and ma10 <= ma20:
            result.trend_status = TrendStatus.WEAK_BULL
            result.ma_alignment = "弱势多头，MA5>MA10 但 MA10≤MA20"
            result.trend_strength = 55
        elif ma5 < ma10 < ma20:
            prev = df.iloc[-5] if len(df) >= 5 else df.iloc[-1]
            prev_spread = (prev["MA20"] - prev["MA5"]) / prev["MA5"] * 100 if prev["MA5"] > 0 else 0
            curr_spread = (ma20 - ma5) / ma5 * 100 if ma5 > 0 else 0
            if curr_spread > prev_spread and curr_spread > 5:
                result.trend_status = TrendStatus.STRONG_BEAR
                result.ma_alignment = "强势空头排列，均线发散下行"
                result.trend_strength = 10
            else:
                result.trend_status = TrendStatus.BEAR
                result.ma_alignment = "空头排列 MA5<MA10<MA20"
                result.trend_strength = 25
        elif ma5 < ma10 and ma10 >= ma20:
            result.trend_status = TrendStatus.WEAK_BEAR
            result.ma_alignment = "弱势空头，MA5<MA10 但 MA10≥MA20"
            result.trend_strength = 40
        else:
            result.trend_status = TrendStatus.CONSOLIDATION
            result.ma_alignment = "均线缠绕，趋势不明"
            result.trend_strength = 50

    def _calculate_bias(self, result: TrendAnalysisResult) -> None:
        price = result.current_price
        if result.ma5 > 0:
            result.bias_ma5 = (price - result.ma5) / result.ma5 * 100
        if result.ma10 > 0:
            result.bias_ma10 = (price - result.ma10) / result.ma10 * 100
        if result.ma20 > 0:
            result.bias_ma20 = (price - result.ma20) / result.ma20 * 100

    def _analyze_volume(self, df: pd.DataFrame, result: TrendAnalysisResult) -> None:
        if len(df) < 6:
            return
        latest = df.iloc[-1]
        vol_5d_avg = float(df["volume"].iloc[-6:-1].mean())
        if vol_5d_avg > 0:
            result.volume_ratio_5d = float(latest["volume"]) / vol_5d_avg
        prev_close = float(df.iloc[-2]["close"])
        price_change = (float(latest["close"]) - prev_close) / prev_close * 100 if prev_close > 0 else 0.0

        if result.volume_ratio_5d >= self.VOLUME_HEAVY_RATIO:
            if price_change > 0:
                result.volume_status = VolumeStatus.HEAVY_VOLUME_UP
                result.volume_trend = "放量上涨，多头力量强劲"
            else:
                result.volume_status = VolumeStatus.HEAVY_VOLUME_DOWN
                result.volume_trend = "放量下跌，注意风险"
        elif result.volume_ratio_5d <= self.VOLUME_SHRINK_RATIO:
            if price_change > 0:
                result.volume_status = VolumeStatus.SHRINK_VOLUME_UP
                result.volume_trend = "缩量上涨，上攻动能不足"
            else:
                result.volume_status = VolumeStatus.SHRINK_VOLUME_DOWN
                result.volume_trend = "缩量回调，洗盘特征明显（好）"
        else:
            result.volume_status = VolumeStatus.NORMAL
            result.volume_trend = "量能正常"

    def _analyze_support_resistance(self, df: pd.DataFrame, result: TrendAnalysisResult) -> None:
        price = result.current_price
        if result.ma5 > 0:
            if abs(price - result.ma5) / result.ma5 <= self.MA_SUPPORT_TOLERANCE and price >= result.ma5:
                result.support_ma5 = True
                result.support_levels.append(result.ma5)
        if result.ma10 > 0:
            if abs(price - result.ma10) / result.ma10 <= self.MA_SUPPORT_TOLERANCE and price >= result.ma10:
                result.support_ma10 = True
                if result.ma10 not in result.support_levels:
                    result.support_levels.append(result.ma10)
        if result.ma20 > 0 and price >= result.ma20:
            result.support_levels.append(result.ma20)
        if len(df) >= 20:
            recent_low = float(df["low"].iloc[-20:].min())
            if not result.support_levels and recent_low <= price:
                result.support_levels.append(recent_low)
            recent_high = float(df["high"].iloc[-20:].max())
            if recent_high > price:
                result.resistance_levels.append(recent_high)

    def _analyze_macd(self, df: pd.DataFrame, result: TrendAnalysisResult) -> None:
        if len(df) < self.MACD_SLOW:
            result.macd_signal = "数据不足"
            return
        latest, prev = df.iloc[-1], df.iloc[-2]
        result.macd_dif = float(latest["MACD_DIF"])
        result.macd_dea = float(latest["MACD_DEA"])
        result.macd_bar = float(latest["MACD_BAR"])

        prev_diff = float(prev["MACD_DIF"]) - float(prev["MACD_DEA"])
        curr_diff = result.macd_dif - result.macd_dea
        is_golden = prev_diff <= 0 and curr_diff > 0
        is_death = prev_diff >= 0 and curr_diff < 0
        is_cross_up = float(prev["MACD_DIF"]) <= 0 and result.macd_dif > 0
        is_cross_down = float(prev["MACD_DIF"]) >= 0 and result.macd_dif < 0

        if is_golden and result.macd_dif > 0:
            result.macd_status = MACDStatus.GOLDEN_CROSS_ZERO
            result.macd_signal = "⭐ 零轴上金叉，强烈买入信号！"
        elif is_cross_up:
            result.macd_status = MACDStatus.CROSSING_UP
            result.macd_signal = "⚡ DIF上穿零轴，趋势转强"
        elif is_golden:
            result.macd_status = MACDStatus.GOLDEN_CROSS
            result.macd_signal = "✅ 金叉，趋势向上"
        elif is_death:
            result.macd_status = MACDStatus.DEATH_CROSS
            result.macd_signal = "❌ 死叉，趋势向下"
        elif is_cross_down:
            result.macd_status = MACDStatus.CROSSING_DOWN
            result.macd_signal = "⚠️ DIF下穿零轴，趋势转弱"
        elif result.macd_dif > 0 and result.macd_dea > 0:
            result.macd_status = MACDStatus.BULLISH
            result.macd_signal = "✓ 多头排列，持续上涨"
        elif result.macd_dif < 0 and result.macd_dea < 0:
            result.macd_status = MACDStatus.BEARISH
            result.macd_signal = "⚠ 空头排列，持续下跌"
        else:
            result.macd_status = MACDStatus.BULLISH
            result.macd_signal = "MACD 中性区域"

    def _analyze_rsi(self, df: pd.DataFrame, result: TrendAnalysisResult) -> None:
        if len(df) < self.RSI_LONG:
            result.rsi_signal = "数据不足"
            return
        latest = df.iloc[-1]
        result.rsi_6 = float(latest[f"RSI_{self.RSI_SHORT}"])
        result.rsi_12 = float(latest[f"RSI_{self.RSI_MID}"])
        result.rsi_24 = float(latest[f"RSI_{self.RSI_LONG}"])
        rsi_mid = result.rsi_12

        if rsi_mid > self.RSI_OVERBOUGHT:
            result.rsi_status = RSIStatus.OVERBOUGHT
            result.rsi_signal = f"⚠️ RSI超买({rsi_mid:.1f}>70)，短期回调风险高"
        elif rsi_mid > 60:
            result.rsi_status = RSIStatus.STRONG_BUY
            result.rsi_signal = f"✅ RSI强势({rsi_mid:.1f})，多头力量充足"
        elif rsi_mid >= 40:
            result.rsi_status = RSIStatus.NEUTRAL
            result.rsi_signal = f"RSI中性({rsi_mid:.1f})，震荡整理中"
        elif rsi_mid >= self.RSI_OVERSOLD:
            result.rsi_status = RSIStatus.WEAK
            result.rsi_signal = f"⚡ RSI弱势({rsi_mid:.1f})，关注反弹"
        else:
            result.rsi_status = RSIStatus.OVERSOLD
            result.rsi_signal = f"⭐ RSI超卖({rsi_mid:.1f}<30)，反弹机会大"

    def _generate_signal(self, result: TrendAnalysisResult) -> None:
        reasons: List[str] = []
        risks: List[str] = []

        # 1. Trend (30 pts)
        trend_scores = {
            TrendStatus.STRONG_BULL: 30,
            TrendStatus.BULL: 26,
            TrendStatus.WEAK_BULL: 18,
            TrendStatus.CONSOLIDATION: 12,
            TrendStatus.WEAK_BEAR: 8,
            TrendStatus.BEAR: 4,
            TrendStatus.STRONG_BEAR: 0,
        }
        trend_score = trend_scores.get(result.trend_status, 12)
        if result.trend_status in (TrendStatus.STRONG_BULL, TrendStatus.BULL):
            reasons.append(f"✅ {result.trend_status.value}，顺势做多")
        elif result.trend_status in (TrendStatus.BEAR, TrendStatus.STRONG_BEAR):
            risks.append(f"⚠️ {result.trend_status.value}，不宜做多")

        # 2. Bias (20 pts, strong-trend compensation)
        bias = result.bias_ma5 if result.bias_ma5 == result.bias_ma5 else 0.0
        base_threshold = self.bias_threshold
        is_strong_trend = result.trend_status == TrendStatus.STRONG_BULL and result.trend_strength >= 70
        effective_threshold = base_threshold * 1.5 if is_strong_trend else base_threshold

        if bias < 0:
            if bias > -3:
                bias_score = 20
                reasons.append(f"✅ 价格略低于MA5({bias:.1f}%)，回踩买点")
            elif bias > -5:
                bias_score = 16
                reasons.append(f"✅ 价格回踩MA5({bias:.1f}%)，观察支撑")
            else:
                bias_score = 8
                risks.append(f"⚠️ 乖离率过大({bias:.1f}%)，可能破位")
        elif bias < 2:
            bias_score = 18
            reasons.append(f"✅ 价格贴近MA5({bias:.1f}%)，介入好时机")
        elif bias < base_threshold:
            bias_score = 14
            reasons.append(f"⚡ 价格略高于MA5({bias:.1f}%)，可小仓介入")
        elif bias > effective_threshold:
            bias_score = 4
            risks.append(f"❌ 乖离率过高({bias:.1f}%>{effective_threshold:.1f}%)，严禁追高！")
        elif bias > base_threshold and is_strong_trend:
            bias_score = 10
            reasons.append(f"⚡ 强势趋势中乖离率偏高({bias:.1f}%)，可轻仓追踪")
        else:
            bias_score = 4
            risks.append(f"❌ 乖离率过高({bias:.1f}%>{base_threshold:.1f}%)，严禁追高！")

        # 3. Volume (15 pts)
        volume_scores = {
            VolumeStatus.SHRINK_VOLUME_DOWN: 15,
            VolumeStatus.HEAVY_VOLUME_UP: 12,
            VolumeStatus.NORMAL: 10,
            VolumeStatus.SHRINK_VOLUME_UP: 6,
            VolumeStatus.HEAVY_VOLUME_DOWN: 0,
        }
        vol_score = volume_scores.get(result.volume_status, 8)
        if result.volume_status == VolumeStatus.SHRINK_VOLUME_DOWN:
            reasons.append("✅ 缩量回调，主力洗盘")
        elif result.volume_status == VolumeStatus.HEAVY_VOLUME_DOWN:
            risks.append("⚠️ 放量下跌，注意风险")

        # 4. Support (10 pts)
        support_score = 0
        if result.support_ma5:
            support_score += 5
            reasons.append("✅ MA5支撑有效")
        if result.support_ma10:
            support_score += 5
            reasons.append("✅ MA10支撑有效")

        # 5. MACD (15 pts)
        macd_scores = {
            MACDStatus.GOLDEN_CROSS_ZERO: 15,
            MACDStatus.GOLDEN_CROSS: 12,
            MACDStatus.CROSSING_UP: 10,
            MACDStatus.BULLISH: 8,
            MACDStatus.BEARISH: 2,
            MACDStatus.CROSSING_DOWN: 0,
            MACDStatus.DEATH_CROSS: 0,
        }
        macd_score = macd_scores.get(result.macd_status, 5)
        if result.macd_status in (MACDStatus.GOLDEN_CROSS_ZERO, MACDStatus.GOLDEN_CROSS):
            reasons.append(result.macd_signal)
        elif result.macd_status in (MACDStatus.DEATH_CROSS, MACDStatus.CROSSING_DOWN):
            risks.append(result.macd_signal)
        else:
            reasons.append(result.macd_signal)

        # 6. RSI (10 pts)
        rsi_scores = {
            RSIStatus.OVERSOLD: 10,
            RSIStatus.STRONG_BUY: 8,
            RSIStatus.NEUTRAL: 5,
            RSIStatus.WEAK: 3,
            RSIStatus.OVERBOUGHT: 0,
        }
        rsi_score = rsi_scores.get(result.rsi_status, 5)
        if result.rsi_status in (RSIStatus.OVERSOLD, RSIStatus.STRONG_BUY):
            reasons.append(result.rsi_signal)
        elif result.rsi_status == RSIStatus.OVERBOUGHT:
            risks.append(result.rsi_signal)
        else:
            reasons.append(result.rsi_signal)

        total_score = trend_score + bias_score + vol_score + support_score + macd_score + rsi_score
        result.signal_score = total_score
        result.score_breakdown = {
            "trend": trend_score,
            "bias": bias_score,
            "volume": vol_score,
            "support": support_score,
            "macd": macd_score,
            "rsi": rsi_score,
        }
        result.signal_reasons = reasons
        result.risk_factors = risks

        score_signal = signal_key_for_score(total_score)
        if score_signal == "strong_buy" and result.trend_status in (TrendStatus.STRONG_BULL, TrendStatus.BULL):
            result.buy_signal = BuySignal.STRONG_BUY
        elif score_signal in {"strong_buy", "buy"} and result.trend_status in (
            TrendStatus.STRONG_BULL,
            TrendStatus.BULL,
            TrendStatus.WEAK_BULL,
        ):
            result.buy_signal = BuySignal.BUY
        elif score_signal in {"strong_buy", "buy"} and result.trend_status in (
            TrendStatus.CONSOLIDATION,
            TrendStatus.WEAK_BEAR,
        ):
            result.buy_signal = BuySignal.WAIT
        elif score_signal == "watch":
            result.buy_signal = BuySignal.WAIT
        elif score_signal == "sell" or result.trend_status in (TrendStatus.BEAR, TrendStatus.STRONG_BEAR):
            result.buy_signal = BuySignal.STRONG_SELL
        else:
            result.buy_signal = BuySignal.SELL

    def format_summary(self, result: TrendAnalysisResult) -> str:
        lines = [
            f"趋势状态: {result.trend_status.value} ({result.ma_alignment}, 强度 {result.trend_strength}/100)",
            f"均线位置: 现价={result.current_price:.2f} | MA5={result.ma5:.2f}({result.bias_ma5:+.2f}%) | MA10={result.ma10:.2f}({result.bias_ma10:+.2f}%) | MA20={result.ma20:.2f}({result.bias_ma20:+.2f}%) | MA60={result.ma60:.2f}",
            f"量能分析: {result.volume_status.value} | 5日量比={result.volume_ratio_5d:.2f} | {result.volume_trend}",
            f"MACD(12,26,9): {result.macd_status.value} | DIF={result.macd_dif:.4f} DEA={result.macd_dea:.4f} BAR={result.macd_bar:.4f} | {result.macd_signal}",
            f"RSI(Wilder): {result.rsi_status.value} | RSI6={result.rsi_6:.1f} RSI12={result.rsi_12:.1f} RSI24={result.rsi_24:.1f} | {result.rsi_signal}",
            f"系统量化评分: {result.signal_score}/100 ({result.buy_signal.value}) | 分项={result.score_breakdown}",
        ]
        if result.quant_factors:
            lines.append("多因子量化指标:")
            lines.append(format_quant_factors_summary(result.quant_factors))
        return "\n".join(lines)
