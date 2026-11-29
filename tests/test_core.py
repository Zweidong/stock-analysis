# -*- coding: utf-8 -*-
"""Deterministic unit tests for RSI, StockTrendAnalyzer, QuantFactors, MarketContext, and Guardrails."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.decision_engine import (
    apply_decision_guardrails,
    format_context_markdown,
    render_dashboard_markdown,
    render_mobile_summary_markdown,
)
from src.notifier import _sanitize_wecom_markdown, split_utf8_chunks
from src.intel_fetcher import (
    _detect_risk_flags,
    _extract_event_card,
    _matches_any_term,
    resolve_entity_queries,
)
from src.market_context import detect_market, normalize_stock_code
from src.quant_factors import compute_quant_factors
from src.rsi import wilder_rsi
from src.stock_analyzer import StockTrendAnalyzer, TrendStatus
from src.storage import HistoryStore
from src.strategy_loader import load_all_strategies
from src.strategy_router import match_optimal_strategies


def _make_bull_df(n: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    close = np.linspace(100.0, 140.0, n)
    # Slight pullback on the last day with low volume
    close[-1] = close[-2] * 0.992
    open_ = close * 0.998
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = np.full(n, 1_000_000.0)
    vol[-1] = 550_000.0  # shrink pullback
    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "amount": close * vol,
        "pct_chg": pd.Series(close).pct_change().fillna(0.0) * 100.0,
    })


def test_market_normalization():
    assert normalize_stock_code("sh600519") == ("600519", "cn")
    assert normalize_stock_code("00700") == ("HK00700", "hk")
    assert normalize_stock_code("0700.HK") == ("HK00700", "hk")
    assert normalize_stock_code("aapl") == ("AAPL", "us")
    assert normalize_stock_code("2330.tw") == ("2330.TW", "tw")
    assert detect_market("7203.T") == "jp"
    assert detect_market("005930.KS") == "kr"
    assert detect_market("BHP.AX") == "au"


def test_trend_and_quant_engine():
    df = _make_bull_df()
    rsi = wilder_rsi(df["close"], 12)
    assert 50.0 < float(rsi.iloc[-1]) <= 100.0

    analyzer = StockTrendAnalyzer(bias_threshold=5.0)
    res = analyzer.analyze(df, "600519")
    assert res.trend_status in (TrendStatus.BULL, TrendStatus.STRONG_BULL)
    assert res.signal_score >= 60
    assert res.quant_factors is not None
    assert res.quant_factors["sufficient_data"] is True
    assert res.quant_factors["atr_14"] > 0
    assert res.quant_factors["boll_upper"] > res.quant_factors["boll_mid"] > res.quant_factors["boll_lower"]

    qf = compute_quant_factors(df, "600519")
    assert 0 <= qf.quant_composite_score <= 100


def test_guardrails_and_renderer():
    payload = {
        "code": "600519",
        "stock_name": "贵州茅台",
        "sentiment_score": 72,
        "trend_prediction": "看多",
        "operation_advice": "观望",
        "decision_type": "hold",
        "action": "watch",
        "confidence_level": "高",
        "dashboard": {
            "core_conclusion": {
                "one_sentence": "多头趋势未破，等待回踩MA5低吸。",
                "signal_type": "🟡持有观望",
                "time_sensitivity": "本周内",
                "position_advice": {"no_position": "等待回踩MA5分批介入", "has_position": "沿MA10继续持有"},
            },
            "phase_decision": {
                "action_window": "非交易日观察",
                "immediate_action": "立即买入",
                "next_check_time": "下一交易日09:30",
            },
        },
    }
    fixed, adj = apply_decision_guardrails(payload, {"phase": "non_trading"})
    assert "guardrail_reason_filled" in adj
    assert "non_intraday_action_adjusted" in adj
    assert fixed["confidence_level"] == "中"
    md = render_dashboard_markdown([fixed])
    assert "贵州茅台" in md and "决策仪表盘" in md


def test_polymarket_entity_parsing_and_storage():
    # 1. Entity resolution & short-ticker collision protection
    nvda_ent = resolve_entity_queries("NVDA", "NVIDIA Corporation", "us", extra_keywords=["Blackwell"])
    assert "Nvidia" in nvda_ent["search_terms"]
    assert "Jensen Huang" in nvda_ent["related"]
    assert "Blackwell" in nvda_ent["related"]

    mu_ent = resolve_entity_queries("MU", "Micron Technology", "us")
    assert "MU" not in mu_ent["aliases"]
    assert _matches_any_term("Will Micron beat Q3 earnings?", mu_ent["aliases"]) is True
    assert _matches_any_term("Will MU win the Premier League?", mu_ent["aliases"]) is False

    # 2. Event card extraction & risk flag detection
    fake_event = {
        "slug": "nvidia-credit-downgrade-2028",
        "title": "Which AI companies get a credit downgrade before 2028?",
        "endDate": "2028-01-01T00:00:00Z",
        "closed": False,
        "volume": "66000",
        "markets": [
            {
                "question": "Will NVIDIA (NVDA) get a credit rating downgrade before 2028?",
                "groupItemTitle": "NVIDIA",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.56", "0.44"]',
                "oneDayPriceChange": 0.21,
                "oneWeekPriceChange": 0.21,
                "oneMonthPriceChange": None,
                "endDate": "2028-01-01T00:00:00Z",
                "active": True,
                "closed": False,
                "volume": "40000",
            },
            {
                "question": "Will Meta get a credit rating downgrade before 2028?",
                "groupItemTitle": "Meta",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.60", "0.40"]',
                "oneDayPriceChange": 0.01,
                "active": True,
                "closed": False,
                "volume": "26000",
            },
        ],
    }
    card = _extract_event_card(fake_event, scope="stock", match_terms=["NVIDIA", "NVDA"])
    assert card is not None
    # Entity-focused sorting must put NVIDIA first even though Meta has higher prob
    assert card["outcomes"][0]["label"] == "NVIDIA"
    assert card["outcomes"][0]["prob_pct"] == 56.0
    flags = _detect_risk_flags([card])
    assert len(flags) == 1
    assert "56.0%" in flags[0]["reason"]

    # 3. SQLite polymarket snapshot persistence
    with tempfile.TemporaryDirectory() as tmp:
        store = HistoryStore(db_path=Path(tmp) / "test.db")
        saved = store.save_polymarket_snapshots("NVDA", {"scope": "stock", "markets": [card]})
        assert saved == 1
        latest = store.get_latest_polymarket_by_slug("NVDA")
        assert latest["nvidia-credit-downgrade-2028"]["prob_pct"] == 56.0

    # 4. Context markdown & dashboard rendering with Polymarket + Social blocks
    ctx = {
        "code": "NVDA",
        "stock_name": "NVIDIA",
        "market": "us",
        "market_role": "美股分析师",
        "market_phase_context": {"phase": "non_trading", "market_local_time": "2026-11-29"},
        "latest_bar": {"date": "2026-11-27", "close": 140.0, "pct_chg": -1.2},
        "realtime": {"currency": "USD"},
        "trend_analysis": {"bias_ma5": -1.5, "bias_ma10": -2.0, "bias_ma20": -3.0},
        "polymarket": {"enabled": True, "scope": "stock", "markets": [card], "risk_flags": flags},
        "social_intel": {
            "enabled": True,
            "sources_requested": ["reddit", "tiktok"],
            "depth": "default",
            "stats": {"reddit_total": 10, "reddit_upvotes": 500, "tiktok_total": 5, "tiktok_views": 10000, "tiktok_likes": 400},
            "reddit": [{"title": "NVDA thread", "subreddit": "stocks", "date": "2026-11-28", "upvotes": 200, "comments": 50, "url": "https://reddit.com/x", "top_comments": []}],
            "tiktok": [],
        },
        "sources": ["YFinance", "Polymarket(个股)"],
    }
    ctx_md = format_context_markdown(ctx)
    assert "预测市场信号（Polymarket 赔率" in ctx_md
    assert "Polymarket 高风险赔率预警" in ctx_md
    assert "跨平台社交舆情" in ctx_md

    dash_md = render_dashboard_markdown([{
        "code": "NVDA",
        "stock_name": "NVIDIA",
        "sentiment_score": 55,
        "operation_advice": "观望",
        "decision_type": "hold",
        "trend_prediction": "震荡",
        "strategy_name": "event_driven",
        "strategy_display_name": "事件驱动",
        "strategy_fit_score": 82.5,
        "dashboard": {
            "core_conclusion": {"one_sentence": "基本面强劲但治理赔率风险高，暂观望。"},
            "intelligence": {
                "polymarket_signals": [{"market": "2028年前信用降级", "odds": "56%", "change": "+21pct", "impact": "利空风险预警"}],
                "social_pulse": "Reddit担忧监管，TikTok抄底派活跃",
            },
        },
    }])
    assert "Polymarket 赔率信号" in dash_md
    assert "社区情绪（Reddit / TikTok）" in dash_md
    assert "匹配交易策略" in dash_md and "事件驱动" in dash_md


def _make_df_from_ohlcv(open_, high, low, close, vol) -> pd.DataFrame:
    n = len(close)
    dates = pd.date_range("2026-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "amount": close * vol,
        "pct_chg": pd.Series(close).pct_change().fillna(0.0) * 100.0,
    })


def test_auto_strategy_matching():
    specs = load_all_strategies()
    assert len(specs) == 20
    assert specs["bull_trend"].default_priority == 10
    assert "trending_up" in specs["vcp_breakout"].market_regimes

    analyzer = StockTrendAnalyzer(bias_threshold=5.0)

    # 1. Bull trend + low-volume pullback onto MA5 -> shrink_pullback or momentum_quality in top 2
    df_pull = _make_bull_df(80)
    t_pull = analyzer.analyze(df_pull, "600519").to_dict()
    r_pull = match_optimal_strategies(df_pull, t_pull)
    assert r_pull.primary is not None
    assert r_pull.detected_regime == "trending_up"
    top2_pull = [c.name for c in r_pull.top_candidates[:2]]
    assert "shrink_pullback" in top2_pull, f"Expected shrink_pullback in {top2_pull}"

    # 2. Exact 5-bar One Yang Three Yin pattern -> one_yang_three_yin wins
    n = 70
    c = np.linspace(100.0, 120.0, n)
    o = c * 0.997
    h = np.maximum(o, c) * 1.006
    l = np.minimum(o, c) * 0.994
    v = np.full(n, 1_000_000.0)
    # Last 5 bars: big bull -> 3 small shrinking bear bars inside -> bull breakout above bar -5 close
    o[-5], c[-5], h[-5], l[-5], v[-5] = 118.0, 122.0, 122.4, 117.8, 1_800_000.0
    o[-4], c[-4], h[-4], l[-4], v[-4] = 121.8, 121.0, 122.0, 120.5, 900_000.0
    o[-3], c[-3], h[-3], l[-3], v[-3] = 121.0, 120.2, 121.2, 119.6, 750_000.0
    o[-2], c[-2], h[-2], l[-2], v[-2] = 120.2, 119.8, 120.5, 119.2, 650_000.0
    o[-1], c[-1], h[-1], l[-1], v[-1] = 119.9, 123.5, 123.8, 119.7, 1_600_000.0
    df_oyty = _make_df_from_ohlcv(o, h, l, c, v)
    t_oyty = analyzer.analyze(df_oyty, "000001").to_dict()
    r_oyty = match_optimal_strategies(df_oyty, t_oyty)
    assert r_oyty.primary is not None and r_oyty.primary.name == "one_yang_three_yin", (
        f"Expected one_yang_three_yin, got {r_oyty.primary.name} ({[c.name for c in r_oyty.top_candidates[:3]]})"
    )

    # 3. Bottom volume surge after >25% decline -> bottom_volume wins
    n = 70
    c = np.linspace(150.0, 100.0, n)
    o = c * 1.005
    h = o * 1.008
    l = c * 0.992
    v = np.full(n, 1_000_000.0)
    v[-6:-1] = 450_000.0  # prior dry-up
    o[-1], c[-1], h[-1], l[-1], v[-1] = 99.5, 102.5, 103.0, 97.0, 2_200_000.0  # >3x 5d avg + bullish hammer
    df_bot = _make_df_from_ohlcv(o, h, l, c, v)
    t_bot = analyzer.analyze(df_bot, "600000").to_dict()
    r_bot = match_optimal_strategies(df_bot, t_bot)
    assert r_bot.primary is not None and r_bot.primary.name == "bottom_volume", (
        f"Expected bottom_volume, got {r_bot.primary.name} ({[(x.name, x.fit_score) for x in r_bot.top_candidates[:3]]})"
    )
    # Verify RSI mean reversion is penalized under strong bearish waterfall
    rsi_cand = next(x for x in r_bot.all_candidates if x.name == "rsi_mean_reversion")
    assert rsi_cand.fit_score < 30.0

    # 4. Bollinger Squeeze Breakout -> bollinger_squeeze wins
    n = 75
    c = np.concatenate([
        100.0 + 6.0 * np.sin(np.linspace(0, 4 * np.pi, 45)),
        100.0 + 0.35 * np.sin(np.linspace(0, 4 * np.pi, 29)),
        np.array([103.8]),
    ])
    o = c.copy()
    o[-1] = 100.2
    h = np.maximum(o, c) * 1.004
    l = np.minimum(o, c) * 0.996
    v = np.full(n, 800_000.0)
    v[-1] = 1_800_000.0
    df_sq = _make_df_from_ohlcv(o, h, l, c, v)
    t_sq = analyzer.analyze(df_sq, "AAPL").to_dict()
    r_sq = match_optimal_strategies(df_sq, t_sq)
    assert r_sq.primary is not None and r_sq.primary.name in ("bollinger_squeeze", "turtle_donchian", "volume_breakout"), (
        f"Unexpected primary for squeeze breakout: {r_sq.primary.name}"
    )
    assert "bollinger_squeeze" in [x.name for x in r_sq.top_candidates[:2]], (
        f"Expected bollinger_squeeze in top 2, got {[(x.name, x.fit_score) for x in r_sq.top_candidates[:3]]}"
    )

    # 5. Box Oscillation sideways market near box bottom -> box_oscillation / rsi_mean_reversion in top 2
    n = 75
    t_grid = np.linspace(0, 7.45 * np.pi, n)
    c = 100.0 + 6.0 * np.sin(t_grid)
    o = c * 1.002
    h = np.maximum(o, c) * 1.005
    l = np.minimum(o, c) * 0.995
    v = np.full(n, 900_000.0)
    df_box = _make_df_from_ohlcv(o, h, l, c, v)
    t_box = analyzer.analyze(df_box, "000858").to_dict()
    r_box = match_optimal_strategies(df_box, t_box)
    assert r_box.detected_regime in ("sideways", "trending_down")
    top2_box = [x.name for x in r_box.top_candidates[:2]]
    assert "box_oscillation" in top2_box, (
        f"Expected box_oscillation in top 2, got {[(x.name, x.fit_score) for x in r_box.top_candidates[:3]]}"
    )

    # 6. Event-driven Polymarket risk shock (NVDA-like) -> event_driven wins
    pm_shock = {
        "enabled": True,
        "scope": "stock",
        "markets": [
            {
                "slug": "nvda-credit-downgrade",
                "title": "NVDA credit downgrade before 2028?",
                "outcomes": [{"label": "Yes", "prob_pct": 56.0, "delta_1d_pts": 21.0, "delta_1w_pts": 21.0}],
            }
        ],
        "risk_flags": [{"title": "NVDA credit downgrade", "outcome": "Yes", "reason": "56% (+21pct)"}],
    }
    r_ev = match_optimal_strategies(df_box, t_box, polymarket=pm_shock)
    assert r_ev.primary is not None and r_ev.primary.name == "event_driven", (
        f"Expected event_driven, got {r_ev.primary.name} ({[(x.name, x.fit_score) for x in r_ev.top_candidates[:3]]})"
    )

    # 7. Context markdown includes auto-matched strategy header & top-3 table
    ctx_sample = {
        "code": "600519",
        "stock_name": "贵州茅台",
        "market": "cn",
        "market_role": "A股分析师",
        "market_phase_context": {"phase": "non_trading", "market_local_time": "2026-11-29"},
        "latest_bar": {"date": "2026-11-27", "close": 140.0, "pct_chg": -0.8},
        "realtime": {"currency": "CNY"},
        "trend_analysis": t_pull,
        "strategy": {
            "name": r_pull.primary.name,
            "display_name": r_pull.primary.display_name,
            "category": r_pull.primary.category,
            "selection_mode": "auto",
            "fit_score": round(r_pull.primary.fit_score, 1),
            "confidence": r_pull.primary.confidence,
            "matched_reasons": r_pull.primary.reasons,
            "detected_regime": r_pull.detected_regime,
            "detected_regime_zh": r_pull.detected_regime_zh,
            "instructions": specs[r_pull.primary.name].instructions,
        },
        "strategy_routing": r_pull.to_dict(),
        "sources": ["Test"],
    }
    md_out = format_context_markdown(ctx_sample)
    assert "自动匹配最优策略" in md_out
    assert "策略适配度 Top 候选对比" in md_out


def test_mobile_summary_layer():
    # 1. Explicit AI Layer-2 mobile summary (single stock -> no redundant overview, 1 WeCom chunk, no tables)
    payload = {
        "code": "NVDA",
        "stock_name": "NVIDIA Corporation",
        "sentiment_score": 42,
        "operation_advice": "观望",
        "action": "watch",
        "decision_type": "hold",
        "trend_prediction": "空头压制下的弱势筑底",
        "confidence_level": "中",
        "strategy_name": "event_driven",
        "strategy_display_name": "事件驱动",
        "strategy_fit_score": 88.3,
        "dashboard": {
            "core_conclusion": {"one_sentence": "基本面强但技术空头，观望。"},
            "intelligence": {
                "polymarket_signals": [
                    {"market": "平静事件", "odds": "10%", "change": "平稳"},
                    {"market": "高风险事件A", "odds": "83.0%", "change": "1日+33.0pct"},
                    {"market": "高风险事件B", "odds": "68.2%", "change": "1周+57.6pct"},
                    {"market": "中等事件C", "odds": "37.0%", "change": "1日-22.0pct"},
                ],
                "risk_alerts": ["空头排列", "监管风险", "冗余第三条"],
                "positive_catalysts": ["营收翻倍", "超卖修复", "冗余第三条"],
            },
            "phase_decision": {
                "action_window": "非交易日观察（周末休市）",
                "next_check_time": "2026-11-30 美股盘前",
                "data_limitations": ["美股无A股CYQ筹码分布"],
            },
        },
        "ai_mobile_summary": {
            "phase_tag": "非交易日",
            "headline": "千亿业绩托底，但空头缩量与高风险治理赔率并存，暂观望。",
            "news_summary": "11-27 午间国常会首提“国家队”稳市，创业板指大涨11.61%，叠加三季报高增与回购催化。",
            "positive_one_liner": "Q3营收翻倍叠加国常会政策底与回购催化形成强支撑。",
            "risk_one_liner": "短线乖离偏高且治理赔率风险尚未出清。",
            "polymarket_top": [
                "董事离任(27年底前)：**83.0%** (1日+33pct)",
                "年底市值<$4T：**68.2%** (1周+57.6pct)",
                "年底前跌破$125.53：**37.0%** (1日-22pct)",
            ],
            "snapshot_line": "150.49 USD (+0.8%) · 空头排列 · 缩量(0.37) · PE 16.0x",
            "price_levels": {
                "support": "149.2 / 125.0",
                "resistance": "151.7 / 169.3",
                "stop_loss": "124.7",
                "take_profit": "169.3 / 202.1",
            },
            "watch_conditions": [
                "看多触发：放量站稳151.7并突破163.3",
                "风控触发：放量跌破124.7止损",
            ],
            "strategy_execution": {
                "logic": "事件驱动与技术空头共振，右侧确认为先",
                "scenario_strong": "高开冲高不追，持仓逢压力减仓",
                "scenario_trigger": "回踩企稳后分2批建仓（10%+15%）",
                "invalidation": "有效跌破124.7止损离场",
            },
            "next_trigger": "11-30 美股盘前 · 盯量能与MA10争夺",
        },
    }
    hist = {"NVDA": [{"sentiment_score": 44, "operation_advice": "观望"}]}
    # Full template remains completely unchanged
    full_md = render_dashboard_markdown([payload], history_by_code=hist)
    assert "### 📌 核心结论" in full_md and "### 🛡️ 市场阶段决策" in full_md

    # Mobile summary is concise, table-free, 1 WeCom chunk, follows exact user layout, hides CYQ
    mob_md = render_mobile_summary_markdown([payload], history_by_code=hist)
    assert "决策速览（AI 总结）" in mob_md
    assert "分析结果摘要" not in mob_md
    assert "|---|" not in mob_md
    assert "CYQ" not in mob_md
    assert "重要信息速览" in mob_md
    assert "利好催化" in mob_md and "风险警报" in mob_md
    assert "关键压力位" in mob_md
    assert "观察条件" in mob_md
    assert "策略执行方案（事件驱动）" in mob_md
    assert "44 → 42" in mob_md and "-2分" in mob_md
    sanitized = _sanitize_wecom_markdown(mob_md)
    for bad in ("🟡", "🧭", "🛡️", "🗣️"):
        assert bad not in sanitized, f"Unsafe WeCom emoji leaked: {bad}"
    chunks = split_utf8_chunks(sanitized)
    assert len(chunks) == 1, f"Expected 1 WeCom chunk, got {len(chunks)}"

    # Context benchmark & anomaly alert rendering
    ctx_anom = {
        "code": "300308",
        "stock_name": "中际旭创",
        "market": "cn",
        "market_role": "A股分析师",
        "market_phase_context": {"phase": "non_trading", "market_local_time": "2026-11-29"},
        "market_benchmark": [{"name": "创业板指", "current": 2500.0, "change_pct": 11.61}],
        "anomaly_flags": ["个股单日异动(+19.98%)", "创业板指大幅异动(+11.61%)"],
        "latest_bar": {"date": "2026-11-27", "close": 516.15, "pct_chg": 19.98},
        "realtime": {"currency": "CNY"},
        "trend_analysis": {"bias_ma5": 17.87, "bias_ma10": 23.2, "bias_ma20": 13.01},
        "sources": ["Tencent"],
    }
    anom_md = format_context_markdown(ctx_anom)
    assert "当日大盘基准" in anom_md and "创业板指" in anom_md
    assert "显著异动必查提示" in anom_md

    # 2. Automatic fallback distillation when ai_mobile_summary is omitted
    payload_no_ai = dict(payload)
    payload_no_ai.pop("ai_mobile_summary")
    mob_fallback = render_mobile_summary_markdown([payload_no_ai], history_by_code=hist)
    assert "高风险事件A" in mob_fallback and "高风险事件B" in mob_fallback
    assert "平静事件" not in mob_fallback  # capped to top 3 ranked by delta/prob
    assert len(split_utf8_chunks(_sanitize_wecom_markdown(mob_fallback))) == 1

    # 3. Multi-stock mode includes compact overview
    mob_multi = render_mobile_summary_markdown([payload, {**payload, "code": "AAPL", "stock_name": "Apple"}])
    assert "共 **2** 只" in mob_multi and "Apple(AAPL)" in mob_multi


if __name__ == "__main__":
    test_market_normalization()
    test_trend_and_quant_engine()
    test_guardrails_and_renderer()
    test_polymarket_entity_parsing_and_storage()
    test_auto_strategy_matching()
    test_mobile_summary_layer()
    print("ALL_UNIT_TESTS_PASSED")
