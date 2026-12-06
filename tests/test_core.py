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
    resolve_supply_chain_proxies,
)
from src.market_context import detect_market, get_daily_price_limit_pct, normalize_stock_code
from src.pm_quant import _pav_isotonic_decreasing, compute_pm_horizon_signal, parse_pm_markets
from src.price_bounds import backtest_price_bounds, format_price_bounds_markdown, predict_price_bounds
from src.quant_factors import compute_quant_factors
from src.rsi import wilder_rsi
from src.stock_analyzer import StockTrendAnalyzer, TrendStatus
from src.storage import HistoryStore
from src.strategy_loader import load_all_strategies
from src.strategy_router import extract_routing_features, match_optimal_strategies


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


def test_pm_quant_parsing_and_quality_gating():
    # 1. Verify _extract_event_card keeps top-3 display outcomes AND full all_outcomes + quality metadata
    mu_ladder_ev = {
        "slug": "will-mu-hit-week-of-december-7-2026",
        "title": "What will Micron Technology, Inc. (MU) hit Week of December 7 2026?",
        "endDate": "2026-12-12T00:00:00Z",
        "closed": False,
        "liquidity": 25000.0,
        "volume24hr": 8000.0,
        "markets": [
            {"groupItemTitle": "↑ $750", "question": "Will MU hit $750?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.75","0.25"]', "spread": 0.02, "liquidityNum": 5000, "volume24hr": 1500, "active": True, "closed": False},
            {"groupItemTitle": "↑ $780", "question": "Will MU hit $780?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.52","0.48"]', "spread": 0.02, "liquidityNum": 4500, "volume24hr": 1400, "active": True, "closed": False},
            {"groupItemTitle": "↑ $810", "question": "Will MU hit $810?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.32","0.68"]', "spread": 0.03, "liquidityNum": 4000, "volume24hr": 1200, "active": True, "closed": False},
            {"groupItemTitle": "↑ $840", "question": "Will MU hit $840?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.18","0.82"]', "spread": 0.03, "liquidityNum": 3800, "volume24hr": 1100, "active": True, "closed": False},
            {"groupItemTitle": "↑ $870", "question": "Will MU hit $870?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.10","0.90"]', "spread": 0.03, "liquidityNum": 3500, "volume24hr": 900, "active": True, "closed": False},
            {"groupItemTitle": "↑ $900", "question": "Will MU hit $900?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.04","0.96"]', "spread": 0.03, "liquidityNum": 3000, "volume24hr": 700, "active": True, "closed": False},
            {"groupItemTitle": "↓ $700", "question": "Will MU hit $700?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.28","0.72"]', "spread": 0.03, "liquidityNum": 3200, "volume24hr": 800, "active": True, "closed": False},
            {"groupItemTitle": "↓ $600", "question": "Will MU hit $600?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.12","0.88"]', "spread": 0.28, "liquidityNum": 150, "volume24hr": 20, "active": True, "closed": False},
        ],
    }
    card_mu = _extract_event_card(mu_ladder_ev, scope="stock", match_terms=["Micron"])
    assert card_mu is not None
    assert len(card_mu["outcomes"]) == 3
    assert len(card_mu["all_outcomes"]) == 8
    assert card_mu["event_liquidity"] == 25000.0

    # Format B (close above) + non-price revenue guard + Format C (barrier dates) + Market Cap + Gossip filter
    rev_ev = {
        "slug": "will-micron-q1-nand-revenue-be-above",
        "title": "Will Micron Q1 NAND revenue be above __?",
        "endDate": "2026-12-23T00:00:00Z",
        "closed": False,
        "markets": [{"groupItemTitle": "$16.0B", "question": "Will Micron Q1 NAND revenue be above $16.0B?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.76","0.24"]', "spread": 0.04, "liquidityNum": 1000}],
    }
    close_ev = {
        "slug": "mu-close-above-dec",
        "title": "Will Micron (MU) close above ___ end of December?",
        "endDate": "2026-12-31T00:00:00Z",
        "closed": False,
        "liquidity": 18000.0,
        "volume24hr": 5000.0,
        "markets": [
            {"groupItemTitle": "$680", "question": "Close above $680?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.72","0.28"]', "spread": 0.02},
            {"groupItemTitle": "$740", "question": "Close above $740?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.46","0.54"]', "spread": 0.02},
            {"groupItemTitle": "$800", "question": "Close above $800?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.20","0.80"]', "spread": 0.02},
        ],
    }
    barrier_ev = {
        "slug": "nvda-below-125",
        "title": "NVIDIA below pre-Jensen return closing low ($125.53) by...?",
        "endDate": "2026-12-31T00:00:00Z",
        "closed": False,
        "liquidity": 20000.0,
        "volume24hr": 6000.0,
        "markets": [
            {"groupItemTitle": "December 11", "question": "Below $125.53 by Dec 11?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.36","0.64"]', "spread": 0.04, "endDate": "2026-12-11T00:00:00Z"},
            {"groupItemTitle": "December 31", "question": "Below $125.53 by Dec 31?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.52","0.48"]', "spread": 0.04, "endDate": "2026-12-31T00:00:00Z"},
        ],
    }
    mcap_ev = {
        "slug": "nvda-mcap-4t",
        "title": "Nvidia market cap above $4T end of 2026?",
        "endDate": "2026-12-31T00:00:00Z",
        "closed": False,
        "liquidity": 40000.0,
        "volume24hr": 10000.0,
        "markets": [
            {"groupItemTitle": "Named CEO; Under $4T", "question": "Under $4T?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.82","0.18"]', "spread": 0.02},
        ],
    }
    gossip_ev = {
        "slug": "jensen-affairs",
        "title": "How many Jensen Huang affairs will be reported by December 31?",
        "endDate": "2026-12-31T00:00:00Z",
        "closed": False,
        "markets": [{"groupItemTitle": "4", "question": "4 affairs?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.71","0.29"]', "spread": 0.02}],
    }
    crypto_proxy_card = {
        "slug": "what-price-will-bitcoin-hit-in-december-2026",
        "title": "What price will Bitcoin hit in December 2026?",
        "close_date": "2026-12-31",
        "scope": "supply_chain_proxy",
        "event_liquidity": 90000.0,
        "event_volume_24h": 40000.0,
        "proxy_meta": {"proxy_name": "BTC", "yf_ticker": "BTC-USD", "base_beta": 0.55, "direction": 1},
        "outcomes": [],
        "all_outcomes": [
            {"label": "↑ 48,000", "question": "Hit 48,000?", "prob_pct": 13.5, "spread": 0.01, "end_date": "2026-12-31"},
            {"label": "↑ 49,000", "question": "Hit 49,000?", "prob_pct": 6.5, "spread": 0.01, "end_date": "2026-12-31"},
        ],
    }

    card_rev = _extract_event_card(rev_ev, scope="stock")
    card_close = _extract_event_card(close_ev, scope="stock")
    card_bar = _extract_event_card(barrier_ev, scope="stock")
    card_mcap = _extract_event_card(mcap_ev, scope="stock")
    card_gossip = _extract_event_card(gossip_ev, scope="stock")
    assert card_gossip is not None and card_gossip["is_gossip"] is True

    parsed_mu = parse_pm_markets([card_mu, card_rev, card_close], current_price=727.0, market_cap=None, asof_date="2026-12-05")
    assert len(parsed_mu["ladders"]) == 2  # Format A + Format B; revenue was NOT parsed as a price ladder
    assert len(parsed_mu["events"]) == 1   # revenue stays general event
    assert any(d.get("label") == "↓ $600" and "spread" in d.get("reason", "") for d in parsed_mu["dropped"])

    parsed_nvda = parse_pm_markets([card_bar, card_mcap, card_gossip], current_price=138.81, market_cap=3.38e12, asof_date="2026-12-05")
    assert any(b["kind"] == "price_barrier_dates" for b in parsed_nvda["barriers"])
    assert any(b["kind"] == "market_cap_threshold" for b in parsed_nvda["barriers"])
    assert any(d.get("reason") == "gossip_filtered" for d in parsed_nvda["dropped"])

    parsed_crypto = parse_pm_markets([crypto_proxy_card], current_price=200.0, market_cap=None, asof_date="2026-12-05", proxy_spots={"BTC-USD": 45000.0})
    assert len(parsed_crypto["ladders"]) == 1 and parsed_crypto["ladders"][0]["strikes"][0]["strike"] == 48000.0

    # PAV Isotonic check
    iso = _pav_isotonic_decreasing(np.array([0.50, 0.60, 0.30, 0.10]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert np.all(np.diff(iso) <= 1e-12)

    # Dynamic weight sensitivity: high liquidity + tight spread > low liquidity + wide spread
    sig_hi = compute_pm_horizon_signal({"enabled": True, "scope": "stock", "markets": [card_mu]}, current_price=727.0, market_cap=None, asof_date="2026-12-05", horizon_days=5, enable_proxy_corr=False)
    low_liq_card = dict(card_mu)
    low_liq_card["event_liquidity"] = 400.0
    low_liq_card["event_volume_24h"] = 40.0
    low_liq_card["all_outcomes"] = [{**o, "spread": 0.20} for o in card_mu["all_outcomes"]]
    sig_lo = compute_pm_horizon_signal({"enabled": True, "scope": "stock", "markets": [low_liq_card]}, current_price=727.0, market_cap=None, asof_date="2026-12-05", horizon_days=5, enable_proxy_corr=False)
    assert 0.0 < sig_lo["effective_weight"] < sig_hi["effective_weight"] <= 0.65
    assert sig_hi["implied_bounds"] is not None and sig_hi["upper_available"] is True


def test_supply_chain_proxy_resolution_and_isolation():
    p_300308 = resolve_supply_chain_proxies("300308", "中际旭创", "cn")
    assert p_300308 is not None and "AI" in p_300308["theme"]
    assert p_300308["proxies"][0]["yf_ticker"] == "NVDA"

    p_601899 = resolve_supply_chain_proxies("601899", "紫金矿业", "cn")
    assert p_601899 is not None and "黄金" in p_601899["theme"]

    # Unconfigured stock matches via industry_rules keyword fallback
    p_sdgold = resolve_supply_chain_proxies("600547", "山东黄金", "cn", realtime={"industry": "黄金开采"})
    assert p_sdgold is not None and p_sdgold["source"].startswith("industry_rule:")

    # Non-proxy domestic consumer stock -> None (macro fallback)
    p_moutai = resolve_supply_chain_proxies("600519", "贵州茅台", "cn", realtime={"industry": "白酒"})
    assert p_moutai is None

    # Augment mode for crypto stock
    p_mstr = resolve_supply_chain_proxies("MSTR", "MicroStrategy", "us")
    assert p_mstr is not None and p_mstr["mode"] == "augment"

    # Strategy router isolation: supply_chain_proxy must NOT trigger pm_stock_active=True
    df = _make_bull_df(80)
    t_dict = StockTrendAnalyzer().analyze(df, "300308").to_dict()
    pm_proxy = {
        "enabled": True,
        "scope": "supply_chain_proxy",
        "proxy_theme": "AI算力/光模块",
        "markets": [{"slug": "nvda-below", "title": "NVIDIA below $125", "scope": "supply_chain_proxy", "outcomes": [{"label": "Yes", "prob_pct": 53.0, "delta_1d_pts": 20.0, "delta_1w_pts": 20.0}]}],
        "risk_flags": [],
        "proxy_risk_flags": [{"title": "NVIDIA below $125", "outcome": "Yes", "reason": "53%"}],
    }
    feats = extract_routing_features(df, t_dict, t_dict.get("quant_factors") or {}, polymarket=pm_proxy)
    assert feats["pm_stock_active"] is False
    routing = match_optimal_strategies(df, t_dict, polymarket=pm_proxy)
    assert routing.primary is not None and routing.primary.name != "event_driven"


def test_price_bounds_racpe_limits_and_backtest():
    # Daily price limit helper checks
    assert get_daily_price_limit_pct("600519", "cn", "贵州茅台") == 0.10
    assert get_daily_price_limit_pct("300308", "cn", "中际旭创") == 0.20
    assert get_daily_price_limit_pct("688981", "cn", "中芯国际") == 0.20
    assert get_daily_price_limit_pct("830799", "cn", "艾融软件") == 0.30
    assert get_daily_price_limit_pct("600000", "cn", "ST测试") == 0.05
    assert get_daily_price_limit_pct("NVDA", "us", "NVIDIA") is None

    # Build 160-bar synthetic volatile series to test H=1/5/20 bounds, daily limit clamping, and backtest
    rng = np.random.default_rng(42)
    n = 160
    rets = rng.normal(0.0005, 0.035, size=n)
    c = 100.0 * np.exp(np.cumsum(rets))
    o = c * np.exp(rng.normal(0.0, 0.008, size=n))
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.01, 0.012, size=n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.01, 0.012, size=n)))
    v = np.full(n, 1_000_000.0)
    df_vol = _make_df_from_ohlcv(o, h, l, c, v)
    t_res = StockTrendAnalyzer().analyze(df_vol, "600519").to_dict()

    pb_cn = predict_price_bounds(
        df=df_vol,
        code="600519",
        market="cn",
        stock_name="贵州茅台",
        trend_dict=t_res,
        quant_dict=t_res.get("quant_factors"),
        horizons=(1, 5, 20),
        enable_proxy_corr=False,
    )
    assert pb_cn["sufficient_data"] is True
    cur_p = pb_cn["current_price"]
    for hk in ("1", "5", "20"):
        hb = pb_cn["horizons"][hk]
        assert 0 < hb["lower_95"] <= hb["lower_80"] < cur_p < hb["upper_80"] <= hb["upper_95"]
    # 1d CN Main Board hard clamped within +/- 10%
    h1_cn = pb_cn["horizons"]["1"]
    assert h1_cn["upper_95"] <= round(cur_p * 1.10 + 0.02, 2)
    assert h1_cn["lower_95"] >= round(cur_p * 0.90 - 0.02, 2)

    # Polymarket Tier-1 fusion pulls bounds toward PM ladder
    cur_us = float(c[-1])
    asof_dt = pd.Timestamp(df_vol["date"].iloc[-1])
    end_near = (asof_dt + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    pm_card = {
        "slug": "test-us-hit",
        "title": "What will TEST hit this week?",
        "close_date": end_near,
        "scope": "stock",
        "event_liquidity": 60000.0,
        "event_volume_24h": 25000.0,
        "outcomes": [],
        "all_outcomes": [
            {"label": f"↑ ${cur_us * 1.12:.2f}", "question": "Hit up1?", "prob_pct": 25.0, "spread": 0.01, "end_date": end_near},
            {"label": f"↑ ${cur_us * 1.25:.2f}", "question": "Hit up2?", "prob_pct": 8.0, "spread": 0.01, "end_date": end_near},
            {"label": f"↓ ${cur_us * 0.88:.2f}", "question": "Hit dn1?", "prob_pct": 22.0, "spread": 0.01, "end_date": end_near},
            {"label": f"↓ ${cur_us * 0.78:.2f}", "question": "Hit dn2?", "prob_pct": 7.0, "spread": 0.01, "end_date": end_near},
        ],
    }
    pb_pm = predict_price_bounds(
        df=df_vol,
        code="TEST",
        market="us",
        stock_name="Test Corp",
        trend_dict=t_res,
        quant_dict=t_res.get("quant_factors"),
        polymarket={"enabled": True, "scope": "stock", "markets": [pm_card], "risk_flags": []},
        horizons=(1, 5, 20),
        enable_proxy_corr=False,
    )
    h5_pm = pb_pm["horizons"]["5"]
    assert h5_pm["pm_weight"] > 0.35
    assert h5_pm["fused_bounds"]["upper_80"] != h5_pm["quant_bounds"]["upper_80"]
    assert "PM融合权重" in format_price_bounds_markdown(pb_pm)

    # Walk-forward backtest
    bt = backtest_price_bounds(df_vol, "TEST", market="us", horizons=(1, 5, 20), min_train_bars=70)
    assert bt["sufficient_data"] is True
    for hk in ("1", "5", "20"):
        hr = bt["horizons"][hk]
        assert hr["n_eval"] >= 30
        assert 40.0 <= hr["racpe"]["coverage_80_pct"] <= 100.0
        assert hr["racpe"]["coverage_95_pct"] >= hr["racpe"]["coverage_80_pct"]
        assert hr["racpe"]["winkler_80"] > 0


def test_dual_track_storage_and_rendering():
    df_full = _make_bull_df(120)
    df_train = df_full.iloc[:90].copy()
    t_res = StockTrendAnalyzer().analyze(df_train, "MU").to_dict()
    pb = predict_price_bounds(
        df=df_train,
        code="MU",
        market="us",
        stock_name="Micron Technology",
        trend_dict=t_res,
        quant_dict=t_res.get("quant_factors"),
        horizons=(1, 5, 20),
        enable_proxy_corr=False,
    )
    assert pb["sufficient_data"] is True

    with tempfile.TemporaryDirectory() as tmp:
        store = HistoryStore(db_path=Path(tmp) / "pb_test.db")
        cnt1 = store.save_price_bound_predictions("MU", "us", pb, regime="trending_up")
        cnt2 = store.save_price_bound_predictions("MU", "us", pb, regime="trending_up")
        assert cnt1 == 3 and cnt2 == 3
        # Same-day deduplication -> still 3 rows total
        assert len(store.get_price_bound_history("MU", limit=10)) == 3

        # After 6 trading days: 1d and 5d mature, 20d still pending
        ev1 = store.evaluate_matured_predictions("MU", df_full.iloc[:96])
        assert ev1 == 2
        tr1 = store.get_price_bound_track_record("MU")
        assert tr1["total_evaluated"] == 2

        # After 30 trading days: all 3 horizons mature
        ev2 = store.evaluate_matured_predictions("MU", df_full)
        assert ev2 == 1
        tr2 = store.get_price_bound_track_record("MU")
        assert tr2["total_evaluated"] == 3
        assert tr2["quant_avg_winkler"] is not None and tr2["fused_avg_winkler"] is not None

        # Full Dashboard & Mobile Summary rendering with price_bounds
        payload = {
            "code": "MU",
            "stock_name": "Micron Technology",
            "sentiment_score": 68,
            "operation_advice": "买入",
            "action": "buy",
            "decision_type": "buy",
            "trend_prediction": "震荡上行",
            "confidence_level": "中",
            "price_bounds": pb,
            "price_bound_track_record": tr2,
            "dashboard": {
                "core_conclusion": {"one_sentence": "趋势偏强，关注1日/5日预测区间上下沿执行分批策略。"},
                "data_perspective": {
                    "price_position": {
                        "current_price": str(pb["current_price"]),
                        "ma5": "135.0",
                        "ma10": "133.0",
                        "ma20": "130.0",
                        "bias_ma5": "1.5",
                        "bias_status": "健康",
                        "support_level": "133.0",
                        "resistance_level": "142.0",
                    },
                },
            },
        }
        full_md = render_dashboard_markdown([payload])
        assert "价格上下限预测区间（1日 / 5日 / 20日）" in full_md
        assert "历史双轨核验" in full_md

        mob_md = render_mobile_summary_markdown([payload])
        assert "预测区间" in mob_md
        assert "|---|" not in mob_md
        sanitized = _sanitize_wecom_markdown(mob_md)
        for bad in ("🟡", "🧭", "🛡️", "🗣️"):
            assert bad not in sanitized
        chunks = split_utf8_chunks(sanitized)
        assert len(chunks) == 1


if __name__ == "__main__":
    test_market_normalization()
    test_trend_and_quant_engine()
    test_guardrails_and_renderer()
    test_polymarket_entity_parsing_and_storage()
    test_auto_strategy_matching()
    test_mobile_summary_layer()
    test_pm_quant_parsing_and_quality_gating()
    test_supply_chain_proxy_resolution_and_isolation()
    test_price_bounds_racpe_limits_and_backtest()
    test_dual_track_storage_and_rendering()
    print("ALL_UNIT_TESTS_PASSED")
