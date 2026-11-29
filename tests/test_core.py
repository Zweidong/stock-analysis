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
)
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


if __name__ == "__main__":
    test_market_normalization()
    test_trend_and_quant_engine()
    test_guardrails_and_renderer()
    test_polymarket_entity_parsing_and_storage()
    print("ALL_UNIT_TESTS_PASSED")
