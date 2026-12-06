# -*- coding: utf-8 -*-
"""
Decision Dashboard Context Builder, Guardrails, and Markdown Renderer.
Faithful port of ZhuLinsen/daily_stock_analysis/src/analyzer.py,
phase_decision_guardrail.py, and templates/report_markdown.j2.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.data_fetcher import fetch_market_benchmark_snapshot, fetch_stock_bundle
from src.intel_fetcher import (
    fetch_polymarket_signals,
    fetch_social_intel_via_last30days,
)
from src.market_context import (
    get_market_guidelines,
    get_market_phase_context,
    get_market_role,
)
from src.price_bounds import format_price_bounds_markdown, predict_price_bounds
from src.quant_factors import format_quant_factors_summary
from src.stock_analyzer import (
    StockTrendAnalyzer,
    decision_band_for_score,
)
from src.storage import HistoryStore
from src.strategy_loader import load_all_strategies, resolve_strategy
from src.strategy_router import CATEGORY_LABELS_ZH, match_optimal_strategies


CORE_TRADING_DISCIPLINE_ZH = """## 核心交易纪律基线（必须严格遵守）

1. **严进策略（不追高）**：乖离率(MA5) < 2% 为最佳买点区间；2%-5% 可小仓介入；> 5% 严禁追高（直接判定为“观望”；仅强势多头趋势股可适当放宽至 7.5% 轻仓追踪并严设止损）。
2. **趋势交易（顺势而为）**：MA5 > MA10 > MA20 多头排列为做多前提；空头排列坚决不做多；均线发散上行优于均线粘合。
3. **效率优先（筹码与量能）**：缩量回调 > 放量上涨 > 缩量上涨 > 放量下跌；A股筹码 90% 集中度 < 15% 为集中，获利比例 70%-90% 需警惕获利回吐，现价高于平均成本 5%-15% 为健康。
4. **买点偏好（回踩支撑）**：最佳买点为缩量回踩 MA5 支撑；次优买点为回踩 MA10 支撑；跌破 MA20 观望。
5. **风险排查一票否决**：重点排查减持公告、业绩预亏/暴雷、监管处罚、重大诉讼、大额解禁、行业政策利空。
6. **估值关注（PE/PB）**：PE/PB 明显偏高时须在风险点中明确说明。
7. **Canonical 评分与动作口径**：
   - 80-100：强烈买入 (`action=buy`, `decision_type=buy`)
   - 60-79：买入 (`action=buy`, `decision_type=buy`)
   - 40-59：观望 (`action=watch`, `decision_type=hold`)
   - 20-39：减仓 (`action=reduce`, `decision_type=sell`)
   - 0-19：卖出 (`action=sell`, `decision_type=sell`)
   - 若分数与最终动作因护栏降级不一致，必须在 `guardrail_reason` 中说明原因。
8. **市场阶段与防幻觉护栏**：
   - 盘前/非交易日严禁伪造今日盘中走势，且不支持“立即买入/卖出”等即时盘中动作。
   - 缺失数据（如海外市场无筹码分布、无主力资金流）必须诚实标注不可用，严禁编造。
   - 舆情信息必须附带具体日期（YYYY-MM-DD），忽略过期或无明确日期的消息。
9. **预测市场（Polymarket）与价格上下限预测交叉验证**：
   - 重点关注 Polymarket 赔率百分比（%）及其日/周/月变化幅度（pct），忽略成交金额噪音。
   - 若个股直接相关的风险盘口（高管离任、信用降级、财报暴雷、跌破关键价位等）概率 ≥ 50% 或周涨幅 ≥ +15 pct，必须写入 `risk_alerts` 并在综合置信度/仓位建议中体现。
   - 区分三种作用域：`stock`（个股直接盘口）、`supply_chain_proxy`（A股/港股产业链/商品代理盘口，须明确标注 `[产业链代理]` 与传导 β，严禁与个股自身事件混淆）、`macro_fallback`（宏观风向标兜底）。
   - 作战计划中的 `sniper_points` 与报告中的 `price_bounds`（1日 / 5日 / 20日）应与上下文给出的 RACPE + Polymarket 融合区间保持一致性校验。
"""


def _fmt_amount(val: Optional[float], currency: str = "CNY") -> str:
    if val is None:
        return "N/A"
    abs_v = abs(val)
    if currency in ("CNY", "HKD", "TWD"):
        if abs_v >= 1e8:
            return f"{val / 1e8:.2f}亿"
        if abs_v >= 1e4:
            return f"{val / 1e4:.2f}万"
        return f"{val:.2f}"
    if abs_v >= 1e9:
        return f"{val / 1e9:.2f}B {currency}"
    if abs_v >= 1e6:
        return f"{val / 1e6:.2f}M {currency}"
    return f"{val:.2f} {currency}"


def build_analysis_context(
    raw_code: str,
    strategy_name: Optional[str] = "auto",
    days: int = 300,
    bias_threshold: float = 5.0,
    include_polymarket: bool = True,
    pm_keywords: Optional[List[str]] = None,
    social_sources: Optional[List[str]] = None,
    social_depth: str = "default",
    enable_proxy_corr: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete quantitative + technical + fundamental + phase + intel data pipeline
    for a single stock code and return a structured context pack.
    """
    bundle = fetch_stock_bundle(raw_code, days=days)
    code = bundle["code"]
    market = bundle["market"]
    stock_name = bundle["stock_name"]
    df = bundle["df"]

    analyzer = StockTrendAnalyzer(bias_threshold=bias_threshold)
    trend_res = analyzer.analyze(df, code)

    latest_bar: Dict[str, Any] = {}
    prev_bar: Dict[str, Any] = {}
    vol_change_ratio = None
    if df is not None and not df.empty:
        row = df.iloc[-1]
        latest_bar = {
            "date": str(row["date"]),
            "open": round(float(row["open"]), 4),
            "high": round(float(row["high"]), 4),
            "low": round(float(row["low"]), 4),
            "close": round(float(row["close"]), 4),
            "volume": round(float(row["volume"]), 2),
            "amount": round(float(row["amount"]), 2),
            "pct_chg": round(float(row["pct_chg"]), 2),
        }
        if len(df) >= 2:
            p_row = df.iloc[-2]
            prev_bar = {
                "date": str(p_row["date"]),
                "close": round(float(p_row["close"]), 4),
                "volume": round(float(p_row["volume"]), 2),
            }
            if float(p_row["volume"]) > 0:
                vol_change_ratio = round(float(row["volume"]) / float(p_row["volume"]), 2)

    phase_ctx = get_market_phase_context(market, latest_bar.get("date"))
    store = HistoryStore()
    recent_history = store.get_recent(code, limit=5)

    sources_list = list(bundle["sources"])
    errors_list = list(bundle["errors"])

    # Layer A: Polymarket prediction market odds (Default ON, 0 ScrapeCreators credits)
    polymarket_data: Optional[Dict[str, Any]] = None
    if include_polymarket:
        try:
            polymarket_data = fetch_polymarket_signals(
                code=code,
                stock_name=stock_name,
                market=market,
                extra_keywords=pm_keywords,
                realtime=bundle["realtime"],
            )
            prev_by_slug = store.get_latest_polymarket_by_slug(code)
            for m in (polymarket_data.get("markets") or []) + (polymarket_data.get("auxiliary_proxy_markets") or []):
                prev = prev_by_slug.get(m.get("slug", ""))
                outcomes = m.get("outcomes") or []
                if (
                    prev
                    and outcomes
                    and prev.get("prob_pct") is not None
                    and prev.get("top_outcome") == outcomes[0].get("label")
                ):
                    cur_p = outcomes[0].get("prob_pct")
                    if cur_p is not None:
                        m["prev_prob_pct"] = prev["prob_pct"]
                        m["prev_captured_at"] = str(prev.get("captured_at", ""))[:16]
                        m["since_last_run_pts"] = round(float(cur_p) - float(prev["prob_pct"]), 1)
            if polymarket_data.get("markets"):
                store.save_polymarket_snapshots(code, polymarket_data)
                pm_scope = polymarket_data.get("scope")
                if pm_scope == "stock":
                    tag = "Polymarket(个股)"
                elif pm_scope == "supply_chain_proxy":
                    tag = f"Polymarket(产业链代理:{polymarket_data.get('proxy_theme') or '行业'})"
                else:
                    tag = "Polymarket(宏观兜底)"
                sources_list.append(tag)
                if polymarket_data.get("auxiliary_proxy_markets"):
                    sources_list.append(f"Polymarket(关联代理:{polymarket_data.get('proxy_theme') or '资产'})")
            if polymarket_data.get("errors"):
                errors_list.extend(polymarket_data["errors"])
        except Exception as exc:
            errors_list.append(f"Polymarket: {exc}")

    # Layer B: On-demand Reddit / TikTok social intelligence (triggered ONLY when explicitly requested)
    social_intel: Optional[Dict[str, Any]] = None
    if social_sources:
        social_intel = fetch_social_intel_via_last30days(
            code=code,
            stock_name=stock_name,
            market=market,
            sources=social_sources,
            depth=social_depth,
            extra_keywords=pm_keywords,
        )
        if social_intel.get("reddit") or social_intel.get("tiktok"):
            sources_list.append(f"Last30Days({','.join(social_sources)})")
        if social_intel.get("errors"):
            errors_list.extend(social_intel["errors"])

    # Recent 10 bars OHLCV for pattern / K-line inspection
    recent_bars = []
    if df is not None and not df.empty:
        for _, r in df.tail(10).iterrows():
            recent_bars.append({
                "date": str(r["date"]),
                "open": round(float(r["open"]), 3),
                "high": round(float(r["high"]), 3),
                "low": round(float(r["low"]), 3),
                "close": round(float(r["close"]), 3),
                "pct_chg": round(float(r["pct_chg"]), 2),
                "volume": round(float(r["volume"]), 1),
            })

    data_quality_issues: List[str] = []
    if df is None or len(df) < 20:
        data_quality_issues.append("daily_bars_insufficient")
    if not bundle["realtime"]:
        data_quality_issues.append("realtime_quote_fallback")

    trend_dict = trend_res.to_dict()

    # Strategy Selection: Auto-match optimal strategy (default) | Manual override | Disabled
    raw_strat = (strategy_name if strategy_name is not None else "auto").strip()
    raw_strat_lower = raw_strat.lower()
    strategy_spec = None
    routing_dict: Optional[Dict[str, Any]] = None
    strategy_payload: Optional[Dict[str, Any]] = None

    if raw_strat_lower not in ("none", "off", "disable", "disabled"):
        all_specs = load_all_strategies()
        is_auto = raw_strat_lower in ("", "auto")
        routing = match_optimal_strategies(
            df=df,
            trend_dict=trend_dict,
            quant_dict=trend_dict.get("quant_factors"),
            realtime=bundle["realtime"],
            fundamentals=bundle["fundamentals"],
            chip=bundle["chip"],
            capital_flow=bundle["capital_flow"],
            polymarket=polymarket_data,
            social_intel=social_intel,
            top_k=20,
            mode="auto" if is_auto else "manual",
        )
        routing_dict = routing.to_dict()

        if is_auto:
            if routing.primary is not None:
                strategy_spec = all_specs.get(routing.primary.name)
            if strategy_spec is not None and routing.primary is not None:
                sec_spec = all_specs.get(routing.secondary.name) if routing.secondary else None
                strategy_payload = {
                    "name": strategy_spec.name,
                    "display_name": strategy_spec.display_name,
                    "category": strategy_spec.category,
                    "description": strategy_spec.description,
                    "instructions": strategy_spec.instructions,
                    "selection_mode": "auto",
                    "fit_score": round(routing.primary.fit_score, 1),
                    "confidence": routing.primary.confidence,
                    "matched_reasons": list(routing.primary.reasons),
                    "detected_regime": routing.detected_regime,
                    "detected_regime_zh": routing.detected_regime_zh,
                    "fallback_used": routing.fallback_used,
                    "secondary_strategy": (
                        {
                            "name": sec_spec.name,
                            "display_name": sec_spec.display_name,
                            "category": sec_spec.category,
                            "fit_score": round(routing.secondary.fit_score, 1),
                            "reasons": list(routing.secondary.reasons),
                        }
                        if (sec_spec is not None and routing.secondary is not None)
                        else None
                    ),
                }
        else:
            strategy_spec = resolve_strategy(raw_strat)
            if strategy_spec is not None:
                manual_cand = next((c for c in routing.all_candidates if c.name == strategy_spec.name), None)
                strategy_payload = {
                    "name": strategy_spec.name,
                    "display_name": strategy_spec.display_name,
                    "category": strategy_spec.category,
                    "description": strategy_spec.description,
                    "instructions": strategy_spec.instructions,
                    "selection_mode": "manual",
                    "fit_score": round(manual_cand.fit_score, 1) if manual_cand else None,
                    "confidence": manual_cand.confidence if manual_cand else None,
                    "matched_reasons": list(manual_cand.reasons) if manual_cand else [],
                    "detected_regime": routing.detected_regime,
                    "detected_regime_zh": routing.detected_regime_zh,
                    "fallback_used": False,
                    "secondary_strategy": None,
                }

    market_benchmark: List[Dict[str, Any]] = []
    try:
        market_benchmark = fetch_market_benchmark_snapshot(market)
    except Exception:
        market_benchmark = []

    # Dual-track SQLite evaluation & RACPE + Polymarket price upper/lower bounds (1d / 5d / 20d)
    track_record: Dict[str, Any] = {"code": code, "total_evaluated": 0, "by_horizon": {}}
    try:
        store.evaluate_matured_predictions(code, df)
        track_record = store.get_price_bound_track_record(code)
    except Exception as exc:
        errors_list.append(f"PriceBounds评估: {exc}")

    price_bounds = predict_price_bounds(
        df=df,
        code=code,
        market=market,
        stock_name=stock_name,
        trend_dict=trend_dict,
        quant_dict=trend_dict.get("quant_factors"),
        routing_dict=routing_dict,
        realtime=bundle["realtime"],
        fundamentals=bundle["fundamentals"],
        chip=bundle["chip"],
        polymarket=polymarket_data,
        horizons=(1, 5, 20),
        enable_proxy_corr=enable_proxy_corr,
    )
    if price_bounds.get("sufficient_data"):
        try:
            store.save_price_bound_predictions(
                code,
                market,
                price_bounds,
                regime=str((routing_dict or {}).get("detected_regime") or ""),
            )
        except Exception as exc:
            errors_list.append(f"PriceBounds存储: {exc}")

    anomaly_flags: List[str] = []
    try:
        pct_val = latest_bar.get("pct_chg")
        if pct_val is not None and abs(float(pct_val)) >= 4.0:
            anomaly_flags.append(f"个股单日异动({float(pct_val):+.2f}%)")
    except (TypeError, ValueError):
        pass
    try:
        if vol_change_ratio is not None and float(vol_change_ratio) >= 1.8:
            anomaly_flags.append(f"成交显著放量({float(vol_change_ratio):.2f}x)")
    except (TypeError, ValueError):
        pass
    for idx_item in market_benchmark:
        try:
            ipct = float(idx_item.get("change_pct", 0.0))
            if abs(ipct) >= 2.0:
                anomaly_flags.append(f"{idx_item['name']}大幅异动({ipct:+.2f}%)")
        except (TypeError, ValueError):
            pass

    return {
        "code": code,
        "raw_code": raw_code,
        "stock_name": stock_name,
        "market": market,
        "market_role": get_market_role(code),
        "market_guidelines": get_market_guidelines(code),
        "analysis_date": datetime.now().strftime("%Y-%m-%d"),
        "market_phase_context": phase_ctx,
        "market_benchmark": market_benchmark,
        "anomaly_flags": anomaly_flags,
        "latest_bar": latest_bar,
        "prev_bar": prev_bar,
        "volume_change_ratio": vol_change_ratio,
        "recent_bars_10d": recent_bars,
        "realtime": bundle["realtime"],
        "fundamentals": bundle["fundamentals"],
        "chip": bundle["chip"],
        "capital_flow": bundle["capital_flow"],
        "trend_analysis": trend_dict,
        "polymarket": polymarket_data,
        "social_intel": social_intel,
        "strategy": strategy_payload,
        "strategy_routing": routing_dict,
        "price_bounds": price_bounds,
        "price_bound_track_record": track_record,
        "history": recent_history,
        "sources": sources_list,
        "errors": errors_list,
        "data_quality_issues": data_quality_issues,
    }


def format_context_markdown(ctx: Dict[str, Any]) -> str:
    """Format the structured analysis context into a readable Markdown prompt pack."""
    rt = ctx.get("realtime") or {}
    bar = ctx.get("latest_bar") or {}
    trend = ctx.get("trend_analysis") or {}
    qf = trend.get("quant_factors") or {}
    phase = ctx.get("market_phase_context") or {}
    currency = rt.get("currency") or "CNY"

    lines = [
        f"# 📈 {ctx['stock_name']} ({ctx['code']}) 量化与技术上下文",
        f"- **市场**: {ctx['market_role']} (`{ctx['market']}`) | **币种**: {currency} | **数据源**: {', '.join(ctx.get('sources') or ['无'])}",
        f"- **市场阶段**: `{phase.get('phase')}` ({phase.get('market_local_time')}) | **建议窗口**: {phase.get('suggested_action_window')} | **下次检查**: {phase.get('suggested_next_check')}",
    ]
    if phase.get("warnings"):
        for w in phase["warnings"]:
            lines.append(f"- ⚠️ {w}")
    benchmarks = ctx.get("market_benchmark") or []
    if benchmarks:
        bm_str = " | ".join(f"{b['name']} {b['current']} ({b['change_pct']:+.2f}%)" for b in benchmarks)
        lines.append(f"- **当日大盘基准**: {bm_str}")
    anomalies = ctx.get("anomaly_flags") or []
    if anomalies:
        lines.append(
            f"- 🚨 **显著异动必查提示**: {'、'.join(anomalies)} — 综合报告前必须联网追查【最新交易日大盘/重磅政策催化（如国常会/央行/国家队/监管）+ 个股异动归因 + 板块联动】！"
        )

    def _fmt_num(v: Any, digits: int = 2) -> str:
        if v is None:
            return "N/A"
        try:
            return f"{float(v):.{digits}f}"
        except (TypeError, ValueError):
            return str(v)

    lines.extend([
        "",
        "## 1. 最新行情与估值",
        f"| 指标 | 数值 | 指标 | 数值 |",
        f"|------|------|------|------|",
        f"| 最新收盘/现价 ({bar.get('date', 'N/A')}) | **{bar.get('close', 'N/A')} {currency}** ({bar.get('pct_chg', 'N/A')}%) | 60日涨跌幅 | {rt.get('change_60d', 'N/A')}% |",
        f"| 开/高/低 | {bar.get('open', 'N/A')} / {bar.get('high', 'N/A')} / {bar.get('low', 'N/A')} | 较昨日量比 | {ctx.get('volume_change_ratio', 'N/A')}x |",
        f"| PE (动态/TTM) | {_fmt_num(rt.get('pe_ratio'))} | PB | {_fmt_num(rt.get('pb_ratio'))} |",
        f"| 换手率 | {rt.get('turnover_rate', 'N/A')}% | 实时量比 | {rt.get('volume_ratio', 'N/A')} |",
        f"| 总市值 | {_fmt_amount(rt.get('total_mv'), currency)} | 行业 | {rt.get('industry') or rt.get('sector') or 'N/A'} |",
    ])

    lines.extend([
        "",
        "## 2. 趋势交易分析（100分技术评分体系）",
        f"- **趋势状态**: {trend.get('trend_status')} | {trend.get('ma_alignment')} | 趋势强度: {trend.get('trend_strength')}/100",
        f"- **均线与乖离**: MA5={trend.get('ma5')} ({trend.get('bias_ma5'):+.2f}%) | MA10={trend.get('ma10')} ({trend.get('bias_ma10'):+.2f}%) | MA20={trend.get('ma20')} ({trend.get('bias_ma20'):+.2f}%) | MA60={trend.get('ma60')}",
        f"- **量能状态**: {trend.get('volume_status')} (5日量比 {trend.get('volume_ratio_5d')}) — {trend.get('volume_trend')}",
        f"- **MACD(12,26,9)**: {trend.get('macd_status')} | DIF={trend.get('macd_dif')} DEA={trend.get('macd_dea')} BAR={trend.get('macd_bar')} | {trend.get('macd_signal')}",
        f"- **RSI(Wilder)**: {trend.get('rsi_status')} | RSI6={trend.get('rsi_6')} RSI12={trend.get('rsi_12')} RSI24={trend.get('rsi_24')} | {trend.get('rsi_signal')}",
        f"- **支撑 / 压力位**: 支撑={trend.get('support_levels')} | 20日压力={trend.get('resistance_levels')}",
        f"- **系统量化评分**: **{trend.get('signal_score')}/100 ({trend.get('buy_signal')})** | 分项: `{trend.get('score_breakdown')}`",
        "- **看多/支持理由**: " + ("；".join(trend.get("signal_reasons") or ["无"])),
        "- **风险因素**: " + ("；".join(trend.get("risk_factors") or ["无"])),
    ])

    if qf:
        lines.extend(["", "## 3. 多因子量化指标（14组机构因子）", format_quant_factors_summary(qf)])
        if qf.get("factor_signals"):
            lines.append("- **触发因子信号**: " + "；".join(qf["factor_signals"]))

    pb = ctx.get("price_bounds")
    if pb:
        lines.extend([
            "",
            "## 3.5 量化价格上下限预测（1日 / 5日 / 20日 · RACPE + Polymarket 融合）",
            format_price_bounds_markdown(pb, track_record=ctx.get("price_bound_track_record")),
        ])

    # Fundamentals
    fund = ctx.get("fundamentals") or {}
    fin = fund.get("financial_report") or {}
    div = fund.get("dividend") or {}
    if any(v is not None for v in fin.values()) or any(v is not None for v in div.values()):
        fin_cur = fin.get("currency") or currency
        lines.extend([
            "",
            "## 4. 基本面与分红",
            f"- 营收: {_fmt_amount(fin.get('revenue'), fin_cur)} (同比 {fin.get('revenue_growth_pct', 'N/A')}%) | 归母净利: {_fmt_amount(fin.get('net_profit_parent'), fin_cur)} (同比 {fin.get('earnings_growth_pct', 'N/A')}%)",
            f"- 毛利率: {fin.get('gross_margin_pct', 'N/A')}% | ROE: {fin.get('roe_pct', 'N/A')}% | 经营现金流: {_fmt_amount(fin.get('operating_cash_flow'), fin_cur)}",
            f"- TTM每股分红: {div.get('ttm_cash_dividend_per_share', 'N/A')} | 股息率: {div.get('ttm_dividend_yield_pct', 'N/A')}% | 分析师目标均价: {fin.get('analyst_target_mean', 'N/A')} ({fin.get('recommendation_key', 'N/A')})",
        ])

    # Chip & Capital Flow
    chip = ctx.get("chip")
    flow = ctx.get("capital_flow")
    if chip or flow:
        lines.extend(["", "## 5. 筹码与主力资金（A股）"])
        if chip:
            c90 = f"{chip['concentration_90'] * 100:.2f}%" if chip.get("concentration_90") is not None else "N/A"
            c70 = f"{chip['concentration_70'] * 100:.2f}%" if chip.get("concentration_70") is not None else "N/A"
            lines.append(
                f"- **筹码分布** ({chip.get('date')}): 获利比例 **{chip['profit_ratio'] * 100:.1f}%** | 平均成本 {chip['avg_cost']} | 90%集中度 {c90} | 70%集中度 {c70} | 状态: {chip.get('chip_status')}"
            )
        if flow:
            lines.append(
                f"- **主力资金流** ({flow.get('date')}): 当日 {_fmt_amount(flow.get('main_net_inflow'), 'CNY')} | 5日累计 {_fmt_amount(flow.get('inflow_5d'), 'CNY')} | 10日累计 {_fmt_amount(flow.get('inflow_10d'), 'CNY')}"
            )

    # Polymarket Prediction Market Signals
    pm = ctx.get("polymarket")
    if pm and pm.get("enabled"):
        pm_scope = pm.get("scope")
        if pm_scope == "stock":
            scope_label = "个股直接盘口"
        elif pm_scope == "supply_chain_proxy":
            scope_label = f"产业链代理盘口（{pm.get('proxy_theme') or '关联资产'}）· 仅作外部传导参考"
        else:
            scope_label = "无直接个股盘口，已自动附带宏观风向标参考"
        lines.extend(["", f"## 6. 预测市场信号（Polymarket 赔率 · {scope_label}）"])
        pm_markets = list(pm.get("markets") or []) + list(pm.get("auxiliary_proxy_markets") or [])
        if pm_markets:
            lines.append("| 预测事件 | 核心概率（%） | 近期变动 | 较上次分析 | 截止日 |")
            lines.append("|---------|-------------|---------|-----------|--------|")
            for m in pm_markets:
                outs = m.get("outcomes") or []
                if not outs:
                    continue
                top = outs[0]
                odds_parts = [f"{o['label']}: **{o['prob_pct']:.1f}%**" for o in outs[:2]]
                odds_str = " / ".join(odds_parts)
                deltas = []
                if top.get("delta_1d_pts") is not None and abs(top["delta_1d_pts"]) >= 0.5:
                    deltas.append(f"1日 {top['delta_1d_pts']:+.1f}pct")
                if top.get("delta_1w_pts") is not None and abs(top["delta_1w_pts"]) >= 0.5:
                    deltas.append(f"1周 {top['delta_1w_pts']:+.1f}pct")
                if top.get("delta_1m_pts") is not None and abs(top["delta_1m_pts"]) >= 0.5:
                    deltas.append(f"1月 {top['delta_1m_pts']:+.1f}pct")
                delta_str = ", ".join(deltas) if deltas else "平稳"
                if m.get("since_last_run_pts") is not None:
                    prev_str = f"{m['since_last_run_pts']:+.1f}pct (上次 {m.get('prev_prob_pct')}%)"
                else:
                    prev_str = "首次记录"
                p_meta = m.get("proxy_meta") or {}
                if p_meta:
                    prefix = f"[代理:{p_meta.get('proxy_name', '')} β={p_meta.get('base_beta', '')}] "
                elif m.get("macro_tag"):
                    prefix = f"[{m['macro_tag']}] "
                else:
                    prefix = ""
                lines.append(f"| {prefix}[{m['title']}]({m['url']}) | {odds_str} | {delta_str} | {prev_str} | {m.get('close_date', 'N/A')} |")
            if pm.get("risk_flags"):
                lines.append("")
                lines.append("- **🚨 Polymarket 高风险赔率预警**:")
                for rf in pm["risk_flags"]:
                    lines.append(f"  - {rf['title']}（{rf['outcome']}）：{rf['reason']}")
            if pm.get("proxy_risk_flags"):
                lines.append("")
                lines.append("- **⚠️ 产业链代理高风险提示**:")
                for prf in pm["proxy_risk_flags"]:
                    p_tag = f"[{prf['proxy_name']}] " if prf.get("proxy_name") else ""
                    lines.append(f"  - {p_tag}{prf['title']}（{prf['outcome']}）：{prf['reason']}")
        else:
            lines.append("- 暂未检索到活跃 Polymarket 盘口。")

    # On-Demand Social Intelligence (Reddit / TikTok)
    social = ctx.get("social_intel")
    if social and social.get("enabled"):
        st_info = social.get("stats") or {}
        lines.extend([
            "",
            f"## 7. 跨平台社交舆情（{', '.join(social.get('sources_requested') or [])} · 深度={social.get('depth', 'default')}）",
            f"- **覆盖统计**: Reddit {st_info.get('reddit_total', 0)} 帖（{st_info.get('reddit_upvotes', 0)} 赞） | TikTok {st_info.get('tiktok_total', 0)} 视频（{st_info.get('tiktok_views', 0)} 播放 / {st_info.get('tiktok_likes', 0)} 赞）",
        ])
        if social.get("reddit"):
            lines.append("- **🟠 Reddit 热门讨论**:")
            for r_it in social["reddit"][:5]:
                lines.append(f"  - [{r_it['title']}]({r_it['url']})（r/{r_it['subreddit']}, {r_it['date']}, {r_it['upvotes']}赞/{r_it['comments']}评）")
                for c in (r_it.get("top_comments") or [])[:1]:
                    lines.append(f"    - 热评 u/{c['author']} ({c['score']}赞): {c['excerpt']}")
        if social.get("tiktok"):
            lines.append("- **🎵 TikTok 热门视频**:")
            for t_it in social["tiktok"][:5]:
                lines.append(f"  - [{t_it['title']}]({t_it['url']})（@{t_it['author']}, {t_it['date']}, {t_it['views']}播/{t_it['likes']}赞）")
                for c in (t_it.get("top_comments") or [])[:1]:
                    lines.append(f"    - 热评 @{c['author']} ({c['likes']}赞): {c['excerpt']}")
        if social.get("errors"):
            for err in social["errors"]:
                lines.append(f"- ⚠️ {err}")

    if ctx.get("strategy"):
        st = ctx["strategy"]
        routing = ctx.get("strategy_routing") or {}
        mode_tag = "🤖 自动匹配最优策略" if st.get("selection_mode") == "auto" else "🎯 手动指定策略"
        lines.extend([
            "",
            f"## 8. 激活策略视角（{mode_tag}）：{st['display_name']} (`{st['name']}`)",
        ])
        if st.get("detected_regime_zh") or st.get("fit_score") is not None:
            fit_txt = f"适配度 **{st['fit_score']}/100**（置信度：{st.get('confidence', '中')}）" if st.get("fit_score") is not None else ""
            reg_txt = f"市场状态：**{st['detected_regime_zh']}** (`{st.get('detected_regime')}`)" if st.get("detected_regime_zh") else ""
            meta_line = " | ".join(p for p in (reg_txt, fit_txt) if p)
            if meta_line:
                lines.append(f"- {meta_line}")
        if st.get("matched_reasons"):
            lines.append("- **匹配依据**: " + "；".join(st["matched_reasons"]))
        if st.get("secondary_strategy"):
            sec = st["secondary_strategy"]
            sec_cat = CATEGORY_LABELS_ZH.get(sec.get("category", ""), sec.get("category", ""))
            lines.append(
                f"- **辅助交叉验证视角**: {sec['display_name']} (`{sec['name']}`, {sec_cat}, 适配度 {sec['fit_score']}/100)"
            )
        top_cands = routing.get("top_candidates") or []
        if top_cands:
            lines.extend([
                "",
                "### 🧭 策略适配度 Top 候选对比",
                "| 排名 | 策略ID | 名称 | 分类 | 适配度 | 匹配依据 |",
                "|------|--------|------|------|--------|----------|",
            ])
            for idx, cand in enumerate(top_cands[:3], start=1):
                mark = "⭐ " if cand["name"] == st["name"] else ""
                r_txt = "；".join((cand.get("reasons") or [])[:2]) or "常规适配"
                lines.append(
                    f"| {idx} | `{cand['name']}` | {mark}{cand['display_name']} | {cand.get('category_zh', cand.get('category', ''))} | {cand['fit_score']} | {r_txt} |"
                )
        lines.extend(["", st["instructions"]])

    if ctx.get("history"):
        lines.extend(["", "## 9. 历史分析对比"])
        lines.append("| 时间 | 评分 | 建议 | 趋势判断 |")
        lines.append("|------|------|------|----------|")
        for h in ctx["history"]:
            lines.append(
                f"| {str(h.get('created_at', ''))[:16]} | {h.get('sentiment_score', 'N/A')} | {h.get('operation_advice', 'N/A')} | {h.get('trend_prediction', 'N/A')} |"
            )

    return "\n".join(lines)


# ============================================================
# Guardrails & Validation
# ============================================================

def apply_decision_guardrails(payload: Dict[str, Any], phase_context: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str]]:
    """
    Enforce ZhuLinsen/daily_stock_analysis guardrails on a Decision Dashboard payload:
    1. Canonical 5-band score <-> action / decision_type alignment
    2. Phase-aware non-intraday action safety (premarket / non_trading cannot advise immediate intraday trade)
    3. Core degraded data confidence cap
    4. Required field completeness check
    """
    adjustments: List[str] = []
    score = payload.get("sentiment_score")
    band = decision_band_for_score(score)
    if band is not None:
        if not payload.get("action"):
            payload["action"] = band.action
        if not payload.get("decision_type"):
            payload["decision_type"] = band.decision_type
        if not payload.get("operation_advice"):
            payload["operation_advice"] = band.label_zh
        # Check conflict without guardrail_reason
        if (
            payload.get("action") in ("hold", "watch")
            and band.action in ("buy", "reduce", "sell")
            and not str(payload.get("guardrail_reason") or "").strip()
        ):
            payload["guardrail_reason"] = f"评分({score})与最终动作({payload.get('action')})存在护栏降级，须谨慎确认。"
            adjustments.append("guardrail_reason_filled")

    dash = payload.setdefault("dashboard", {})
    phase_dec = dash.setdefault("phase_decision", {})
    if phase_context:
        phase_dec.setdefault("phase_context", {"phase": phase_context.get("phase")})
        phase = phase_context.get("phase")
        if phase in ("premarket", "non_trading", "unknown"):
            imm = str(phase_dec.get("immediate_action") or "")
            if any(tok in imm for tok in ("立即买入", "马上买入", "立即卖出", "马上卖出", "立即加仓")):
                phase_dec["immediate_action"] = "等待确认（非交易时段不支持即时盘中买卖）"
                adjustments.append("non_intraday_action_adjusted")
                if payload.get("confidence_level") == "高":
                    payload["confidence_level"] = "中"
                    adjustments.append("confidence_capped_non_intraday")

    return payload, adjustments


# ============================================================
# Official Markdown Decision Dashboard Renderer
# ============================================================

def _signal_emoji(decision_type: str, score: Any) -> str:
    if decision_type == "buy":
        return "🟢"
    if decision_type == "sell":
        return "🔴"
    try:
        s = int(score)
        if s >= 60:
            return "🟢"
        if s < 40:
            return "🔴"
    except Exception:
        pass
    return "🟡"


def _pm_scope_badge_zh(pb: Dict[str, Any]) -> str:
    scope = str(pb.get("pm_scope") or pb.get("scope") or "none")
    theme = pb.get("pm_proxy_theme") or pb.get("proxy_theme")
    if scope == "stock":
        return "个股盘口"
    if scope == "supply_chain_proxy":
        return f"产业链代理({theme})" if theme else "产业链代理"
    if scope == "macro_fallback":
        return "宏观兜底"
    return "纯量化"


def _extract_pb_horizon_entry(pb: Dict[str, Any], hk: str) -> Optional[Dict[str, Any]]:
    horizons = pb.get("horizons") or {}
    if isinstance(horizons, dict):
        entry = horizons.get(hk) or horizons.get(int(hk))
        if isinstance(entry, dict):
            return entry
    alt = pb.get(f"d{hk}")
    return alt if isinstance(alt, dict) else None


def _render_price_bounds_dashboard_block(
    pb: Dict[str, Any],
    track_record: Optional[Dict[str, Any]] = None,
) -> List[str]:
    if not isinstance(pb, dict) or not pb:
        return []
    if pb.get("sufficient_data") is False:
        return []

    rows: List[str] = []
    for hk in ("1", "5", "20"):
        h = _extract_pb_horizon_entry(pb, hk)
        if not h:
            continue
        fb = h.get("fused_bounds") or h
        qb = h.get("quant_bounds") or {}
        l80, u80 = fb.get("lower_80"), fb.get("upper_80")
        l95, u95 = fb.get("lower_95"), fb.get("upper_95")
        if l80 is None or u80 is None:
            continue
        core_str = f"{l80} – {u80}"
        ext_str = f"{l95} – {u95}" if (l95 is not None and u95 is not None) else "N/A"
        q_str = f"{qb.get('lower_80')} – {qb.get('upper_80')}" if (qb.get("lower_80") is not None and qb.get("upper_80") is not None) else "N/A"
        pm_w = h.get("pm_weight_pct")
        if pm_w is None:
            pm_w = pb.get("pm_primary_weight_pct") or pb.get("pm_weight_pct") or 0.0
        notes = list(h.get("structural_anchors") or [])
        if h.get("limit_clamped"):
            notes.append("涨跌停截断")
        if h.get("note"):
            notes.append(str(h["note"]))
        elif h.get("pm_implied_bounds"):
            notes.append("PM阶梯直接校准")
        note_txt = "；".join(notes) if notes else str(h.get("pm_tier") or "RACPE校准")
        rows.append(f"| **{hk}日** | **{core_str}** | {ext_str} | {q_str} | **{pm_w}%** | {note_txt} |")

    if not rows:
        return []

    scope_zh = _pm_scope_badge_zh(pb)
    pm_pct = pb.get("pm_primary_weight_pct") if pb.get("pm_primary_weight_pct") is not None else pb.get("pm_weight_pct")
    hdr_meta = f"Polymarket 口径: `{scope_zh}`" + (f" · 主融合权重 **{pm_pct}%**" if pm_pct is not None else "")
    out = [
        "",
        f"#### 📐 价格上下限预测区间（1日 / 5日 / 20日）",
        f"*{hdr_meta}*",
        "",
        "| 周期 | 核心区间 (80%) | 极端边界 (95%) | 纯量化基准 (80%) | PM权重 | 结构共振 / 说明 |",
        "|------|----------------|----------------|------------------|--------|-----------------|",
        *rows,
    ]
    for w in pb.get("warnings") or []:
        out.append(f"- ⚠️ {w}")

    tr = track_record or pb.get("track_record")
    if isinstance(tr, dict) and tr.get("total_evaluated", 0) > 0:
        out.append(
            f"- *📜 历史双轨核验 ({tr['total_evaluated']}笔已到期)*: 纯量化80%命中 **{tr.get('quant_hit_80_pct', 0):.1f}%** (Winkler {tr.get('quant_avg_winkler', 'N/A')}) vs PM融合 **{tr.get('fused_hit_80_pct', 0):.1f}%** (Winkler {tr.get('fused_avg_winkler', 'N/A')})"
        )
    return out


def render_dashboard_markdown(
    results: List[Dict[str, Any]],
    history_by_code: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> str:
    """Render one or more Decision Dashboard payloads in the official report_markdown.j2 format."""
    history_by_code = history_by_code or {}
    report_date = datetime.now().strftime("%Y-%m-%d")
    report_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    buy_cnt = sum(1 for r in results if r.get("decision_type") == "buy")
    hold_cnt = sum(1 for r in results if r.get("decision_type") == "hold")
    sell_cnt = sum(1 for r in results if r.get("decision_type") == "sell")

    lines = [
        f"# 🎯 {report_date} 决策仪表盘",
        "",
        f"> 共分析 **{len(results)}** 只标的 | 🟢买入:{buy_cnt} 🟡观望/持有:{hold_cnt} 🔴卖出/减仓:{sell_cnt}",
        "",
        "## 📊 分析结果摘要",
        "",
    ]

    for r in results:
        emoji = _signal_emoji(r.get("decision_type", "hold"), r.get("sentiment_score"))
        lines.append(
            f"{emoji} **{r.get('stock_name', '')}({r.get('code', '')})**: {r.get('operation_advice', '观望')} | 评分 **{r.get('sentiment_score', 'N/A')}** | {r.get('trend_prediction', '震荡')} | 置信度:{r.get('confidence_level', '中')}"
        )

    lines.append("\n---")

    for r in results:
        code = r.get("code", "")
        name = r.get("stock_name", code)
        emoji = _signal_emoji(r.get("decision_type", "hold"), r.get("sentiment_score"))
        dash = r.get("dashboard") or {}
        intel = dash.get("intelligence") or {}
        core = dash.get("core_conclusion") or {}
        dp = dash.get("data_perspective") or {}
        battle = dash.get("battle_plan") or {}
        phase = dash.get("phase_decision") or {}
        attr = dash.get("signal_attribution") or {}

        lines.append(f"\n## {emoji} {name} ({code})")

        # 1. Core Conclusion
        lines.append("\n### 📌 核心结论")
        lines.append(
            f"**{core.get('signal_type') or (emoji + ' ' + str(r.get('operation_advice', '观望')))}** | {r.get('trend_prediction', '震荡')} | 评分 **{r.get('sentiment_score', 'N/A')}/100** | 置信度：**{r.get('confidence_level', '中')}**"
        )
        strat_label = r.get("strategy_display_name") or r.get("strategy_name")
        if strat_label:
            strat_id = r.get("strategy_name")
            strat_fit = r.get("strategy_fit_score")
            strat_txt = f"{strat_label} (`{strat_id}`)" if (strat_id and strat_label != strat_id) else f"`{strat_label}`"
            if strat_fit is not None:
                strat_txt += f" · 适配度 {strat_fit}/100"
            lines.append(f"- 🧭 **匹配交易策略**: {strat_txt}")
        if r.get("guardrail_reason"):
            lines.append(f"> 🛡️ **护栏说明**: {r['guardrail_reason']}")
        lines.append(f"\n> **一句话决策**: {core.get('one_sentence') or r.get('analysis_summary', '')}")
        lines.append(f"\n⏰ **时效性**: {core.get('time_sensitivity', '不急')}")

        pos_adv = core.get("position_advice") or {}
        if pos_adv:
            lines.extend([
                "",
                "| 持仓状态 | 操作建议 |",
                "|---------|---------|",
                f"| 🆕 **空仓者** | {pos_adv.get('no_position', r.get('operation_advice', '观望'))} |",
                f"| 💼 **持仓者** | {pos_adv.get('has_position', '继续观察')} |",
            ])

        # 2. Intelligence
        if intel:
            lines.append("\n### 📰 重要信息速览")
            if intel.get("sentiment_summary"):
                lines.append(f"- **💭 舆情情绪**: {intel['sentiment_summary']}")
            if intel.get("earnings_outlook"):
                lines.append(f"- **📊 业绩预期**: {intel['earnings_outlook']}")
            if intel.get("latest_news"):
                lines.append(f"- **📢 最新动态**: {intel['latest_news']}")
            if intel.get("polymarket_signals"):
                lines.append("\n**📊 Polymarket 赔率信号**:")
                for ps in intel["polymarket_signals"]:
                    if isinstance(ps, dict):
                        chg = f"（{ps['change']}）" if ps.get("change") else ""
                        imp = f" → {ps['impact']}" if ps.get("impact") else ""
                        lines.append(f"- **{ps.get('market', '')}**: {ps.get('odds', '')}{chg}{imp}")
                    else:
                        lines.append(f"- {ps}")
            if intel.get("social_pulse"):
                lines.append(f"\n- **🗣️ 社区情绪（Reddit / TikTok）**: {intel['social_pulse']}")
            if intel.get("risk_alerts"):
                lines.append("\n**🚨 风险警报**:")
                for a in intel["risk_alerts"]:
                    lines.append(f"- {a}")
            if intel.get("positive_catalysts"):
                lines.append("\n**✨ 利好催化**:")
                for c in intel["positive_catalysts"]:
                    lines.append(f"- {c}")

        # 3. Data Perspective
        pb_payload = r.get("price_bounds") or dp.get("price_bounds")
        if dp or pb_payload:
            lines.append("\n### 📊 数据透视")
            tr = dp.get("trend_status") or {}
            if tr:
                bull_txt = "✅ 是" if tr.get("is_bullish") else "❌ 否"
                lines.append(
                    f"**均线排列**: {tr.get('ma_alignment', 'N/A')} | **多头排列**: {bull_txt} | **趋势强度**: {tr.get('trend_score', 'N/A')}/100"
                )
            pp = dp.get("price_position") or {}
            if pp:
                lines.extend([
                    "",
                    "| 价格指标 | 数值 |",
                    "|---------|------|",
                    f"| 当前价格 | {pp.get('current_price', 'N/A')} |",
                    f"| MA5 / MA10 / MA20 | {pp.get('ma5', 'N/A')} / {pp.get('ma10', 'N/A')} / {pp.get('ma20', 'N/A')} |",
                    f"| 乖离率 (MA5) | {pp.get('bias_ma5', 'N/A')}% ({pp.get('bias_status', 'N/A')}) |",
                    f"| 关键支撑位 | {pp.get('support_level', 'N/A')} |",
                    f"| 关键压力位 | {pp.get('resistance_level', 'N/A')} |",
                ])
            if pb_payload:
                lines.extend(_render_price_bounds_dashboard_block(pb_payload, r.get("price_bound_track_record")))
            vol = dp.get("volume_analysis") or {}
            if vol:
                lines.append(
                    f"\n**量能分析**: 量比 {vol.get('volume_ratio', 'N/A')} ({vol.get('volume_status', 'N/A')}) | 换手率 {vol.get('turnover_rate', 'N/A')}%"
                )
                if vol.get("volume_meaning"):
                    lines.append(f"💡 *{vol['volume_meaning']}*")
            chip = dp.get("chip_structure") or {}
            if chip:
                lines.append(
                    f"\n**筹码结构**: 获利比例 {chip.get('profit_ratio', 'N/A')} | 平均成本 {chip.get('avg_cost', 'N/A')} | 集中度 {chip.get('concentration', 'N/A')} | 健康度: {chip.get('chip_health', 'N/A')}"
                )

        # 4. Phase Decision
        if phase:
            lines.extend([
                "\n### 🛡️ 市场阶段决策",
                "",
                "| 行动窗口 | 即时动作 | 下次检查点 |",
                "|---------|---------|---------|",
                f"| {phase.get('action_window', 'N/A')} | {phase.get('immediate_action', 'N/A')} | {phase.get('next_check_time', 'N/A')} |",
            ])
            if phase.get("watch_conditions"):
                lines.append("\n**观察条件**:")
                for w in phase["watch_conditions"]:
                    lines.append(f"- {w}")
            if phase.get("confidence_reason"):
                lines.append(f"\n**置信度理由**: {phase['confidence_reason']}")
            if phase.get("data_limitations"):
                lines.append("\n**数据限制**:")
                for d in phase["data_limitations"]:
                    lines.append(f"- {d}")

        # 5. Signal Attribution
        if attr:
            lines.extend([
                "\n### 🎯 信号归因",
                f"- 📈 技术指标: {attr.get('technical_indicators', 'N/A')}% | 📰 新闻舆情: {attr.get('news_sentiment', 'N/A')}% | 💼 基本面: {attr.get('fundamentals', 'N/A')}% | 🌐 市场环境: {attr.get('market_conditions', 'N/A')}%",
                f"- 🟢 **最强看多信号**: {attr.get('strongest_bullish_signal', 'N/A')}",
                f"- 🔴 **最强看空信号**: {attr.get('strongest_bearish_signal', 'N/A')}",
            ])

        # 6. Battle Plan
        if battle:
            lines.append("\n### 🎯 作战计划")
            sp = battle.get("sniper_points") or {}
            if sp:
                lines.extend([
                    "",
                    "| 关键点位 | 价格与逻辑 |",
                    "|---------|-----------|",
                    f"| 🎯 理想买入点 | {sp.get('ideal_buy', 'N/A')} |",
                    f"| 🔵 次优买入点 | {sp.get('secondary_buy', 'N/A')} |",
                    f"| 🛑 止损位 | {sp.get('stop_loss', 'N/A')} |",
                    f"| 🎊 目标止盈位 | {sp.get('take_profit', 'N/A')} |",
                ])
            ps = battle.get("position_strategy") or {}
            if ps:
                lines.append(f"\n**💰 建议仓位**: {ps.get('suggested_position', 'N/A')}")
                lines.append(f"- **建仓节奏**: {ps.get('entry_plan', 'N/A')}")
                lines.append(f"- **风控纪律**: {ps.get('risk_control', 'N/A')}")
            cl = battle.get("action_checklist") or []
            if cl:
                lines.append("\n**✅ 操作检查清单**:")
                for item in cl:
                    lines.append(f"- {item}")
            se = battle.get("strategy_execution") or r.get("strategy_execution")
            if isinstance(se, dict) and se:
                strat_title = r.get("strategy_display_name") or r.get("strategy_name") or "当前策略"
                lines.append(f"\n**📋 策略执行方案（{strat_title}）**:")
                if se.get("logic"):
                    lines.append(f"- **核心逻辑**: {se['logic']}")
                if se.get("scenario_strong"):
                    lines.append(f"- **强势/高开预案**: {se['scenario_strong']}")
                if se.get("scenario_trigger"):
                    lines.append(f"- **回踩/触发执行**: {se['scenario_trigger']}")
                if se.get("invalidation"):
                    lines.append(f"- **策略失效与止损**: {se['invalidation']}")

        # 7. History comparison
        hist = history_by_code.get(code) or []
        if hist:
            lines.extend([
                "\n### 📜 历史分析对比",
                "| 时间 | 评分 | 操作建议 | 趋势判断 |",
                "|------|------|----------|----------|",
            ])
            for h in hist:
                lines.append(
                    f"| {str(h.get('created_at', ''))[:16]} | {h.get('sentiment_score', 'N/A')} | {h.get('operation_advice', 'N/A')} | {h.get('trend_prediction', 'N/A')} |"
                )

        if r.get("data_sources"):
            lines.append(f"\n*📋 数据来源：{r['data_sources']}*")
        lines.append("\n---")

    lines.append(f"\n*生成时间：{report_ts} | 免责声明：本报告仅供学习研究参考，不构成投资建议。*")
    return "\n".join(lines)


# ============================================================
# Layer 2: AI Mobile Summary / Digest Renderer (WeCom & Mobile Friendly)
# Keeps full render_dashboard_markdown() 100% unchanged.
# ============================================================

def _extract_pm_sort_key(item: Any) -> Tuple[int, int, float, float]:
    """Rank Polymarket signals so high-risk (>=50%) and sharp movers (>=15pct) surface first."""
    text = (
        f"{item.get('odds', '')} {item.get('change', '')}"
        if isinstance(item, dict)
        else str(item)
    )
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    deltas = [abs(float(x)) for x in re.findall(r"[+-]?\s*(\d+(?:\.\d+)?)\s*pct", text, flags=re.I)]
    max_prob = max(pcts) if pcts else 0.0
    max_delta = max(deltas) if deltas else 0.0
    return (1 if max_delta >= 15.0 else 0, 1 if max_prob >= 50.0 else 0, max_delta, max_prob)


def _trim_text(text: Any, max_len: int = 110) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip("，。；、,.; ") + "…"


def _format_compact_history(current_score: Any, current_advice: str, hist_rows: List[Dict[str, Any]]) -> str:
    if not hist_rows:
        return ""
    prior_scores = []
    for h in reversed(hist_rows[:3]):
        sc = h.get("sentiment_score")
        if sc is not None:
            prior_scores.append(sc)
    if not prior_scores:
        return ""
    chain = [str(s) for s in prior_scores]
    delta_txt = ""
    try:
        cur_i = int(current_score)
        prev_i = int(prior_scores[-1])
        chain.append(str(cur_i))
        diff = cur_i - prev_i
        if diff > 0:
            delta_txt = f"较上次 +{diff}分"
        elif diff < 0:
            delta_txt = f"较上次 {diff}分"
        else:
            delta_txt = "较上次 持平"
    except Exception:
        if current_score is not None:
            chain.append(str(current_score))
    tail = f"（{current_advice}" + (f"，{delta_txt}" if delta_txt else "") + "）"
    return " → ".join(chain) + tail


def _distill_mobile_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    """Build mobile summary dict: prefer explicit AI-written `ai_mobile_summary`, else auto-distill Layer 1."""
    explicit = r.get("ai_mobile_summary")
    dash = r.get("dashboard") or {}
    core = dash.get("core_conclusion") or {}
    intel = dash.get("intelligence") or {}
    dp = dash.get("data_perspective") or {}
    battle = dash.get("battle_plan") or {}
    phase = dash.get("phase_decision") or {}

    if isinstance(explicit, dict) and explicit:
        out = dict(explicit)
    else:
        out = {}

    if not out.get("headline"):
        out["headline"] = core.get("one_sentence") or r.get("analysis_summary") or r.get("trend_prediction") or "暂无摘要"

    if not out.get("news_summary"):
        news_parts: List[str] = []
        if out.get("macro_headline"):
            news_parts.append(str(out["macro_headline"]).strip().rstrip("。"))
        if intel.get("latest_news"):
            news_parts.append(_trim_text(intel["latest_news"], 110).rstrip("。"))
        if intel.get("earnings_outlook") and len(news_parts) < 2:
            news_parts.append(_trim_text(intel["earnings_outlook"], 95).rstrip("。"))
        if news_parts:
            out["news_summary"] = "；".join(news_parts) + "。"

    if not out.get("positive_one_liner"):
        bulls = out.get("bull_points") or list(intel.get("positive_catalysts") or [])[:2]
        if bulls:
            out["positive_one_liner"] = _trim_text("；".join(str(x).strip().rstrip("。；") for x in bulls[:2]), 110)

    if not out.get("risk_one_liner"):
        bears = out.get("bear_points") or list(intel.get("risk_alerts") or [])[:2]
        if bears:
            out["risk_one_liner"] = _trim_text("；".join(str(x).strip().rstrip("。；") for x in bears[:2]), 110)

    if "polymarket_top" not in out:
        raw_pm = list(intel.get("polymarket_signals") or [])
        ranked_pm = sorted(raw_pm, key=_extract_pm_sort_key, reverse=True)[:3]
        pm_lines: List[str] = []
        for ps in ranked_pm:
            if isinstance(ps, dict):
                mkt = _trim_text(ps.get("market", ""), 42)
                odds = str(ps.get("odds", "")).strip()
                chg = f" ({ps['change']})" if ps.get("change") else ""
                pm_lines.append(f"{mkt}：**{odds}**{chg}")
            else:
                pm_lines.append(_trim_text(ps, 85))
        out["polymarket_top"] = pm_lines

    if "social_one_liner" not in out and intel.get("social_pulse"):
        out["social_one_liner"] = _trim_text(intel["social_pulse"], 95)

    if not out.get("snapshot_line"):
        pp = dp.get("price_position") or {}
        tr = dp.get("trend_status") or {}
        vol = dp.get("volume_analysis") or {}
        parts = []
        if pp.get("current_price"):
            parts.append(str(pp["current_price"]))
        if tr.get("ma_alignment"):
            ma_short = str(tr["ma_alignment"]).split()[0]
            parts.append(ma_short)
        if vol.get("volume_status"):
            vr = vol.get("volume_ratio")
            vr_short = str(vr).split()[0] if vr else ""
            parts.append(f"{vol['volume_status']}({vr_short})" if vr_short else str(vol["volume_status"]))
        if parts:
            out["snapshot_line"] = " · ".join(parts)

    if not out.get("price_levels"):
        pp = dp.get("price_position") or {}
        sp = battle.get("sniper_points") or {}
        levels: Dict[str, str] = {}
        if sp.get("ideal_buy"):
            levels["buy"] = _trim_text(sp["ideal_buy"], 80)
        if pp.get("support_level"):
            levels["support"] = _trim_text(pp["support_level"], 65)
        if pp.get("resistance_level"):
            levels["resistance"] = _trim_text(pp["resistance_level"], 65)
        if sp.get("stop_loss"):
            levels["stop_loss"] = _trim_text(sp["stop_loss"], 55)
        if sp.get("take_profit"):
            levels["take_profit"] = _trim_text(sp["take_profit"], 55)
        out["price_levels"] = levels

    if not out.get("price_bounds_lines"):
        pb_src = out.get("price_bounds") if isinstance(out.get("price_bounds"), dict) else (r.get("price_bounds") or dp.get("price_bounds"))
        if isinstance(pb_src, dict) and pb_src and pb_src.get("sufficient_data") is not False:
            pb_lines_out: List[str] = []
            pm_pct = pb_src.get("pm_primary_weight_pct") if pb_src.get("pm_primary_weight_pct") is not None else pb_src.get("pm_weight_pct")
            scope_zh = _pm_scope_badge_zh(pb_src)
            if not out.get("price_bounds_header"):
                out["price_bounds_header"] = (
                    f"PM权重 {pm_pct}% · {scope_zh}" if pm_pct is not None else scope_zh
                )
            for hk in ("1", "5", "20"):
                h = _extract_pb_horizon_entry(pb_src, hk)
                if not h:
                    continue
                fb = h.get("fused_bounds") or h
                l80, u80 = fb.get("lower_80"), fb.get("upper_80")
                l95, u95 = fb.get("lower_95"), fb.get("upper_95")
                if l80 is None or u80 is None:
                    continue
                ext = f" (极 {l95}–{u95})" if (l95 is not None and u95 is not None) else ""
                pb_lines_out.append(f"• {hk}日：**{l80}–{u80}**{ext}")
            if pb_lines_out:
                out["price_bounds_lines"] = pb_lines_out

    if not out.get("watch_conditions"):
        raw_wc = list(phase.get("watch_conditions") or [])[:2]
        if raw_wc:
            out["watch_conditions"] = [_trim_text(w, 95) for w in raw_wc if str(w).strip()]

    if not out.get("action_plan"):
        pos_adv = core.get("position_advice") or {}
        plan: Dict[str, str] = {}
        if pos_adv.get("no_position"):
            plan["no_position"] = _trim_text(pos_adv["no_position"], 85)
        if pos_adv.get("has_position"):
            plan["has_position"] = _trim_text(pos_adv["has_position"], 85)
        out["action_plan"] = plan

    if not out.get("next_trigger"):
        nxt = phase.get("next_check_time")
        ts = core.get("time_sensitivity")
        if nxt and ts and str(nxt) not in str(ts):
            out["next_trigger"] = _trim_text(f"{nxt} · {ts}", 75)
        elif nxt or ts:
            out["next_trigger"] = _trim_text(nxt or ts, 75)

    if not out.get("strategy_execution"):
        se_src = battle.get("strategy_execution") or r.get("strategy_execution")
        if isinstance(se_src, dict) and se_src:
            out["strategy_execution"] = dict(se_src)
        elif r.get("strategy_display_name") or r.get("strategy_name"):
            sp = battle.get("sniper_points") or {}
            ps = battle.get("position_strategy") or {}
            auto_se: Dict[str, str] = {}
            if ps.get("entry_plan"):
                auto_se["scenario_trigger"] = _trim_text(ps["entry_plan"], 90)
            elif sp.get("ideal_buy"):
                auto_se["scenario_trigger"] = _trim_text(f"满足理想买点 {sp['ideal_buy']} 时分批执行", 90)
            if sp.get("stop_loss"):
                auto_se["invalidation"] = _trim_text(f"跌破 {sp['stop_loss']} 策略失效止损", 85)
            if auto_se:
                out["strategy_execution"] = auto_se

    if not out.get("phase_tag"):
        aw = str(phase.get("action_window") or "").strip()
        if aw:
            out["phase_tag"] = aw.split("（")[0].split("(")[0].strip()

    return out


def render_mobile_summary_markdown(
    results: List[Dict[str, Any]],
    history_by_code: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> str:
    """
    Render Layer 2 AI-summarized mobile digest Markdown.
    Designed for phone & WeCom single-message delivery (<= 3900B, no wide tables, zero repetition),
    while preserving the visual identity and safety guardrails of the full Decision Dashboard.
    """
    history_by_code = history_by_code or {}
    report_date = datetime.now().strftime("%Y-%m-%d")
    report_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines: List[str] = [f"# 🎯 {report_date} 决策速览（AI 总结）"]

    if len(results) > 1:
        buy_cnt = sum(1 for r in results if r.get("decision_type") == "buy")
        hold_cnt = sum(1 for r in results if r.get("decision_type") == "hold")
        sell_cnt = sum(1 for r in results if r.get("decision_type") == "sell")
        lines.append(f"> 共 **{len(results)}** 只 | 🟢买:{buy_cnt} ⚠️观:{hold_cnt} 🔴卖:{sell_cnt}")
        for r in results:
            emoji = _signal_emoji(r.get("decision_type", "hold"), r.get("sentiment_score"))
            safe_badge = "🟢" if emoji == "🟢" else ("🔴" if emoji == "🔴" else "⚠️")
            lines.append(
                f"- {safe_badge} **{r.get('stock_name', '')}({r.get('code', '')})**：{r.get('operation_advice', '观望')} · **{r.get('sentiment_score', 'N/A')}分**"
            )

    for idx, r in enumerate(results):
        if idx > 0 or len(results) > 1:
            lines.append("\n---")

        code = r.get("code", "")
        name = r.get("stock_name", code)
        score = r.get("sentiment_score", "N/A")
        advice = str(r.get("operation_advice", "观望"))
        conf = str(r.get("confidence_level", "中"))
        emoji = _signal_emoji(r.get("decision_type", "hold"), score)
        # Use WeCom-safe Unicode 6.0 icons in mobile summary (avoid U+1F7E1 yellow circle / U+1F9ED compass tofu)
        safe_badge = "🟢" if emoji == "🟢" else ("🔴" if emoji == "🔴" else "⚠️")
        ms = _distill_mobile_summary(r)

        lines.append(f"\n## {safe_badge} {name} ({code})")
        phase_tag = ms.get("phase_tag")
        status_parts = [f"**{advice}**", f"评分 **{score}/100**", f"置信度 **{conf}**"]
        if phase_tag:
            status_parts.append(str(phase_tag))
        lines.append(" | ".join(status_parts))

        strat_label = r.get("strategy_display_name") or r.get("strategy_name")
        if strat_label:
            strat_fit = r.get("strategy_fit_score")
            strat_txt = f"{strat_label}" + (f" · 适配度 {strat_fit}/100" if strat_fit is not None else "")
            lines.append(f"📌 **策略**：{strat_txt}")

        lines.append(f"\n> **AI 结论**：{ms.get('headline', '')}")

        # Surface guardrail explicitly if score band and final action diverged or guardrail_note was provided
        band = decision_band_for_score(score)
        diverged = band is not None and r.get("action") in ("hold", "watch") and band.action in ("buy", "reduce", "sell")
        guardrail_note = ms.get("guardrail_note") or (
            _trim_text(r.get("guardrail_reason"), 95) if (diverged and r.get("guardrail_reason")) else ""
        )
        if guardrail_note:
            lines.append(f"> ⚠️ **护栏**：{guardrail_note}")

        # 1. 重要信息速览（一段话总结）+ 利好催化（一句话）+ 风险警报（一句话）
        news_summary = ms.get("news_summary")
        pos_one = ms.get("positive_one_liner")
        risk_one = ms.get("risk_one_liner")
        if news_summary or pos_one or risk_one:
            lines.append("\n**📰 重要信息速览**")
            if news_summary:
                lines.append(str(news_summary).strip())
            if pos_one:
                lines.append(f"- 🟢 **利好催化**：{pos_one}")
            if risk_one:
                lines.append(f"- 🔴 **风险警报**：{risk_one}")

        # 2. Polymarket 信号（保留最多 3 个）
        pm_top = ms.get("polymarket_top") or []
        if pm_top:
            lines.append("\n**📊 Polymarket 赔率信号**")
            for item in pm_top[:3]:
                lines.append(f"- {item}")

        social = ms.get("social_one_liner")
        if social:
            lines.append(f"\n💬 **社区情绪**：{social}")

        # 3. 数据透视（显式保留关键压力位与价格上下限预测）
        levels = ms.get("price_levels") or {}
        plan = ms.get("action_plan") or {}
        strat_exec = ms.get("strategy_execution") or {}
        snapshot = ms.get("snapshot_line")
        pb_lines = ms.get("price_bounds_lines") or []
        if snapshot or levels or pb_lines or (plan and not strat_exec):
            lines.append("\n**🎯 数据透视**")
            if snapshot:
                lines.append(f"- **行情**：{snapshot}")
            if levels.get("support"):
                lines.append(f"- **关键支撑位**：{levels['support']}")
            if levels.get("resistance"):
                lines.append(f"- **关键压力位**：{levels['resistance']}")
            if pb_lines:
                pb_hdr = ms.get("price_bounds_header") or "预测区间"
                lines.append(f"- **预测区间（{pb_hdr}）**：")
                for pbl in pb_lines[:3]:
                    lines.append(f"  {pbl}")
            if levels.get("buy") and not strat_exec:
                lines.append(f"- **理想买点**：{levels['buy']}")
            rc_parts = []
            if levels.get("stop_loss"):
                rc_parts.append(f"止损 **{levels['stop_loss']}**")
            if levels.get("take_profit"):
                rc_parts.append(f"止盈 **{levels['take_profit']}**")
            if rc_parts:
                lines.append(f"- **风控点位**：{' · '.join(rc_parts)}")
            if not strat_exec:
                if plan.get("no_position"):
                    lines.append(f"- **空仓**：{plan['no_position']}")
                if plan.get("has_position"):
                    lines.append(f"- **持仓**：{plan['has_position']}")

        # 4. 观察条件（保留）
        watch_conds = ms.get("watch_conditions") or []
        if watch_conds:
            lines.append("\n**🔍 观察条件**")
            for wc in watch_conds[:2]:
                lines.append(f"- {wc}")

        # 5. 策略执行方案
        if isinstance(strat_exec, dict) and strat_exec:
            exec_title = f"策略执行方案（{strat_label}）" if strat_label else "策略执行方案"
            lines.append(f"\n**📋 {exec_title}**")
            if strat_exec.get("logic"):
                lines.append(f"- **逻辑**：{strat_exec['logic']}")
            if strat_exec.get("scenario_strong"):
                lines.append(f"- **强势/高开**：{strat_exec['scenario_strong']}")
            if strat_exec.get("scenario_trigger"):
                lines.append(f"- **回踩/建仓**：{strat_exec['scenario_trigger']}")
            if strat_exec.get("invalidation"):
                lines.append(f"- **失效/止损**：{strat_exec['invalidation']}")

        footer_meta: List[str] = []
        if ms.get("next_trigger"):
            footer_meta.append(f"⏰ **下次检查**：{ms['next_trigger']}")
        hist_line = _format_compact_history(score, advice, history_by_code.get(code) or [])
        if hist_line:
            footer_meta.append(f"📜 **历史评分**：{hist_line}")
        if ms.get("degraded_warning"):
            footer_meta.append(f"⚠️ **数据提示**：{ms['degraded_warning']}")
        if footer_meta:
            lines.append("")
            lines.extend(footer_meta)

    lines.append(f"\n*生成时间：{report_ts} · 完整研报已归档 | 仅供参考，不构成投资建议*")
    return "\n".join(lines)
