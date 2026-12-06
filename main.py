#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Daily Stock Analysis CLI
Faithful implementation of ZhuLinsen/daily_stock_analysis core logic,
optimized for both direct conversational use inside Antigravity (zero API key required)
and standalone CLI execution.

Subcommands:
  context <codes...> [--strategy NAME] [--json]
      Fetch live/historical data + compute full Trend & 14-group Quant Factors + Phase Context.
  render <dashboard_json> [--save] [--out REPORT.md]
      Apply decision guardrails, optionally save to SQLite history, and render Decision Dashboard Markdown.
  market-review [--region cn|hk|us] [--json]
      Fetch major indices & sector leaders/laggards for 大盘复盘.
  strategies
      List all 20 built-in trading strategies.
  history <code> [--limit 10]
      Show historical analysis comparison stored in SQLite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data_fetcher import fetch_market_review_data, fetch_stock_bundle
from src.decision_engine import (
    apply_decision_guardrails,
    build_analysis_context,
    format_context_markdown,
    merge_context_into_result,
    render_dashboard_markdown,
    render_mobile_summary_markdown,
)
from src.intel_fetcher import fetch_macro_polymarket_signals
from src.market_context import normalize_stock_code
from src.notifier import save_wechat_webhook, send_wechat_markdown
from src.price_bounds import backtest_price_bounds
from src.quant_detail import quant_prompt, render_quant_markdown, validate_quant_payload
from src.storage import HistoryStore
from src.strategy_loader import load_all_strategies


def cmd_context(args: argparse.Namespace) -> int:
    codes = []
    for raw in args.codes:
        codes.extend([c.strip() for c in raw.split(",") if c.strip()])

    pm_keywords = [k.strip() for k in (args.pm_keywords or "").split(",") if k.strip()] or None
    social_sources = [s.strip().lower() for s in (args.social or "").split(",") if s.strip()] or None

    contexts = []
    for code in codes:
        ctx = build_analysis_context(
            code,
            strategy_name=args.strategy,
            days=args.days,
            bias_threshold=args.bias_threshold,
            include_polymarket=not args.no_polymarket,
            pm_keywords=pm_keywords,
            social_sources=social_sources,
            social_depth=args.social_depth,
        )
        contexts.append(ctx)

    if args.save_context:
        save_path = Path(args.save_context)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(contexts, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"Context saved to {save_path}", file=sys.stderr)

    if args.json:
        out_obj = contexts[0] if len(contexts) == 1 else contexts
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    else:
        for i, ctx in enumerate(contexts):
            if i > 0:
                print("\n" + "=" * 60 + "\n")
            print(format_context_markdown(ctx, compact=args.compact))
    return 0


def cmd_quant_prompt(_: argparse.Namespace) -> int:
    print(quant_prompt())
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    quant_template = getattr(args, "quant_template", False)
    context_path = getattr(args, "merge_context", None)
    try:
        data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        ctx_by_code = load_render_contexts(context_path)
        if quant_template:
            if not context_path or args.save:
                raise ValueError("--quant-template requires --merge-context and cannot be used with --save")
            reports = []
            if not items:
                raise ValueError("expected at least one stock")
            for index, item in enumerate(items, 1):
                code, commentary = validate_quant_payload(item, f"item {index}")
                context = find_render_context(ctx_by_code, code)
                if context is None or not context.get("code"):
                    raise ValueError(f"item {index}.code: no saved context for {code}")
                reports.append((context, commentary))
            return output_reports(args, render_quant_markdown(reports), render_quant_markdown(reports, compact=True))
        for index, item in enumerate(items, 1):
            validate_dashboard_shape(item, f"item {index}")
    except (OSError, ValueError) as exc:
        print(f"Render error: {exc}", file=sys.stderr)
        return 2

    store = HistoryStore()
    history_by_code = {}
    processed = []
    for item in items:
        phase_ctx = None
        matched_ctx = find_render_context(ctx_by_code, str(item.get("code") or ""))
        if matched_ctx is not None:
            item = merge_context_into_result(item, matched_ctx)
            phase_ctx = matched_ctx.get("market_phase_context")
        item, adjustments = apply_decision_guardrails(item, phase_context=phase_ctx)
        if adjustments:
            item.setdefault("_guardrail_adjustments", adjustments)
        code = str(item.get("code", ""))
        if code:
            history_by_code[code] = store.get_recent(code, limit=5)
            pb_track = store.get_price_bound_track_record(code)
            if pb_track.get("total_evaluated", 0) > 0:
                item.setdefault("price_bound_track_record", pb_track)
        if args.save and code:
            effective_strategy = (
                args.strategy
                if (args.strategy and args.strategy.strip().lower() not in ("auto", "default"))
                else (item.get("strategy_name") or args.strategy or "default")
            )
            store.save_result(item, strategy_name=str(effective_strategy))
            pb = item.get("price_bounds")
            if isinstance(pb, dict) and pb.get("sufficient_data") and pb.get("horizons"):
                store.save_price_bound_predictions(
                    code,
                    str(item.get("market") or pb.get("market") or ""),
                    pb,
                    regime=str(item.get("strategy_name") or ""),
                )
        processed.append(item)

    full_md = render_dashboard_markdown(processed, history_by_code=history_by_code)
    mobile_md = render_mobile_summary_markdown(processed, history_by_code=history_by_code)
    return output_reports(args, full_md, mobile_md)


def load_render_contexts(path):
    contexts = {}
    if path:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for context in raw if isinstance(raw, list) else [raw]:
            if not isinstance(context, dict):
                continue
            for code in (context.get("code"), context.get("raw_code")):
                if code:
                    key = str(code).strip()
                    contexts[key.upper()] = context
                    contexts[normalize_stock_code(key)[0].upper()] = context
    return contexts


def find_render_context(contexts, code):
    code = code.strip()
    if contexts and code:
        return contexts.get(code.upper()) or contexts.get(normalize_stock_code(code)[0].upper())
    return None


def validate_dashboard_shape(item, path):
    if not isinstance(item, dict):
        raise ValueError(f"{path}: expected an object")
    dashboard = item.get("dashboard", {})
    if not isinstance(dashboard, dict):
        raise ValueError(f"{path}.dashboard: expected an object")
    objects = (
        "core_conclusion", "intelligence", "data_perspective", "phase_decision",
        "battle_plan", "signal_attribution",
    )
    for key in objects:
        if key in dashboard and dashboard[key] is None:
            dashboard[key] = {}
        if key in dashboard and not isinstance(dashboard[key], dict):
            raise ValueError(f"{path}.dashboard.{key}: expected an object")
    for section, keys in (
        ("data_perspective", ("price_position", "trend_status", "volume_analysis", "valuation", "chip_structure")),
        ("battle_plan", ("sniper_points", "position_strategy")),
        ("core_conclusion", ("position_advice",)),
    ):
        for key in keys:
            fields = dashboard.get(section, {})
            if key in fields and fields[key] is None:
                fields[key] = {}
            if key in fields and not isinstance(fields[key], dict):
                raise ValueError(f"{path}.dashboard.{section}.{key}: expected an object")


def output_reports(args, full_md, mobile_md):
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(mobile_md if args.mode == "mobile" else full_md, encoding="utf-8")
        print(f"Report saved to {args.out}")

    if args.mobile_out:
        Path(args.mobile_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.mobile_out).write_text(mobile_md, encoding="utf-8")
        print(f"Mobile summary saved to {args.mobile_out}")

    if args.out or args.mobile_out:
        if getattr(args, "print_mobile", False):
            print()
            print(mobile_md)
    else:
        if args.mode == "mobile":
            print(mobile_md)
        elif args.mode == "both":
            print(mobile_md)
            print("\n" + "=" * 60 + "\n")
            print(full_md)
        elif getattr(args, "print_mobile", False):
            print(mobile_md)
        else:
            print(full_md)
    return 0


def cmd_market_review(args: argparse.Namespace) -> int:
    data = fetch_market_review_data(region=args.region)
    if not args.no_polymarket:
        pm_macro = fetch_macro_polymarket_signals(region=args.region)
        data["polymarket_macro"] = pm_macro
        if pm_macro.get("markets"):
            data.setdefault("sources", []).append("Polymarket(宏观)")

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    print(f"# 🎯 {data['date']} 大盘复盘原始数据 ({data['region'].upper()})")
    print(f"数据源: {', '.join(data.get('sources') or ['无'])}\n")
    print("## 📊 主要指数")
    print("| 指数 | 代码 | 点位 | 涨跌 | 涨跌幅 |")
    print("|------|------|------|------|--------|")
    for idx in data.get("indices") or []:
        pct = idx.get("change_pct")
        pct_str = f"{pct:+.2f}%" if pct is not None else "N/A"
        chg = idx.get("change")
        chg_str = f"{chg:+.2f}" if chg is not None else "N/A"
        print(f"| {idx['name']} | {idx['code']} | {idx.get('current', 'N/A')} | {chg_str} | {pct_str} |")

    sectors = data.get("sectors") or {}
    if sectors.get("top") or sectors.get("bottom"):
        print("\n## 🔥 行业板块表现")
        top_s = "、".join(f"{s['name']}({s['change_pct']:+.2f}%)" for s in sectors.get("top", []))
        bot_s = "、".join(f"{s['name']}({s['change_pct']:+.2f}%)" for s in sectors.get("bottom", []))
        print(f"- **领涨**: {top_s or 'N/A'}")
        print(f"- **领跌**: {bot_s or 'N/A'}")

    pm_markets = (data.get("polymarket_macro") or {}).get("markets") or []
    if pm_markets:
        print("\n## 📊 宏观预测市场风向标（Polymarket）")
        print("| 维度 | 预测事件 | 核心概率（%） | 截止日 |")
        print("|------|---------|-------------|--------|")
        for m in pm_markets:
            outs = m.get("outcomes") or []
            odds_str = " / ".join(f"{o['label']}: **{o['prob_pct']:.1f}%**" for o in outs[:2])
            print(f"| {m.get('macro_tag') or '宏观'} | [{m['title']}]({m['url']}) | {odds_str} | {m.get('close_date', 'N/A')} |")
    return 0


def cmd_strategies(_: argparse.Namespace) -> int:
    specs = load_all_strategies()
    print(f"共加载 {len(specs)} 个内置交易策略：\n")
    print("| 策略ID | 名称 | 分类 | 适用状态 | 简介 |")
    print("|--------|------|------|----------|------|")
    for s in specs.values():
        regimes = ",".join(s.market_regimes) if s.market_regimes else "all"
        print(f"| `{s.name}` | {s.display_name} | {s.category} | {regimes} | {s.description} |")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    codes = []
    for raw in args.codes:
        codes.extend([c.strip() for c in raw.split(",") if c.strip()])

    pm_keywords = [k.strip() for k in (args.pm_keywords or "").split(",") if k.strip()] or None
    social_sources = [s.strip().lower() for s in (args.social or "").split(",") if s.strip()] or None

    results = []
    for i, code in enumerate(codes):
        ctx = build_analysis_context(
            code,
            strategy_name="auto",
            days=args.days,
            bias_threshold=args.bias_threshold,
            include_polymarket=not args.no_polymarket,
            pm_keywords=pm_keywords,
            social_sources=social_sources,
            social_depth=args.social_depth,
        )
        routing_dict = ctx.get("strategy_routing") or {}
        if args.json:
            results.append({
                "code": ctx["code"],
                "stock_name": ctx["stock_name"],
                "market": ctx["market"],
                "selected_strategy": ctx.get("strategy"),
                "strategy_routing": routing_dict,
            })
        else:
            if i > 0:
                print("\n" + "=" * 60 + "\n")
            # Re-format nicely from routing_dict
            lines = [
                f"# 🧭 {ctx['stock_name']} ({ctx['code']}) 最优交易策略自动匹配结果",
                f"- **识别市场状态**: `{routing_dict.get('detected_regime')}`（{routing_dict.get('detected_regime_zh')}）",
                f"- **匹配结论**: {routing_dict.get('summary')}",
                "",
                f"## 🏆 策略适配度排名（Top {min(args.top, len(routing_dict.get('top_candidates') or []))}）",
                "| 排名 | 策略ID | 策略名称 | 分类 | 适配度 | 置信度 | 核心匹配依据 |",
                "|------|--------|----------|------|--------|--------|--------------|",
            ]
            primary_name = (routing_dict.get("primary") or {}).get("name")
            for idx, c in enumerate((routing_dict.get("top_candidates") or [])[: args.top], start=1):
                badge = "⭐ " if c.get("name") == primary_name else ""
                r_txt = "；".join((c.get("reasons") or [])[:2]) or "常规适配"
                lines.append(
                    f"| {idx} | `{c['name']}` | {badge}{c['display_name']} | {c.get('category_zh', c.get('category', ''))} | **{c['fit_score']}** | {c.get('confidence', '中')} | {r_txt} |"
                )
            sec = routing_dict.get("secondary")
            if sec:
                lines.append(
                    f"\n- **🔗 推荐辅助交叉验证策略**: `{sec['name']}`（{sec['display_name']}，分类：{sec.get('category_zh', sec.get('category', ''))}，适配度 {sec['fit_score']}/100）"
                )
            print("\n".join(lines))

    if args.json:
        out_obj = results[0] if len(results) == 1 else results
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    code, _ = normalize_stock_code(args.code)
    store = HistoryStore()
    rows = store.get_recent(code, limit=args.limit)
    pm_rows = store.get_recent_polymarket(code, limit=args.limit)
    pb_rows = store.get_price_bound_history(code, limit=args.limit)
    pb_track = store.get_price_bound_track_record(code)
    if not rows and not pm_rows and not pb_rows:
        print(f"暂无 {code} 的历史分析记录。")
        return 0
    if rows:
        print(f"## 📜 {code} 历史分析记录（近 {len(rows)} 条）\n")
        print("| 时间 | 评分 | 操作建议 | 趋势判断 | 策略 |")
        print("|------|------|----------|----------|------|")
        for r in rows:
            print(
                f"| {str(r['created_at'])[:16]} | {r['sentiment_score']} | {r['operation_advice']} | {r['trend_prediction']} | {r['strategy_name']} |"
            )
    if pm_rows:
        print(f"\n## 📊 {code} 历史 Polymarket 赔率快照（近 {len(pm_rows)} 条）\n")
        print("| 采集时间 | 事件 | 领先选项 | 概率(%) | 1周变动 | 类型 |")
        print("|---------|------|---------|--------|--------|------|")
        for p in pm_rows:
            w = f"{p['delta_1w_pts']:+.1f}pct" if p.get("delta_1w_pts") is not None else "N/A"
            print(
                f"| {str(p['captured_at'])[:16]} | {p['event_title']} | {p['top_outcome']} | {p['prob_pct']}% | {w} | {p['scope']} |"
            )
    if pb_rows:
        print(f"\n## 📐 {code} 历史价格上下限预测（双轨对照，近 {len(pb_rows)} 条）\n")
        if pb_track.get("total_evaluated", 0) > 0:
            print(
                f"- **已到期统计 ({pb_track['total_evaluated']} 笔)**: "
                f"纯量化 80%命中率 **{pb_track['quant_hit_80_pct']:.1f}%** (平均Winkler={pb_track.get('quant_avg_winkler', 'N/A')}) | "
                f"PM融合 80%命中率 **{pb_track['fused_hit_80_pct']:.1f}%** (平均Winkler={pb_track.get('fused_avg_winkler', 'N/A')}) | "
                f"平均PM权重 **{pb_track.get('avg_pm_weight_pct', 0.0):.1f}%**\n"
            )
        print("| 预测日 | 周期 | 基准价 | 纯量化 80%区间 | PM融合 80%区间 | PM权重 | 口径 | 实际高低 | 核验(量化/融合) |")
        print("|--------|------|--------|----------------|----------------|--------|------|----------|-----------------|")
        for pb in pb_rows:
            pm_pct = f"{float(pb['pm_weight'] or 0.0) * 100.0:.1f}%"
            q_rng = f"{pb['quant_lower_80']}–{pb['quant_upper_80']}"
            f_rng = f"{pb['fused_lower_80']}–{pb['fused_upper_80']}"
            if pb.get("evaluated_at"):
                act_rng = f"{pb['actual_low']}–{pb['actual_high']}"
                hit_str = f"{'✅' if pb.get('quant_hit_80') else '❌'}/{'✅' if pb.get('fused_hit_80') else '❌'}"
            else:
                act_rng = "待到期"
                hit_str = "待核验"
            print(
                f"| {pb['pred_date']} | {pb['horizon_days']}日 | {pb['current_price']} | {q_rng} | {f_rng} | {pm_pct} | {pb.get('pm_scope', '')} | {act_rng} | {hit_str} |"
            )
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    codes: list[str] = []
    for raw in args.codes:
        codes.extend([c.strip() for c in raw.split(",") if c.strip()])
    horizons = tuple(int(x.strip()) for x in str(args.horizons).split(",") if x.strip().isdigit()) or (1, 5, 20)

    out_list = []
    for i, raw_code in enumerate(codes):
        bundle = fetch_stock_bundle(raw_code, days=args.days)
        bt = backtest_price_bounds(
            bundle["df"],
            bundle["code"],
            market=bundle["market"],
            stock_name=bundle["stock_name"],
            horizons=horizons,
        )
        bt["stock_name"] = bundle["stock_name"]
        out_list.append(bt)

        if not args.json:
            if i > 0:
                print("\n" + "=" * 60 + "\n")
            print(f"# 📊 {bundle['stock_name']} ({bundle['code']}) RACPE 价格上下限 Walk-Forward 回测")
            if not bt.get("sufficient_data"):
                print(f"- {bt.get('reason', '数据不足')}")
                continue
            print(f"- **回测样本**: {bt['bars']} 根日线 | 市场: `{bt['market']}`\n")
            print("| 周期 | 评估窗口数 | RACPE 80%命中 | RACPE 95%命中 | RACPE 80%均宽 | RACPE Winkler | BOLL命中 / Winkler | 2xATR命中 / Winkler |")
            print("|------|-----------|---------------|---------------|---------------|---------------|--------------------|---------------------|")
            for h_int in horizons:
                h_res = (bt.get("horizons") or {}).get(str(h_int))
                if not h_res:
                    continue
                rc = h_res["racpe"]
                bl = h_res["boll_baseline"]
                at = h_res["atr_2x_baseline"]
                print(
                    f"| **{h_int}日** | {h_res['n_eval']} | **{rc['coverage_80_pct']:.1f}%** | **{rc['coverage_95_pct']:.1f}%** | "
                    f"{rc['avg_width_80_pct']:.2f}% | **{rc['winkler_80']:.2f}** | "
                    f"{bl['coverage_pct']:.1f}% / {bl['winkler_80']:.2f} | "
                    f"{at['coverage_pct']:.1f}% / {at['winkler_80']:.2f} |"
                )

    if args.json:
        print(json.dumps(out_list[0] if len(out_list) == 1 else out_list, ensure_ascii=False, indent=2))
    return 0


def cmd_notify(args: argparse.Namespace) -> int:
    if args.save_webhook and args.webhook:
        save_wechat_webhook(args.webhook)
    content = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    res = send_wechat_markdown(content, webhook_url=args.webhook, msg_type=args.msg_type)
    print(f"企业微信推送成功，共发送 {res['chunks_sent']} 段消息。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily Stock Analysis CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ctx = sub.add_parser("context", help="Fetch data & compute full technical/quant analysis context")
    p_ctx.add_argument("codes", nargs="+", help="Stock codes (e.g. 600519 hk00700 AAPL 2330.TW)")
    p_ctx.add_argument(
        "--strategy",
        "-s",
        default="auto",
        help="Strategy selection: 'auto' (default, auto-match optimal from 20 strategies), 'none' (disable), or strategy name/Chinese alias",
    )
    p_ctx.add_argument("--days", type=int, default=300, help="K-line history length (default: 300)")
    p_ctx.add_argument("--bias-threshold", type=float, default=5.0, help="MA5 bias threshold %% (default: 5.0)")
    p_ctx.add_argument("--no-polymarket", action="store_true", help="Disable default Polymarket odds lookup")
    p_ctx.add_argument("--pm-keywords", default=None, help="Extra comma-separated Polymarket keywords (e.g. 'Jensen Huang,Vera Rubin')")
    p_ctx.add_argument("--social", default=None, help="On-demand social sources via last30days (e.g. 'reddit,tiktok')")
    p_ctx.add_argument("--social-depth", default="default", choices=["quick", "default"], help="Social fetch depth when --social is set (default: default)")
    p_ctx.add_argument("--json", action="store_true", help="Output structured JSON")
    p_ctx.add_argument("--compact", action="store_true", help="Output compact context Markdown (keeps all numbers/tables/alerts, strips PM URLs & condenses strategy instructions)")
    p_ctx.add_argument("--save-context", default=None, help="Save full structured contexts list as UTF-8 JSON to path (auto-creates parent dirs)")
    p_ctx.set_defaults(func=cmd_context)

    p_prompt = sub.add_parser("quant-prompt", help="Print the AI prompt for the fixed quantitative report")
    p_prompt.set_defaults(func=cmd_quant_prompt)

    p_ren = sub.add_parser("render", help="Validate guardrails & render Decision Dashboard Markdown")
    p_ren.add_argument("json_file", help="Path to Decision Dashboard JSON")
    p_ren.add_argument("--save", action="store_true", help="Persist result to SQLite history")
    p_ren.add_argument("--strategy", default=None, help="Strategy tag when saving to history (auto-reads strategy_name from JSON if omitted)")
    p_ren.add_argument("--out", "-o", default=None, help="Output Markdown path (full report by default, or mobile if --mode mobile)")
    p_ren.add_argument("--mobile-out", "-m", default=None, help="Optional output path for Layer-2 AI mobile summary Markdown (e.g. reports/NVDA_YYYY-MM-DD_mobile.md)")
    p_ren.add_argument("--mode", default="full", choices=["full", "mobile", "both"], help="Render mode: 'full' (default archive style), 'mobile' (AI mobile summary), or 'both'")
    p_ren.add_argument("--merge-context", default=None, help="Path to saved context JSON (from 'context --save-context') to non-destructively merge into results")
    p_ren.add_argument("--quant-template", action="store_true", help="Use the fixed quantitative report and its qualitative-only AI contract")
    p_ren.add_argument("--print-mobile", action="store_true", help="Also print Layer-2 mobile summary to stdout when saving with --out / --mobile-out")
    p_ren.set_defaults(func=cmd_render)

    p_mkt = sub.add_parser("market-review", help="Fetch market indices & sectors for 大盘复盘")
    p_mkt.add_argument("--region", default="cn", choices=["cn", "hk", "us"], help="Market region")
    p_mkt.add_argument("--no-polymarket", action="store_true", help="Skip macro Polymarket odds")
    p_mkt.add_argument("--json", action="store_true", help="Output structured JSON")
    p_mkt.set_defaults(func=cmd_market_review)

    p_str = sub.add_parser("strategies", help="List all 20 built-in trading strategies")
    p_str.set_defaults(func=cmd_strategies)

    p_mat = sub.add_parser("match", help="Auto-match optimal trading strategy rankings for given stock code(s)")
    p_mat.add_argument("codes", nargs="+", help="Stock codes (e.g. 600519 hk00700 NVDA)")
    p_mat.add_argument("--top", type=int, default=5, help="Show top N candidate strategies (default: 5)")
    p_mat.add_argument("--days", type=int, default=300, help="K-line history length (default: 300)")
    p_mat.add_argument("--bias-threshold", type=float, default=5.0, help="MA5 bias threshold %% (default: 5.0)")
    p_mat.add_argument("--no-polymarket", action="store_true", help="Disable default Polymarket odds lookup")
    p_mat.add_argument("--pm-keywords", default=None, help="Extra comma-separated Polymarket keywords")
    p_mat.add_argument("--social", default=None, help="On-demand social sources via last30days")
    p_mat.add_argument("--social-depth", default="default", choices=["quick", "default"])
    p_mat.add_argument("--json", action="store_true", help="Output structured JSON")
    p_mat.set_defaults(func=cmd_match)

    p_his = sub.add_parser("history", help="Query historical analysis & dual-track price bound records")
    p_his.add_argument("code", help="Stock code")
    p_his.add_argument("--limit", type=int, default=10)
    p_his.set_defaults(func=cmd_history)

    p_bt = sub.add_parser("backtest", help="Walk-forward backtest RACPE price bounds vs BOLL and 2xATR baselines")
    p_bt.add_argument("codes", nargs="+", help="Stock codes (e.g. MU 300308 NVDA)")
    p_bt.add_argument("--days", type=int, default=400, help="K-line history length for backtest (default: 400)")
    p_bt.add_argument("--horizons", default="1,5,20", help="Comma-separated horizons in trading days (default: 1,5,20)")
    p_bt.add_argument("--json", action="store_true", help="Output structured JSON")
    p_bt.set_defaults(func=cmd_backtest)

    p_not = sub.add_parser("notify", help="Push a Markdown/text report to WeCom webhook")
    p_not.add_argument("--file", "-f", default=None, help="Markdown report file path (or read stdin)")
    p_not.add_argument("--webhook", "-w", default=None, help="WeCom webhook URL (or use WECHAT_WEBHOOK_URL in .env)")
    p_not.add_argument("--save-webhook", action="store_true", help="Save webhook URL to local .env")
    p_not.add_argument("--msg-type", default="markdown", choices=["markdown", "text"])
    p_not.set_defaults(func=cmd_notify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
