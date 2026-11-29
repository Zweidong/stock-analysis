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

from src.data_fetcher import fetch_market_review_data
from src.decision_engine import (
    apply_decision_guardrails,
    build_analysis_context,
    format_context_markdown,
    render_dashboard_markdown,
)
from src.intel_fetcher import fetch_macro_polymarket_signals
from src.market_context import normalize_stock_code
from src.notifier import save_wechat_webhook, send_wechat_markdown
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

    if args.json:
        out_obj = contexts[0] if len(contexts) == 1 else contexts
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    else:
        for i, ctx in enumerate(contexts):
            if i > 0:
                print("\n" + "=" * 60 + "\n")
            print(format_context_markdown(ctx))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    raw_text = Path(args.json_file).read_text(encoding="utf-8")
    data = json.loads(raw_text)
    items = data if isinstance(data, list) else [data]

    store = HistoryStore()
    history_by_code = {}
    processed = []
    for item in items:
        item, adjustments = apply_decision_guardrails(item)
        if adjustments:
            item.setdefault("_guardrail_adjustments", adjustments)
        code = str(item.get("code", ""))
        if code:
            history_by_code[code] = store.get_recent(code, limit=5)
        if args.save and code:
            store.save_result(item, strategy_name=args.strategy or "default")
        processed.append(item)

    md = render_dashboard_markdown(processed, history_by_code=history_by_code)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Report saved to {args.out}")
    else:
        print(md)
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
    print("| 策略ID | 名称 | 分类 | 简介 |")
    print("|--------|------|------|------|")
    for s in specs.values():
        print(f"| `{s.name}` | {s.display_name} | {s.category} | {s.description} |")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    code, _ = normalize_stock_code(args.code)
    store = HistoryStore()
    rows = store.get_recent(code, limit=args.limit)
    pm_rows = store.get_recent_polymarket(code, limit=args.limit)
    if not rows and not pm_rows:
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
    p_ctx.add_argument("--strategy", "-s", default=None, help="Optional strategy name or Chinese alias")
    p_ctx.add_argument("--days", type=int, default=120, help="K-line history length (default: 120)")
    p_ctx.add_argument("--bias-threshold", type=float, default=5.0, help="MA5 bias threshold %% (default: 5.0)")
    p_ctx.add_argument("--no-polymarket", action="store_true", help="Disable default Polymarket odds lookup")
    p_ctx.add_argument("--pm-keywords", default=None, help="Extra comma-separated Polymarket keywords (e.g. 'Jensen Huang,Vera Rubin')")
    p_ctx.add_argument("--social", default=None, help="On-demand social sources via last30days (e.g. 'reddit,tiktok')")
    p_ctx.add_argument("--social-depth", default="default", choices=["quick", "default"], help="Social fetch depth when --social is set (default: default)")
    p_ctx.add_argument("--json", action="store_true", help="Output structured JSON")
    p_ctx.set_defaults(func=cmd_context)

    p_ren = sub.add_parser("render", help="Validate guardrails & render Decision Dashboard Markdown")
    p_ren.add_argument("json_file", help="Path to Decision Dashboard JSON")
    p_ren.add_argument("--save", action="store_true", help="Persist result to SQLite history")
    p_ren.add_argument("--strategy", default="default", help="Strategy tag when saving to history")
    p_ren.add_argument("--out", "-o", default=None, help="Output Markdown path")
    p_ren.set_defaults(func=cmd_render)

    p_mkt = sub.add_parser("market-review", help="Fetch market indices & sectors for 大盘复盘")
    p_mkt.add_argument("--region", default="cn", choices=["cn", "hk", "us"], help="Market region")
    p_mkt.add_argument("--no-polymarket", action="store_true", help="Skip macro Polymarket odds")
    p_mkt.add_argument("--json", action="store_true", help="Output structured JSON")
    p_mkt.set_defaults(func=cmd_market_review)

    p_str = sub.add_parser("strategies", help="List all 20 built-in trading strategies")
    p_str.set_defaults(func=cmd_strategies)

    p_his = sub.add_parser("history", help="Query historical analysis records")
    p_his.add_argument("code", help="Stock code")
    p_his.add_argument("--limit", type=int, default=10)
    p_his.set_defaults(func=cmd_history)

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
