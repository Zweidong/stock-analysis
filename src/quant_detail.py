"""Fixed quantitative sections shared by the local webpage and the AI report."""

from dataclasses import dataclass
import json
import math
import re

from src.market_context import MARKET_DEFAULT_CURRENCY


MISSING = "暂无可用数据"
HORIZONS = (1, 5, 20)


@dataclass(frozen=True)
class Section:
    key: str
    title: str
    guidance: str


SECTIONS = (
    Section("technical", "技术面与关键价位", "结合趋势和关键位解释当前结构"),
    Section("factors", "量能与因子", "解释量价与因子是否互相印证"),
    Section("strategy_risk", "策略匹配与风险", "说明匹配依据、风险或观察条件"),
    Section("provenance", "数据来源与时间", "说明日期、报价时效或数据质量对结论的限制"),
)

QUALITY_LABELS = {
    "daily_bars_insufficient": "可用日线不足，趋势与策略指标暂缺",
    "realtime_quote_fallback": "实时行情不可用",
}


def record(value):
    return value if isinstance(value, dict) else {}


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if isinstance(value, int) or math.isfinite(value) else None


def positive_price(value):
    value = number(value)
    return value if value is not None and value > 0 else None


def usable_daily(context):
    return (
        positive_price(record(context.get("latest_bar")).get("close")) is not None
        and "daily_bars_insufficient" not in (context.get("data_quality_issues") or [])
    )


def forecast_ranges(context):
    bounds = record(context.get("price_bounds"))
    horizons = record(bounds.get("horizons")) if bounds.get("sufficient_data") is True else {}
    result = {days: {} for days in HORIZONS}
    for days in HORIZONS:
        entry = record(horizons.get(str(days), horizons.get(days)))
        for confidence in (80, 95):
            lower = positive_price(entry.get(f"lower_{confidence}"))
            upper = positive_price(entry.get(f"upper_{confidence}"))
            if lower is not None and upper is not None and lower <= upper:
                result[days][confidence] = (lower, upper)
    return result


def display(value, suffix=""):
    if not isinstance(value, list):
        value = [value]
    parts = []
    for item in value:
        if number(item) is not None:
            parts.append(f"{item:,}" + suffix)
        elif isinstance(item, str) and item.strip():
            parts.append(item.strip())
    return "、".join(parts) or None


def build_quant_detail(context, commentary=None):
    """Project the native context into ordered sections, retaining zero and marking gaps."""
    bar = record(context.get("latest_bar"))
    quote = record(context.get("realtime"))
    close = positive_price(bar.get("close"))
    currency = quote.get("currency") or MARKET_DEFAULT_CURRENCY.get(context.get("market"))
    phase = record(context.get("market_phase_context"))
    bounds = record(context.get("price_bounds"))
    daily = usable_daily(context)
    trend = record(context.get("trend_analysis")) if daily else {}
    factors = record(trend.get("quant_factors"))
    if factors.get("sufficient_data") is not True:
        factors = {}
    strategy = record(context.get("strategy")) if daily else {}
    ranges = forecast_ranges(context)
    raw_quality = context.get("data_quality_issues")
    quality = [QUALITY_LABELS.get(code, code) for code in (raw_quality or [])]
    if not daily and QUALITY_LABELS["daily_bars_insufficient"] not in quality:
        quality.append(QUALITY_LABELS["daily_bars_insufficient"])

    rows = {
        "technical": [
            ("最新日线收盘", display(close), display(currency) if close is not None else None),
            ("趋势 / 均线排列", display(trend.get("trend_status")), display(trend.get("ma_alignment"))),
            ("技术趋势评分", display(trend.get("signal_score"), " / 100"), display(trend.get("buy_signal"))),
            ("MA5 / MA10 / MA20 / MA60", " / ".join(
                display(positive_price(trend.get(key))) or "—" for key in ("ma5", "ma10", "ma20", "ma60")
            ) if trend else None, None),
            ("MA5 乖离率", display(trend.get("bias_ma5"), "%"), None),
            ("支撑位", display([p for p in trend.get("support_levels") or [] if positive_price(p)]), None),
            ("压力位", display([p for p in trend.get("resistance_levels") or [] if positive_price(p)]), None),
        ],
        "factors": [
            ("5 日量比", display(trend.get("volume_ratio_5d"), " 倍"), display(trend.get("volume_status"))),
            ("较上日量比", display(context.get("volume_change_ratio"), " 倍"), None),
            ("量能变化", display(trend.get("volume_trend")), None),
            ("MACD", display(trend.get("macd_status")), display(trend.get("macd_signal"))),
            ("RSI 12", display(trend.get("rsi_12")), display(trend.get("rsi_signal"))),
            ("因子综合评分", display(factors.get("quant_composite_score")), None),
            ("触发的因子信号", display(factors.get("factor_signals")), None),
        ],
        "strategy_risk": [
            ("匹配策略", display(strategy.get("display_name") or strategy.get("name")),
             "回退策略" if strategy.get("fallback_used") else display(strategy.get("detected_regime_zh"))),
            ("策略适配度", display(strategy.get("fit_score"), " / 100"), display(strategy.get("confidence"))),
            ("匹配依据", display(strategy.get("matched_reasons")), None),
            ("技术风险", display(trend.get("risk_factors")), None),
            ("行情异动", display(context.get("anomaly_flags")), None),
            ("区间计算提示", display(bounds.get("warnings") or bounds.get("reason")), None),
        ],
        "provenance": [
            ("行情源", display(context.get("sources")), None),
            ("报价来源", display(quote.get("source")) if positive_price(quote.get("price")) else None,
             "行情源未提供报价时间" if positive_price(quote.get("price")) else None),
            ("最新日线日期", display(bar.get("date")), None),
            ("分析日期", display(context.get("analysis_date")), None),
            ("市场阶段", display(phase.get("phase")), display(phase.get("market_local_time"))),
            ("数据质量", display(quality) or ("未记录降级项" if raw_quality == [] else None), None),
        ],
    }
    for days in HORIZONS:
        for confidence in (80, 95):
            pair = ranges[days].get(confidence)
            value = " – ".join(f"{price:,.4f}".rstrip("0").rstrip(".") for price in pair) if pair else None
            rows["technical"].append((f"{days} 日 · {confidence}% 区间", value, None))

    commentary = commentary or {}
    return [
        {
            "key": section.key,
            "title": section.title,
            "rows": [
                {"label": label, "value": value, "note": note}
                for label, value, note in rows[section.key]
            ],
            "commentary": commentary.get(section.key),
        }
        for section in SECTIONS
    ]


def quant_prompt():
    fields = json.dumps({"code": "<context.code>", "quant_commentary": {s.key: None for s in SECTIONS}},
                        ensure_ascii=False, indent=2)
    guidance = "\n".join(f"- {s.key}（{s.title}）：{s.guidance}。" for s in SECTIONS)
    return (
        "阅读随附的 context JSON，仅输出以下结构的 JSON。多标的返回对象数组。\n"
        f"```json\n{fields}\n```\n"
        "code 必须来自对应 context。解读为简短纯文本，每段最多 180 字。证据不足时填 null 或省略该键。\n"
        "行情、技术指标、支撑压力位、预测区间和数据时间由程序从 context 展示。"
        "用定性描述引用 context 中已有信息，禁止复制或编造数字、补写未来价格、推断缺失行情或时点。\n"
        f"{guidance}"
    )


def validate_quant_payload(item, path):
    """Accept only the fields emitted by quant_prompt, with actionable error paths."""
    if not isinstance(item, dict):
        raise ValueError(f"{path}: expected an object")
    unknown = item.keys() - {"code", "quant_commentary"}
    if unknown:
        raise ValueError(f"{path}: unexpected field(s): {', '.join(sorted(unknown))}")
    code = item.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"{path}.code: expected a stock code")
    commentary = item.get("quant_commentary", {})
    if not isinstance(commentary, dict):
        raise ValueError(f"{path}.quant_commentary: expected an object")
    unknown = commentary.keys() - {s.key for s in SECTIONS}
    if unknown:
        raise ValueError(f"{path}.quant_commentary: unknown section(s): {', '.join(sorted(unknown))}")
    for key, value in commentary.items():
        if value is None:
            continue
        if (not isinstance(value, str) or len(value) > 180
                or any(char in value for char in "\r\n") or re.search(r"\d", value)):
            raise ValueError(f"{path}.quant_commentary.{key}: expected single-line qualitative text or null (up to 180 characters, omit digits)")
    return code.strip(), {key: (value or "").strip() for key, value in commentary.items()}


def _markdown_text(text):
    return re.sub(r"([\\`*_{}\[\]<>#|~])", r"\\\1", " ".join(text.splitlines()))


def render_quant_markdown(reports, *, compact=False):
    lines = ["# 量化分析详情"]
    for context, commentary in reports:
        code = str(context["code"])
        name = str(context.get("stock_name") or code)
        lines.extend(("", f"## {_markdown_text(name)} ({_markdown_text(code)})"))
        for section in build_quant_detail(context, commentary):
            lines.extend(("", f"### {section['title']}", ""))
            for row in section["rows"]:
                if compact and row["value"] is None and row["note"] is None:
                    continue
                detail = _markdown_text(row["value"] or MISSING)
                if row["note"]:
                    detail += " · " + _markdown_text(row["note"])
                lines.append(f"- **{row['label']}** — {detail}")
            if compact and not any(row["value"] or row["note"] for row in section["rows"]):
                lines.append(f"- {MISSING}")
            lines.append(f"- **AI 解读** — {_markdown_text(section['commentary'] or '暂无解读')}")
    return "\n".join(lines)
