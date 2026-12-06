# -*- coding: utf-8 -*-
"""
Multi-market context detection, symbol normalization, and market phase calculation.
Mirrors ZhuLinsen/daily_stock_analysis/src/market_context.py & trading_calendar.py.
"""

from __future__ import annotations

import re
from datetime import datetime, time as dtime
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo


SUFFIX_MARKET_MAP: Dict[str, str] = {
    ".SS": "cn",
    ".SH": "cn",
    ".SZ": "cn",
    ".BJ": "cn",
    ".HK": "hk",
    ".T": "jp",
    ".KS": "kr",
    ".KQ": "kr",
    ".TW": "tw",
    ".TWO": "tw",
    ".AX": "au",
}

MARKET_TIMEZONES: Dict[str, str] = {
    "cn": "Asia/Shanghai",
    "hk": "Asia/Hong_Kong",
    "us": "America/New_York",
    "jp": "Asia/Tokyo",
    "kr": "Asia/Seoul",
    "tw": "Asia/Taipei",
    "au": "Australia/Sydney",
}

MARKET_DEFAULT_CURRENCY: Dict[str, str] = {
    "cn": "CNY",
    "hk": "HKD",
    "us": "USD",
    "jp": "JPY",
    "kr": "KRW",
    "tw": "TWD",
    "au": "AUD",
}

MARKET_ROLES: Dict[str, str] = {
    "cn": "A 股",
    "hk": "港股",
    "us": "美股",
    "jp": "日股",
    "kr": "韩股",
    "tw": "台股",
    "au": "澳大利亚 ASX 证券",
}

MARKET_GUIDELINES: Dict[str, str] = {
    "cn": (
        "- 本次分析对象为 **A 股**（中国沪深北交易所上市股票/ETF）。\n"
        "- 请关注 A 股特有的涨跌停机制（±10%/±20%/±30%）、T+1 交易制度及相关政策因素。"
    ),
    "hk": (
        "- 本次分析对象为 **港股**（香港交易所上市股票）。\n"
        "- 港股无涨跌停限制，支持 T+0 交易，需关注港币汇率、南向资金流及联交所特有规则。"
    ),
    "us": (
        "- 本次分析对象为 **美股**（美国交易所上市股票/ETF）。\n"
        "- 美股无涨跌停限制（但有熔断机制），支持 T+0 交易和盘前盘后交易，需关注美元汇率、美联储政策及 SEC 监管动态。"
    ),
    "jp": (
        "- 本次分析对象为 **日股**（日本交易所上市股票，`.T` 后缀）。\n"
        "- 请按日本市场语境分析，关注日元汇率、日本央行政策、公司治理与行业周期；不要套用 A 股专属概念。"
    ),
    "kr": (
        "- 本次分析对象为 **韩股**（KOSPI/KOSDAQ 上市股票，`.KS` / `.KQ` 后缀）。\n"
        "- 请按韩国市场语境分析，关注韩元汇率、韩国央行政策与产业周期；不要套用 A 股专属概念。"
    ),
    "tw": (
        "- 本次分析对象为 **台股**（TWSE `.TW` 或 TPEx `.TWO`）。\n"
        "- 请按台湾市场语境分析，关注新台币汇率、三大法人（外资/投信/自营商）动向及 ±10% 涨跌停制度；不要套用 A 股专属概念。"
    ),
    "au": (
        "- 本次分析对象为 **澳大利亚 ASX 上市证券**（`.AX` 后缀）。\n"
        "- 报价按澳元（AUD）解释，注意区分财报币种与报价币种；不要套用美股或 A 股规则。"
    ),
}

# Common A-share / HK / US static stock name fallback map
STATIC_STOCK_NAME_MAP: Dict[str, str] = {
    "600519": "贵州茅台",
    "000858": "五粮液",
    "300750": "宁德时代",
    "002594": "比亚迪",
    "601318": "中国平安",
    "600036": "招商银行",
    "000001": "平安银行",
    "601138": "工业富联",
    "688981": "中芯国际",
    "000333": "美的集团",
    "600900": "长江电力",
    "601899": "紫金矿业",
    "002475": "立讯精密",
    "300308": "中际旭创",
    "300502": "新易盛",
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
    "159915": "创业板ETF",
    "588000": "科创50ETF",
    "HK00700": "腾讯控股",
    "HK09988": "阿里巴巴-W",
    "HK03690": "美团-W",
    "HK01810": "小米集团-W",
    "HK09618": "京东集团-SW",
    "HK09999": "网易-S",
    "HK00981": "中芯国际",
    "HK01211": "比亚迪股份",
    "HK00883": "中国海洋石油",
    "AAPL": "Apple Inc.",
    "NVDA": "NVIDIA Corp.",
    "MSFT": "Microsoft Corp.",
    "GOOGL": "Alphabet Inc.",
    "GOOG": "Alphabet Inc.",
    "AMZN": "Amazon.com Inc.",
    "META": "Meta Platforms Inc.",
    "TSLA": "Tesla Inc.",
    "TSM": "TSMC ADR",
    "AMD": "AMD Inc.",
    "AVGO": "Broadcom Inc.",
    "BABA": "Alibaba Group ADR",
    "PDD": "PDD Holdings",
    "SPY": "SPDR S&P 500 ETF",
    "QQQ": "Invesco QQQ Trust",
    "2330.TW": "台积电",
    "7203.T": "丰田汽车",
    "005930.KS": "三星电子",
}


def detect_market(stock_code: Optional[str]) -> str:
    """Detect market code: cn / hk / us / jp / kr / tw / au."""
    if not stock_code:
        return "cn"
    code = stock_code.strip().upper()
    for suffix, market in SUFFIX_MARKET_MAP.items():
        if code.endswith(suffix):
            return market
    if code.startswith(("SH", "SZ", "BJ")) and code[2:].isdigit() and len(code[2:]) == 6:
        return "cn"
    if code.startswith("HK") and code[2:].isdigit():
        return "hk"
    if code.isdigit() and len(code) == 5:
        return "hk"
    if re.match(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$", code):
        return "us"
    if code.isdigit() and len(code) == 6:
        return "cn"
    return "cn"


def normalize_stock_code(raw_code: str) -> Tuple[str, str]:
    """
    Normalize stock code into canonical form and return (canonical_code, market).

    Examples:
        '600519' / 'sh600519' / '600519.SH' -> ('600519', 'cn')
        '00700' / 'hk00700' / '0700.HK' -> ('HK00700', 'hk')
        'aapl' -> ('AAPL', 'us')
        '2330.tw' -> ('2330.TW', 'tw')
    """
    code = raw_code.strip().upper()
    market = detect_market(code)

    if market == "cn":
        # Strip SH/SZ/BJ prefix or .SH/.SS/.SZ/.BJ suffix
        m = re.match(r"^(?:SH|SZ|BJ)?(\d{6})(?:\.(?:SH|SS|SZ|BJ))?$", code)
        if m:
            return m.group(1), "cn"
        return code, "cn"

    if market == "hk":
        digits = re.sub(r"\D", "", code)
        if digits:
            return f"HK{digits.zfill(5)}", "hk"
        return code, "hk"

    return code, market


def to_tencent_symbol(canonical_code: str, market: str) -> Optional[str]:
    """Convert canonical code to Tencent quote/kline symbol (e.g. sh600519, sz000858, bj920001, hk00700)."""
    if market == "cn":
        if not (canonical_code.isdigit() and len(canonical_code) == 6):
            return None
        if canonical_code.startswith(("6", "5", "9")):
            # 6xxxxx stocks, 5xxxxx SH ETFs, 900xxx B-shares; note 920xxx is BSE
            if canonical_code.startswith("92"):
                return f"bj{canonical_code}"
            return f"sh{canonical_code}"
        if canonical_code.startswith(("4", "8")):
            return f"bj{canonical_code}"
        return f"sz{canonical_code}"
    if market == "hk":
        digits = re.sub(r"\D", "", canonical_code).zfill(5)
        return f"hk{digits}"
    if market == "us":
        return f"us{canonical_code}"
    return None


def to_yfinance_symbol(canonical_code: str, market: str) -> str:
    """Convert canonical code to Yahoo Finance ticker symbol."""
    if market == "cn":
        if canonical_code.startswith(("6", "5")):
            return f"{canonical_code}.SS"
        if canonical_code.startswith(("4", "8", "92")):
            return f"{canonical_code}.BJ"
        return f"{canonical_code}.SZ"
    if market == "hk":
        digits = re.sub(r"\D", "", canonical_code).lstrip("0") or "0"
        return f"{digits.zfill(4)}.HK"
    if market == "us":
        return canonical_code.replace(".", "-")
    return canonical_code


def is_cn_etf(canonical_code: str) -> bool:
    """Return True if a 6-digit CN code is an ETF/LOF."""
    return canonical_code.isdigit() and len(canonical_code) == 6 and canonical_code.startswith(("51", "52", "56", "58", "15", "16"))


def get_daily_price_limit_pct(canonical_code: str, market: str, stock_name: str = "") -> Optional[float]:
    """Return daily price limit ratio (e.g. 0.10 for +/-10%) or None if unlimited."""
    mkt = (market or "").lower().strip()
    code = (canonical_code or "").upper().strip()
    name_upper = (stock_name or "").upper()

    if mkt == "cn":
        if "ST" in name_upper:
            return 0.05
        if code.startswith(("30", "688", "689")):
            return 0.20
        if code.startswith(("4", "8", "92")):
            return 0.30
        if is_cn_etf(code):
            if code.startswith(("588", "589", "159915", "159949", "159601")):
                return 0.20
            return 0.10
        return 0.10
    if mkt == "tw":
        return 0.10
    if mkt == "kr":
        return 0.30
    if mkt in ("hk", "us", "jp", "au"):
        return None
    return None


def get_market_role(stock_code: str) -> str:
    return MARKET_ROLES.get(detect_market(stock_code), "A 股")


def get_market_guidelines(stock_code: str) -> str:
    return MARKET_GUIDELINES.get(detect_market(stock_code), MARKET_GUIDELINES["cn"])


def get_market_phase_context(market: str, latest_bar_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Compute market-local trading phase context for phase-aware decision guardrails.
    Phases: premarket / intraday / lunch_break / closing_auction / postmarket / non_trading.
    """
    tz_name = MARKET_TIMEZONES.get(market, "Asia/Shanghai")
    now = datetime.now(ZoneInfo(tz_name))
    weekday = now.weekday()  # 0=Mon .. 6=Sun
    t = now.time()
    session_date = now.strftime("%Y-%m-%d")

    is_weekday = weekday < 5
    phase = "non_trading"
    is_open = False
    is_partial_bar = False
    action_window = "非交易日观察"
    next_check = "下一交易日开盘前"
    warnings = []

    if not is_weekday:
        phase = "non_trading"
        action_window = "非交易日观察"
        next_check = "下一交易日开盘前"
        warnings.append("当前为周末休市时段，行情为上一完整交易日收盘数据，不支持即时盘中买卖动作。")
    else:
        if market == "cn":
            if t < dtime(9, 30):
                phase, action_window, next_check = "premarket", "盘前计划", "09:30 开盘集合竞价后"
            elif dtime(9, 30) <= t < dtime(11, 30):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "11:30 午盘休市确认"
            elif dtime(11, 30) <= t < dtime(13, 0):
                phase, is_partial_bar = "lunch_break", True
                action_window, next_check = "午间确认", "13:00 午后开盘"
            elif dtime(13, 0) <= t < dtime(14, 45):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "14:45 尾盘风控窗口"
            elif dtime(14, 45) <= t < dtime(15, 0):
                phase, is_open, is_partial_bar = "closing_auction", True, True
                action_window, next_check = "收盘前风控", "15:00 收盘确认"
            else:
                phase, action_window, next_check = "postmarket", "盘后复盘", "下一交易日 09:25 集合竞价"
        elif market == "hk":
            if t < dtime(9, 30):
                phase, action_window, next_check = "premarket", "盘前计划", "09:30 开盘后"
            elif dtime(9, 30) <= t < dtime(12, 0):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "12:00 午间休市"
            elif dtime(12, 0) <= t < dtime(13, 0):
                phase, is_partial_bar = "lunch_break", True
                action_window, next_check = "午间确认", "13:00 午后开盘"
            elif dtime(13, 0) <= t < dtime(15, 45):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "15:45 尾盘风控"
            elif dtime(15, 45) <= t < dtime(16, 10):
                phase, is_open, is_partial_bar = "closing_auction", True, True
                action_window, next_check = "收盘前风控", "16:10 收盘确认"
            else:
                phase, action_window, next_check = "postmarket", "盘后复盘", "下一交易日 09:30 开盘"
        elif market == "us":
            if t < dtime(9, 30):
                phase, action_window, next_check = "premarket", "盘前计划", "美东 09:30 常规开盘"
            elif dtime(9, 30) <= t < dtime(15, 45):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "美东 15:45 尾盘确认"
            elif dtime(15, 45) <= t < dtime(16, 0):
                phase, is_open, is_partial_bar = "closing_auction", True, True
                action_window, next_check = "收盘前风控", "美东 16:00 收盘"
            else:
                phase, action_window, next_check = "postmarket", "盘后复盘", "下一交易日美东 09:30 开盘"
        else:
            # JP / KR / TW / AU approximate regular hours 09:00-15:00 local
            if t < dtime(9, 0):
                phase, action_window, next_check = "premarket", "盘前计划", "当地时间 09:00 开盘"
            elif dtime(9, 0) <= t < dtime(15, 0):
                phase, is_open, is_partial_bar = "intraday", True, True
                action_window, next_check = "盘中跟踪", "当地时间收盘前"
            else:
                phase, action_window, next_check = "postmarket", "盘后复盘", "下一交易日开盘"

    if phase == "premarket":
        warnings.append("当前处于盘前阶段，日线数据为上一交易日收盘值，切勿伪造今日盘中走势。")
    elif is_partial_bar:
        warnings.append("当前处于交易时段内，最新日线可能为未收盘的盘中数据，须注意尾盘变化。")

    return {
        "phase": phase,
        "market": market,
        "timezone": tz_name,
        "market_local_time": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "session_date": session_date,
        "effective_daily_bar_date": latest_bar_date or session_date,
        "is_trading_day": is_weekday,
        "is_market_open_now": is_open,
        "is_partial_bar": is_partial_bar,
        "suggested_action_window": action_window,
        "suggested_next_check": next_check,
        "warnings": warnings,
    }
