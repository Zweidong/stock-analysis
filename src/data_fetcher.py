# -*- coding: utf-8 -*-
"""
Multi-source resilient market data fetcher with automatic fallback chain.
Mirrors ZhuLinsen/daily_stock_analysis/data_provider architecture:
- A-shares: Tencent direct -> AkShare -> Baostock -> YFinance
- HK: Tencent direct -> YFinance -> AkShare
- US / JP / KR / TW / AU: YFinance (+ fundamentals & dividends)
- Enrichments: Realtime quote (PE/PB/turnover/volume ratio/MV), A-share Chip Distribution & Main Capital Flow
- Market Review: Major indices (CN / US / HK) + A-share market breadth & sector rankings
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.market_context import (
    MARKET_DEFAULT_CURRENCY,
    STATIC_STOCK_NAME_MAP,
    is_cn_etf,
    normalize_stock_code,
    to_tencent_symbol,
    to_yfinance_symbol,
)

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "").replace("%", "").strip())
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _normalize_kline_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize OHLCV DataFrame columns: date, open, high, low, close, volume, amount, pct_chg."""
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = 0.0
    work = work.dropna(subset=["close"])
    work = work[work["close"] > 0].drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    if "pct_chg" not in work.columns or work["pct_chg"].isna().all():
        work["pct_chg"] = work["close"].pct_change().fillna(0.0) * 100.0
    else:
        work["pct_chg"] = pd.to_numeric(work["pct_chg"], errors="coerce").fillna(
            work["close"].pct_change().fillna(0.0) * 100.0
        )
    return work[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]


# ============================================================
# 1. Tencent Direct Fetcher (A-share / HK fast & free)
# ============================================================

def fetch_kline_tencent(canonical_code: str, market: str, days: int = 300) -> Tuple[pd.DataFrame, str]:
    symbol = to_tencent_symbol(canonical_code, market)
    if not symbol or market not in ("cn", "hk"):
        return pd.DataFrame(), ""
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=int(days * 1.8))
    param = f"{symbol},day,{start_dt.strftime('%Y-%m-%d')},{end_dt.strftime('%Y-%m-%d')},{days},qfq"
    resp = requests.get(
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        params={"param": param},
        headers=HTTP_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    node = (payload.get("data") or {}).get(symbol) or {}
    raw_rows = node.get("qfqday") or node.get("day") or []
    if not raw_rows:
        return pd.DataFrame(), ""

    records = []
    for row in raw_rows:
        if len(row) < 6:
            continue
        records.append({
            "date": row[0],
            "open": _safe_float(row[1]),
            "close": _safe_float(row[2]),
            "high": _safe_float(row[3]),
            "low": _safe_float(row[4]),
            "volume": _safe_float(row[5]) or 0.0,
            "amount": 0.0,
        })
    df = _normalize_kline_df(pd.DataFrame(records))
    # Tencent A-share volume is in hands (100 shares); keep consistent & estimate amount if 0
    if not df.empty and (df["amount"] == 0).all():
        mult = 100.0 if market == "cn" else 1.0
        df["amount"] = df["volume"] * mult * df["close"]
    return df, "Tencent(qfq)"


def fetch_realtime_tencent(canonical_code: str, market: str) -> Dict[str, Any]:
    symbol = to_tencent_symbol(canonical_code, market)
    if not symbol or market not in ("cn", "hk"):
        return {}
    resp = requests.get(
        f"https://qt.gtimg.cn/q={symbol}",
        headers={**HTTP_HEADERS, "Referer": "https://finance.qq.com"},
        timeout=8,
    )
    resp.raise_for_status()
    resp.encoding = "gbk"
    text = resp.text.strip()
    start, end = text.find('"'), text.rfind('"')
    if start < 0 or end <= start:
        return {}
    parts = text[start + 1 : end].split("~")
    if len(parts) < 40:
        return {}

    name = parts[1].strip() if len(parts) > 1 else ""
    price = _safe_float(parts[3])
    prev_close = _safe_float(parts[4])
    open_p = _safe_float(parts[5])
    pct_chg = _safe_float(parts[32])
    high_p = _safe_float(parts[33])
    low_p = _safe_float(parts[34])
    turnover_rate = _safe_float(parts[38]) if len(parts) > 38 else None
    pe_ratio = _safe_float(parts[39]) if len(parts) > 39 else None
    circ_mv = _safe_float(parts[44]) if len(parts) > 44 else None  # 亿元 for CN
    total_mv = _safe_float(parts[45]) if len(parts) > 45 else None  # 亿元 for CN
    pb_ratio = _safe_float(parts[46]) if len(parts) > 46 else None
    volume_ratio = _safe_float(parts[49]) if len(parts) > 49 else None

    result: Dict[str, Any] = {
        "source": "TencentQuote",
        "name": name,
        "price": price,
        "prev_close": prev_close,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "pct_chg": pct_chg,
        "currency": MARKET_DEFAULT_CURRENCY.get(market, "CNY"),
        "quote_type": "ETF" if (market == "cn" and is_cn_etf(canonical_code)) else "EQUITY",
    }
    if market == "cn":
        if turnover_rate is not None:
            result["turnover_rate"] = turnover_rate
        if pe_ratio is not None:
            result["pe_ratio"] = pe_ratio
        if pb_ratio is not None:
            result["pb_ratio"] = pb_ratio
        if volume_ratio is not None:
            result["volume_ratio"] = volume_ratio
        if circ_mv is not None:
            result["circ_mv"] = circ_mv * 1e8
        if total_mv is not None:
            result["total_mv"] = total_mv * 1e8
    return result


# ============================================================
# 2. YFinance Fetcher (US / HK / JP / KR / TW / AU & CN fallback)
# ============================================================

def fetch_kline_yfinance(canonical_code: str, market: str, days: int = 300) -> Tuple[pd.DataFrame, str]:
    import yfinance as yf

    yf_sym = to_yfinance_symbol(canonical_code, market)
    period = "1y" if days <= 200 else "2y"
    ticker = yf.Ticker(yf_sym)
    hist = ticker.history(period=period, auto_adjust=True)
    if hist is None or hist.empty:
        return pd.DataFrame(), ""
    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    df = pd.DataFrame({
        "date": hist[date_col],
        "open": hist["Open"],
        "high": hist["High"],
        "low": hist["Low"],
        "close": hist["Close"],
        "volume": hist["Volume"],
        "amount": hist["Close"] * hist["Volume"],
    })
    df = _normalize_kline_df(df).tail(days).reset_index(drop=True)
    return df, f"YFinance({yf_sym})"


def fetch_yfinance_details(canonical_code: str, market: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch realtime metadata + valuation + financials + dividends from Yahoo Finance."""
    import yfinance as yf

    yf_sym = to_yfinance_symbol(canonical_code, market)
    ticker = yf.Ticker(yf_sym)
    info: Dict[str, Any] = {}
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    if not info:
        return {}, {}

    price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"))
    prev_close = _safe_float(info.get("previousClose") or info.get("regularMarketPreviousClose"))
    pct_chg = None
    if price and prev_close and prev_close > 0:
        pct_chg = round((price - prev_close) / prev_close * 100.0, 2)

    avg_vol = _safe_float(info.get("averageVolume10days") or info.get("averageVolume"))
    curr_vol = _safe_float(info.get("volume") or info.get("regularMarketVolume"))
    vol_ratio = round(curr_vol / avg_vol, 2) if (curr_vol and avg_vol and avg_vol > 0) else None
    float_shares = _safe_float(info.get("floatShares") or info.get("sharesOutstanding"))
    turnover_rate = round(curr_vol / float_shares * 100.0, 2) if (curr_vol and float_shares and float_shares > 0) else None

    realtime = {
        "source": f"YFinance({yf_sym})",
        "name": info.get("shortName") or info.get("longName") or "",
        "price": price,
        "prev_close": prev_close,
        "pct_chg": pct_chg,
        "volume_ratio": vol_ratio,
        "turnover_rate": turnover_rate,
        "pe_ratio": _safe_float(info.get("trailingPE") or info.get("forwardPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "pb_ratio": _safe_float(info.get("priceToBook")),
        "total_mv": _safe_float(info.get("marketCap")),
        "currency": info.get("currency") or MARKET_DEFAULT_CURRENCY.get(market, "USD"),
        "quote_type": info.get("quoteType") or "EQUITY",
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "fifty_two_week_high": _safe_float(info.get("fiftyTwoWeekHigh")),
        "fifty_two_week_low": _safe_float(info.get("fiftyTwoWeekLow")),
    }

    div_rate = _safe_float(info.get("dividendRate") or info.get("trailingAnnualDividendRate"))
    div_yield = _safe_float(info.get("dividendYield") or info.get("trailingAnnualDividendYield"))
    if div_yield is not None and div_yield < 1.0:
        # yfinance sometimes returns 0.005 or 0.52; handle both carefully
        pass
    roe = _safe_float(info.get("returnOnEquity"))
    if roe is not None:
        roe = round(roe * 100.0, 2)

    fundamentals = {
        "financial_report": {
            "currency": info.get("financialCurrency") or realtime["currency"],
            "revenue": _safe_float(info.get("totalRevenue")),
            "revenue_growth_pct": round(_safe_float(info.get("revenueGrowth")) * 100.0, 2)
            if _safe_float(info.get("revenueGrowth")) is not None
            else None,
            "net_profit_parent": _safe_float(info.get("netIncomeToCommon")),
            "earnings_growth_pct": round(_safe_float(info.get("earningsGrowth")) * 100.0, 2)
            if _safe_float(info.get("earningsGrowth")) is not None
            else None,
            "operating_cash_flow": _safe_float(info.get("operatingCashflow")),
            "gross_margin_pct": round(_safe_float(info.get("grossMargins")) * 100.0, 2)
            if _safe_float(info.get("grossMargins")) is not None
            else None,
            "roe_pct": roe,
            "debt_to_equity": _safe_float(info.get("debtToEquity")),
            "analyst_target_mean": _safe_float(info.get("targetMeanPrice")),
            "analyst_target_high": _safe_float(info.get("targetHighPrice")),
            "analyst_target_low": _safe_float(info.get("targetLowPrice")),
            "recommendation_key": info.get("recommendationKey"),
        },
        "dividend": {
            "currency": realtime["currency"],
            "ttm_cash_dividend_per_share": div_rate,
            "ttm_dividend_yield_pct": round((div_rate / price) * 100.0, 2) if (div_rate and price and price > 0) else div_yield,
        },
    }
    return realtime, fundamentals


# ============================================================
# 3. AkShare / Baostock Fetchers (A-share fallback + Chip/Flow)
# ============================================================

def fetch_kline_akshare(canonical_code: str, market: str, days: int = 300) -> Tuple[pd.DataFrame, str]:
    import akshare as ak

    if market != "cn":
        return pd.DataFrame(), ""
    end_str = datetime.now().strftime("%Y%m%d")
    start_str = (datetime.now() - timedelta(days=int(days * 1.8))).strftime("%Y%m%d")
    if is_cn_etf(canonical_code):
        raw = ak.fund_etf_hist_em(symbol=canonical_code, period="daily", start_date=start_str, end_date=end_str, adjust="qfq")
    else:
        raw = ak.stock_zh_a_hist(symbol=canonical_code, period="daily", start_date=start_str, end_date=end_str, adjust="qfq")
    if raw is None or raw.empty:
        return pd.DataFrame(), ""
    col_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "pct_chg",
    }
    df = raw.rename(columns=col_map)
    return _normalize_kline_df(df).tail(days).reset_index(drop=True), "AkShare(Eastmoney)"


def fetch_kline_baostock(canonical_code: str, market: str, days: int = 300) -> Tuple[pd.DataFrame, str]:
    if market != "cn" or is_cn_etf(canonical_code):
        return pd.DataFrame(), ""
    import baostock as bs

    prefix = "sh" if canonical_code.startswith(("6", "9")) else "sz"
    bs_code = f"{prefix}.{canonical_code}"
    end_str = datetime.now().strftime("%Y-%m-%d")
    start_str = (datetime.now() - timedelta(days=int(days * 1.8))).strftime("%Y-%m-%d")

    lg = bs.login()
    if lg.error_code != "0":
        return pd.DataFrame(), ""
    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,amount,pctChg",
            start_date=start_str,
            end_date=end_str,
            frequency="d",
            adjustflag="2",  # qfq
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(), ""
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"])
        return _normalize_kline_df(df).tail(days).reset_index(drop=True), "Baostock(qfq)"
    finally:
        bs.logout()


def fetch_cn_chip_distribution(canonical_code: str) -> Optional[Dict[str, Any]]:
    """Fetch A-share chip distribution via AkShare Eastmoney CYQ."""
    if is_cn_etf(canonical_code):
        return None
    try:
        import akshare as ak

        df = ak.stock_cyq_em(symbol=canonical_code, adjust="qfq")
        if df is None or df.empty:
            return None
        latest = df.iloc[-1]
        profit_ratio = _safe_float(latest.get("获利比例"))
        avg_cost = _safe_float(latest.get("平均成本"))
        conc_90 = _safe_float(latest.get("90集中度"))
        conc_70 = _safe_float(latest.get("70集中度"))
        if profit_ratio is None or avg_cost is None:
            return None
        # Normalize to 0-1 ratio if given as percentage > 1
        if profit_ratio > 1.0:
            profit_ratio = profit_ratio / 100.0
        if conc_90 is not None and conc_90 > 1.0:
            conc_90 = conc_90 / 100.0
        if conc_70 is not None and conc_70 > 1.0:
            conc_70 = conc_70 / 100.0

        health = "健康"
        if profit_ratio >= 0.85:
            health = "警惕（获利盘过高，谨防获利回吐）"
        elif conc_90 is not None and conc_90 >= 0.25:
            health = "一般（筹码较分散）"
        elif conc_90 is not None and conc_90 < 0.15 and 0.4 <= profit_ratio <= 0.8:
            health = "健康（筹码高度集中）"

        return {
            "date": str(latest.get("日期", "")),
            "profit_ratio": round(profit_ratio, 4),
            "avg_cost": round(avg_cost, 2),
            "concentration_90": round(conc_90, 4) if conc_90 is not None else None,
            "concentration_70": round(conc_70, 4) if conc_70 is not None else None,
            "chip_status": health,
            "source": "AkShare(CYQ)",
        }
    except Exception as exc:
        logger.debug("CYQ chip fetch unavailable for %s: %s", canonical_code, exc)
        return None


def fetch_cn_capital_flow(canonical_code: str) -> Optional[Dict[str, Any]]:
    """Fetch A-share main capital flow via AkShare."""
    if is_cn_etf(canonical_code):
        return None
    try:
        import akshare as ak

        mkt = "sh" if canonical_code.startswith("6") else ("bj" if canonical_code.startswith(("4", "8", "92")) else "sz")
        df = ak.stock_individual_fund_flow(stock=canonical_code, market=mkt)
        if df is None or df.empty:
            return None
        tail = df.tail(10)
        latest = tail.iloc[-1]
        col = "主力净流入-净额"
        if col not in tail.columns:
            return None
        vals = pd.to_numeric(tail[col], errors="coerce").dropna()
        if vals.empty:
            return None
        return {
            "date": str(latest.get("日期", "")),
            "main_net_inflow": float(vals.iloc[-1]),
            "inflow_5d": float(vals.tail(5).sum()),
            "inflow_10d": float(vals.tail(10).sum()),
            "source": "AkShare(FundFlow)",
        }
    except Exception as exc:
        logger.debug("Capital flow fetch unavailable for %s: %s", canonical_code, exc)
        return None


# ============================================================
# 4. Unified Multi-Source Stock Data Bundle
# ============================================================

def fetch_stock_bundle(raw_code: str, days: int = 300) -> Dict[str, Any]:
    """
    Fetch complete OHLCV history, realtime quote, fundamentals, chip, and capital flow
    using multi-source automatic fallback.
    """
    canonical_code, market = normalize_stock_code(raw_code)
    sources_used: List[str] = []
    errors: List[str] = []

    # 1. Fetch Daily K-line with fallback chain
    df = pd.DataFrame()
    kline_source = ""
    if market == "cn":
        chain = [
            ("Tencent", fetch_kline_tencent),
            ("AkShare", fetch_kline_akshare),
            ("Baostock", fetch_kline_baostock),
            ("YFinance", fetch_kline_yfinance),
        ]
    elif market == "hk":
        chain = [
            ("Tencent", fetch_kline_tencent),
            ("YFinance", fetch_kline_yfinance),
        ]
    else:
        chain = [
            ("YFinance", fetch_kline_yfinance),
        ]

    for label, fn in chain:
        try:
            cand, src = fn(canonical_code, market, days=days)
            if cand is not None and len(cand) >= 5:
                df = cand
                kline_source = src or label
                sources_used.append(f"K线:{kline_source}")
                break
        except Exception as exc:
            errors.append(f"{label} K线失败: {exc}")

    # 2. Fetch Realtime Quote & Fundamentals
    realtime: Dict[str, Any] = {}
    fundamentals: Dict[str, Any] = {}

    if market in ("cn", "hk"):
        try:
            rt = fetch_realtime_tencent(canonical_code, market)
            if rt:
                realtime.update(rt)
                sources_used.append("行情:TencentQuote")
        except Exception as exc:
            errors.append(f"TencentQuote失败: {exc}")

    if market in ("us", "hk", "jp", "kr", "tw", "au") or not realtime:
        try:
            yf_rt, yf_fund = fetch_yfinance_details(canonical_code, market)
            if yf_rt:
                for k, v in yf_rt.items():
                    if v is not None and (k not in realtime or realtime[k] in (None, "")):
                        realtime[k] = v
                sources_used.append(f"估值/基本面:{yf_rt.get('source', 'YFinance')}")
            if yf_fund:
                fundamentals = yf_fund
        except Exception as exc:
            errors.append(f"YFinance详情失败: {exc}")

    # Fill 60d change from K-line if available
    if not df.empty and len(df) >= 60:
        c_now = float(df["close"].iloc[-1])
        c_60 = float(df["close"].iloc[-60])
        if c_60 > 0:
            realtime["change_60d"] = round((c_now / c_60 - 1.0) * 100.0, 2)

    # 3. Optional A-share enrichments (best-effort, non-blocking)
    chip_data = None
    capital_flow = None
    if market == "cn":
        chip_data = fetch_cn_chip_distribution(canonical_code)
        if chip_data:
            sources_used.append("筹码:AkShare(CYQ)")
        capital_flow = fetch_cn_capital_flow(canonical_code)
        if capital_flow:
            sources_used.append("资金流:AkShare")

    # Resolve stock name
    stock_name = (
        realtime.get("name")
        or STATIC_STOCK_NAME_MAP.get(canonical_code)
        or f"股票{canonical_code}"
    )

    return {
        "raw_code": raw_code,
        "code": canonical_code,
        "market": market,
        "stock_name": stock_name,
        "df": df,
        "realtime": realtime,
        "fundamentals": fundamentals,
        "chip": chip_data,
        "capital_flow": capital_flow,
        "sources": sources_used,
        "errors": errors,
    }


# ============================================================
# 5. Market Review Data Fetcher (大盘复盘)
# ============================================================

MARKET_INDICES_CONFIG = {
    "cn": [
        ("sh000001", "上证指数", "000001.SS"),
        ("sz399001", "深证成指", "399001.SZ"),
        ("sz399006", "创业板指", "399006.SZ"),
        ("sh000688", "科创50", "000688.SS"),
        ("sh000300", "沪深300", "000300.SS"),
    ],
    "hk": [
        ("hkHSI", "恒生指数", "^HSI"),
        ("hkHSCEI", "恒生国企", "^HSCE"),
        ("hkHSTECH", "恒生科技", "HSTECH.HK"),
    ],
    "us": [
        ("SPX", "标普500", "^GSPC"),
        ("NDX", "纳斯达克100", "^NDX"),
        ("DJI", "道琼斯", "^DJI"),
        ("VIX", "恐慌指数 VIX", "^VIX"),
    ],
}


def fetch_market_benchmark_snapshot(market: str) -> List[Dict[str, Any]]:
    """Lightweight benchmark index snapshot (2-3 key indices) for single-stock context (<0.5s)."""
    region = market.lower()
    if region not in ("cn", "hk", "us"):
        return []

    out: List[Dict[str, Any]] = []
    if region in ("cn", "hk"):
        targets = (
            [("sh000001", "上证指数"), ("sz399006", "创业板指"), ("sh000688", "科创50")]
            if region == "cn"
            else [("hkHSI", "恒生指数"), ("hkHSTECH", "恒生科技")]
        )
        syms = ",".join(c for c, _ in targets)
        try:
            resp = requests.get(
                f"https://qt.gtimg.cn/q={syms}",
                headers={**HTTP_HEADERS, "Referer": "https://finance.qq.com"},
                timeout=5,
            )
            resp.raise_for_status()
            resp.encoding = "gbk"
            lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
            for (code, name), line in zip(targets, lines):
                s, e = line.find('"'), line.rfind('"')
                if s >= 0 and e > s:
                    p = line[s + 1 : e].split("~")
                    if len(p) > 32:
                        curr = _safe_float(p[3])
                        pct = _safe_float(p[32])
                        if curr is not None and pct is not None:
                            out.append({"code": code, "name": name, "current": round(curr, 2), "change_pct": round(pct, 2)})
            if out:
                return out
        except Exception as exc:
            logger.debug("Tencent benchmark snapshot (%s) failed: %s", region, exc)

    # YFinance fallback (US or failed HK/CN)
    yf_targets = {
        "cn": [("sh000001", "上证指数", "000001.SS"), ("sz399006", "创业板指", "399006.SZ")],
        "hk": [("hkHSI", "恒生指数", "^HSI"), ("hkHSTECH", "恒生科技", "HSTECH.HK")],
        "us": [("SPX", "标普500", "^GSPC"), ("NDX", "纳斯达克100", "^NDX")],
    }.get(region, [])
    try:
        import yfinance as yf

        for code, name, yf_sym in yf_targets:
            try:
                hist = yf.Ticker(yf_sym).history(period="5d")
                if hist is not None and len(hist) >= 2:
                    curr = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2])
                    pct = ((curr - prev) / prev * 100.0) if prev else 0.0
                    out.append({"code": code, "name": name, "current": round(curr, 2), "change_pct": round(pct, 2)})
            except Exception:
                continue
    except Exception:
        pass
    return out


def fetch_market_review_data(region: str = "cn") -> Dict[str, Any]:
    """Fetch major market indices (and CN market breadth/sectors if available)."""
    region = region.lower()
    if region not in MARKET_INDICES_CONFIG:
        region = "cn"

    indices_out: List[Dict[str, Any]] = []
    sources: List[str] = []

    if region == "cn":
        # Try Tencent batch quote first (fast & reliable)
        syms = ",".join(code for code, _, _ in MARKET_INDICES_CONFIG["cn"])
        try:
            resp = requests.get(
                f"https://qt.gtimg.cn/q={syms}",
                headers={**HTTP_HEADERS, "Referer": "https://finance.qq.com"},
                timeout=8,
            )
            resp.raise_for_status()
            resp.encoding = "gbk"
            lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
            for (code, name, _), line in zip(MARKET_INDICES_CONFIG["cn"], lines):
                s, e = line.find('"'), line.rfind('"')
                if s >= 0 and e > s:
                    p = line[s + 1 : e].split("~")
                    if len(p) > 37:
                        indices_out.append({
                            "code": code,
                            "name": name,
                            "current": _safe_float(p[3]),
                            "prev_close": _safe_float(p[4]),
                            "open": _safe_float(p[5]),
                            "change": _safe_float(p[31]),
                            "change_pct": _safe_float(p[32]),
                            "high": _safe_float(p[33]),
                            "low": _safe_float(p[34]),
                            "amount_yi": round((_safe_float(p[37]) or 0.0) / 10000.0, 2),  # 万 -> 亿
                        })
            if indices_out:
                sources.append("TencentQuote")
        except Exception as exc:
            logger.debug("Tencent CN index fetch failed: %s", exc)

    if not indices_out:
        import yfinance as yf

        for code, name, yf_sym in MARKET_INDICES_CONFIG[region]:
            try:
                hist = yf.Ticker(yf_sym).history(period="5d")
                if hist is not None and len(hist) >= 2:
                    curr = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2])
                    chg = curr - prev
                    pct = (chg / prev * 100.0) if prev else 0.0
                    indices_out.append({
                        "code": code,
                        "name": name,
                        "current": round(curr, 2),
                        "prev_close": round(prev, 2),
                        "open": round(float(hist["Open"].iloc[-1]), 2),
                        "high": round(float(hist["High"].iloc[-1]), 2),
                        "low": round(float(hist["Low"].iloc[-1]), 2),
                        "change": round(chg, 2),
                        "change_pct": round(pct, 2),
                    })
            except Exception as exc:
                logger.debug("YFinance index %s failed: %s", yf_sym, exc)
        if indices_out:
            sources.append("YFinance")

    breadth: Dict[str, Any] = {}
    sectors: Dict[str, List[Dict[str, Any]]] = {"top": [], "bottom": []}

    if region == "cn":
        try:
            import akshare as ak

            board_df = ak.stock_board_industry_name_em()
            if board_df is not None and not board_df.empty and "涨跌幅" in board_df.columns:
                board_df["涨跌幅"] = pd.to_numeric(board_df["涨跌幅"], errors="coerce")
                board_df = board_df.dropna(subset=["涨跌幅"]).sort_values("涨跌幅", ascending=False)
                sectors["top"] = [
                    {"name": str(r["板块名称"]), "change_pct": round(float(r["涨跌幅"]), 2)}
                    for _, r in board_df.head(5).iterrows()
                ]
                sectors["bottom"] = [
                    {"name": str(r["板块名称"]), "change_pct": round(float(r["涨跌幅"]), 2)}
                    for _, r in board_df.tail(5).sort_values("涨跌幅", ascending=True).iterrows()
                ]
                sources.append("AkShare(Sectors)")
        except Exception:
            pass

    return {
        "region": region,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "indices": indices_out,
        "breadth": breadth,
        "sectors": sectors,
        "sources": sources,
    }
