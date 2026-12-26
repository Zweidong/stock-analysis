"""Loopback-only browser entry point for the project's native quantitative analysis."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import BoundedSemaphore

from src.market_context import MARKET_DEFAULT_CURRENCY, SUFFIX_MARKET_MAP, normalize_stock_code
from src.quant_detail import build_quant_detail, forecast_ranges, positive_price, usable_daily
from src.web_sources import PROVIDERS, search_source, timestamp
from src import web_tasks


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/tasks.js": ("tasks.js", "text/javascript"),
}
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_CODES = 12
MAX_BODY = 4096
STOCK_TIMEOUT = 60
BATCH_SLOTS = BoundedSemaphore(2)
TASK_SLOTS = BoundedSemaphore(2)
CN_CODE = re.compile(r"(?:SH|SZ|BJ)?[0-9]{6}(?:\.(?:SS|SH|SZ|BJ))?")
HK_CODE = re.compile(r"(?:HK[0-9]{1,5}|[0-9]{5}|[0-9]{1,5}\.HK)")
US_CODE = re.compile(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?")
INTL_CODE = re.compile(r"[A-Z0-9]{1,10}\.(?:" + "|".join(
    suffix[1:] for suffix, market in SUFFIX_MARKET_MAP.items() if market not in ("cn", "hk")
) + r")")


def parse_codes(value: str) -> tuple[list[dict], int]:
    rows = []
    seen = set()
    duplicates = 0
    for token in filter(None, re.split(r"[,，\s]+", value)):
        upper = token.upper()
        valid = token.isascii() and any(
            pattern.fullmatch(upper) for pattern in (CN_CODE, HK_CODE, US_CODE, INTL_CODE)
        )
        code = normalize_stock_code(upper.replace("-", "."))[0] if valid else token
        key = (valid, code if valid else token.casefold())
        if key in seen:
            duplicates += 1
            continue
        if len(rows) >= MAX_CODES:
            raise ValueError(f"每批最多分析 {MAX_CODES} 个不同代码。")
        seen.add(key)
        row = {"id": len(rows), "code": code, "status": "pending" if valid else "invalid"}
        if not valid:
            row["message"] = "代码格式无效。示例：600519、00700.HK、AAPL、2330.TW。"
        rows.append(row)
    if not rows:
        raise ValueError("请输入至少一个股票代码。")
    return rows, duplicates


def source_selection(payload):
    choices = payload.get("sources", {})
    if (not isinstance(choices, dict) or choices.keys() - PROVIDERS.keys()
            or any(type(value) is not bool for value in choices.values())):
        raise ValueError("来源选项必须使用布尔值。")
    return tuple(source for source in PROVIDERS if choices.get(source) is True)


def settings(payload):
    supplied = payload.get("settings", {})
    if not isinstance(supplied, dict):
        raise ValueError("高级参数格式无效。")
    days = supplied.get("days", 300)
    bias = supplied.get("bias_threshold", 5)
    strategy = supplied.get("strategy", "auto")
    keywords = supplied.get("pm_keywords", "")
    depth = supplied.get("social_depth", "default")
    if type(days) is not int or not 60 <= days <= 1200:
        raise ValueError("K 线长度须为 60 至 1200。")
    if type(bias) not in (int, float) or not 0.1 <= bias <= 50:
        raise ValueError("MA5 乖离阈值须为 0.1% 至 50%。")
    if not isinstance(strategy, str) or (
        strategy not in ("auto", "off") and strategy not in {item["id"] for item in web_tasks.strategy_options()}
    ):
        raise ValueError("请选择已内置的策略。")
    if not isinstance(keywords, str) or len(keywords) > 180:
        raise ValueError("Polymarket 检索关键词过长。")
    if depth not in ("default", "quick"):
        raise ValueError("社媒检索深度无效。")
    return {"days": days, "bias_threshold": bias, "strategy": strategy, "social_depth": depth,
            "pm_keywords": [term.strip() for term in re.split(r"[,，]", keywords) if term.strip()][:4]}


def worker_main() -> None:
    # Import provider modules inside the isolated process.
    import yfinance
    yfinance.set_tz_cache_location(str(Path.cwd() / "yfinance"))
    job = json.load(sys.stdin)
    if job["action"] == "market":
        result = web_tasks.market_review(job["region"])
    elif job["action"] == "backtest":
        result = web_tasks.backtest(job["code"], job["days"], tuple(job["horizons"]))
    else:
        from src.decision_engine import build_analysis_context

        options = job["options"]
        context = build_analysis_context(
            job["code"], days=options["days"], bias_threshold=options["bias_threshold"],
            strategy_name=options["strategy"], include_polymarket=False,
            enable_proxy_corr=False, persist_history=False, include_chart=True,
        )
        row = result_from_context(context)
        context.pop("chart_history", None)
        supplement = row.pop("supplement")
        if supplement:
            row["reference"] = web_tasks.sections(supplement)
        result = {"row": row, "context": context}
    Path("result.json").write_text(
        json.dumps(web_tasks.json_data(result), ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8",
    )


def chart_bars(history):
    """Use 59 warm-up closes for the first visible MA60. Never fill gaps."""
    from src.quant_detail import number, record

    rows = [record(item) for item in history[-119:]] if isinstance(history, list) else []
    closes = [positive_price(item.get("close")) for item in rows]
    bars = []
    for end, item in enumerate(rows, 1):
        if end <= len(rows) - 60 or not item.get("date"):
            continue
        bar = {key: positive_price(item.get(key)) for key in ("open", "high", "low", "close")}
        if None in bar.values() or bar["low"] != min(bar.values()) or bar["high"] != max(bar.values()):
            continue
        bar["date"] = str(item["date"])[:10]
        volume = number(item.get("volume"))
        bar["volume"] = volume if volume is not None and volume >= 0 else None
        for days in (5, 10, 20, 60):
            window = closes[end-days:end]
            bar[f"ma{days}"] = round(sum(window) / days, 4) if end >= days and all(window) else None
        bars.append(bar)
    return bars


def result_from_context(context: dict) -> dict:
    from src.decision_engine import format_context_markdown

    bar = context["latest_bar"]
    realtime = context["realtime"]
    close = positive_price(bar.get("close"))
    quote = positive_price(realtime.get("price"))
    currency = realtime.get("currency") or MARKET_DEFAULT_CURRENCY[context["market"]]
    context = {**context, "realtime": {**realtime, "currency": currency}}
    sufficient = usable_daily(context)
    trend = context["trend_analysis"] if sufficient else {}
    status, message = "success", None
    if not sufficient:
        status, message = "partial", "可用日线不足，暂不能完成趋势评分。"
    if close is None and quote is None:
        status, message = "error", "未取得可用行情。请检查代码，或稍后重试。"
    return {
        "status": status,
        "name": context["stock_name"],
        "market": context["market_role"],
        "currency": currency,
        "quote": quote,
        "quote_source": realtime.get("source") if quote is not None else None,
        "close": close,
        "date": bar.get("date"),
        "score": trend.get("signal_score"),
        "signal": trend.get("buy_signal"),
        "trend": trend.get("trend_status"),
        "bars": chart_bars(context.get("chart_history") or context.get("recent_bars_10d")),
        "horizons": forecast_ranges(context),
        "detail": build_quant_detail(context),
        "supplement": format_context_markdown(context, compact=True, for_web=True) if sufficient else None,
        "message": message,
    }


def run_worker(job: dict) -> dict | None:
    # Keep inherited account settings, service tokens, proxy credentials, and .env out of workers.
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PATHEXT", "LANG"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="stock-web-") as directory:
        env.update(TEMP=directory, TMP=directory, TMPDIR=directory)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            with subprocess.Popen(
                [sys.executable, str(ROOT / "local_web.py"), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", cwd=directory, env=env, creationflags=flags,
            ) as process:
                try:
                    process.communicate(json.dumps(job, ensure_ascii=False), timeout=STOCK_TIMEOUT)
                except subprocess.TimeoutExpired:
                    # A Windows virtualenv launcher can have a separate Python child.
                    if os.name == "nt" and process.poll() is None:
                        system_root = os.environ.get("SystemRoot", r"C:\Windows")
                        taskkill = Path(system_root) / "System32" / "taskkill.exe"
                        try:
                            subprocess.run(
                                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=5, creationflags=flags,
                            )
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                    raise TimeoutError
                if process.returncode == 0:
                    return json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return None


def analyze(code, options):
    try:
        result = run_worker({"action": "analyze", "code": code, "options": options})
    except TimeoutError:
        return {"status": "timeout", "message": f"此股票超过 {STOCK_TIMEOUT} 秒，请稍后重试。"}
    if not result:
        return {"status": "error", "message": "分析过程出错，请稍后重试。"}
    row = result["row"]
    if row["status"] in ("success", "partial"):
        row["token"] = web_tasks.remember(code, row, result["context"])
    return row


def get_source(source, code, name, market, options, price=None):
    try:
        return search_source(source, code, name, market, options, price)
    except Exception:
        return {"provider": PROVIDERS[source], "status": "unavailable", "items": [],
                "time": timestamp(), "message": "提供方数据暂时无法处理。"}


class WebHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_request(self, code="-", size="-"):
        pass

    def send_headers(self, status: int, content_type: str, length: int | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def send_data(self, status: int, content_type: str, data: bytes) -> None:
        self.send_headers(status, content_type, len(data))
        self.wfile.write(data)

    def send_message(self, status: int, message: str) -> None:
        self.send_json(status, {"message": message})

    def send_json(self, status, value):
        self.send_data(status, "application/json", json.dumps(
            value, ensure_ascii=False, allow_nan=False,
        ).encode())

    @property
    def authority(self) -> str:
        return f"{HOST}:{self.server.server_port}"

    def same_host(self) -> bool:
        return self.headers.get_all("Host") == [self.authority]

    def do_GET(self):
        if not self.same_host():
            self.send_message(403, "请通过本机地址访问。")
        elif self.path in ASSETS:
            file, content_type = ASSETS[self.path]
            self.send_data(200, content_type, (ROOT / "web" / file).read_bytes())
        elif self.path == "/api/options":
            self.send_json(200, {"strategies": web_tasks.strategy_options()})
        else:
            self.send_message(404, "页面不存在。")

    def do_POST(self):
        if self.path not in ("/api/analyze", "/api/task"):
            self.send_message(404, "接口不存在。")
            return
        if (
            not self.same_host()
            or self.headers.get_all("Origin") != [f"http://{self.authority}"]
            or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin")
        ):
            self.send_message(403, "仅接受本页面发起的分析。")
            return
        if self.headers.get_all("Content-Type") != ["application/json"] or "Transfer-Encoding" in self.headers:
            self.send_message(415, "请求须为 JSON。")
            return

        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,5}", lengths[0]):
            self.send_message(400, "请求长度无效。")
            return
        length = int(lengths[0])
        if not 0 < length <= MAX_BODY:
            self.send_message(413, "输入过长或为空。")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, TimeoutError, RecursionError):
            self.send_message(400, "无法读取请求内容。")
            return
        if not isinstance(payload, dict):
            self.send_message(400, "请求格式无效。")
            return
        if self.path == "/api/task":
            self.handle_task(payload)
            return
        if not isinstance(payload.get("codes"), str):
            self.send_message(400, "请输入股票代码。")
            return
        if any(0xD800 <= ord(char) <= 0xDFFF for char in payload["codes"]):
            self.send_message(400, "输入包含无效字符。")
            return
        try:
            rows, duplicates = parse_codes(payload["codes"])
            enabled = source_selection(payload)
            options = settings(payload)
        except ValueError as exc:
            self.send_message(400, str(exc))
            return
        if not BATCH_SLOTS.acquire(blocking=False):
            self.send_message(429, "当前有分析正在运行，请稍后重试。")
            return
        try:
            self.stream_results(rows, duplicates, enabled, options)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            BATCH_SLOTS.release()

    def handle_task(self, payload):
        if not TASK_SLOTS.acquire(blocking=False):
            self.send_message(429, "当前有任务正在运行，请稍后重试。")
            return
        try:
            self.run_task(payload)
        except TimeoutError:
            self.send_message(504, "任务超过时限，请稍后重试。")
        except web_tasks.TaskError as exc:
            self.send_message(422, str(exc))
        except (ConnectionError, BrokenPipeError):
            pass
        except Exception:
            self.send_message(500, "任务未完成，请稍后重试。")
        finally:
            TASK_SLOTS.release()

    def run_task(self, payload):
        action = payload.get("action")
        if action == "market":
            region = payload.get("region")
            if region not in ("cn", "hk", "us"):
                raise web_tasks.TaskError("请选择复盘市场。")
            sources = source_selection(payload)
            result = run_worker({"action": action, "region": region})
            if result is None:
                raise web_tasks.TaskError("大盘行情数据暂时无法取得。")
            if "polymarket" in sources:
                result["polymarket"] = get_source("polymarket", None, "", region, {})
        elif action in ("backtest", "history"):
            try:
                rows, _ = parse_codes(payload.get("code", "") if isinstance(payload.get("code"), str) else "")
            except ValueError:
                rows = []
            if len(rows) != 1 or rows[0]["status"] != "pending":
                raise web_tasks.TaskError("请输入一只有效股票代码。")
            code = rows[0]["code"]
            if action == "backtest":
                days = payload.get("days", 400)
                horizons = payload.get("horizons", [1, 5, 20])
                if (type(days) is not int or not 120 <= days <= 1200 or not isinstance(horizons, list)
                        or not 1 <= len(horizons) <= 5 or any(type(h) is not int or not 1 <= h <= 60 for h in horizons)):
                    raise web_tasks.TaskError("回测须输入 120–1200 根日线与 1–60 日的有效周期。")
                result = run_worker({"action": action, "code": code, "days": days, "horizons": sorted(set(horizons))})
                if result is None:
                    raise web_tasks.TaskError("回测数据暂时无法取得。")
            else:
                current = web_tasks.result_for(payload["token"]) if payload.get("token") else None
                if current and current["code"] != code:
                    current = None
                result = web_tasks.history(code, self.server.history_db, current)
        elif action in ("ai", "preview", "download", "archive", "notify"):
            record = web_tasks.result_for(payload.get("token"))
            if action in ("preview", "download"):
                variant = payload.get("variant")
                if variant not in ("full", "mobile"):
                    raise web_tasks.TaskError("请选择报告版式。")
                if action == "download":
                    data = web_tasks.make_report(record, variant).encode("utf-8")
                    self.send_data(200, "text/markdown", data)
                    return
                row = record["row"]
                result = {"code": record["code"], "name": row["name"], "time": record["captured"],
                          "sections": build_quant_detail(record["context"], record["ai"]),
                          "reference": row.get("reference") if variant == "full" else None,
                          "sources": record["sources"].copy(), "variant": variant}
            elif action == "archive":
                result = web_tasks.archive_report(record)
            elif action == "ai":
                result = web_tasks.ai_review(record)
            else:
                if payload.get("confirm") is not True:
                    raise web_tasks.TaskError("请明确确认发送企业微信。")
                result = web_tasks.notify(record)
        else:
            raise web_tasks.TaskError("任务类型无效。")
        self.send_json(200, result)

    def stream_results(self, rows, duplicates, enabled, options):
        def send(event: dict) -> None:
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        self.send_headers(200, "application/x-ndjson")
        send({"rows": rows, "duplicates": duplicates, "sources": enabled})
        pending = [row for row in rows if row["status"] == "pending"]
        with ThreadPoolExecutor(max_workers=3) as pool, ThreadPoolExecutor(max_workers=3) as source_pool:
            jobs = {pool.submit(analyze, row["code"], options): row for row in pending}
            lookups = {}
            try:
                while jobs or lookups:
                    finished, _ = wait(jobs.keys() | lookups.keys(), return_when=FIRST_COMPLETED)
                    for job in finished:
                        if job in jobs:
                            row = jobs.pop(job)
                            try:
                                result = job.result()
                            except Exception:
                                result = {"status": "error", "message": "分析过程出错，请稍后重试。"}
                            send({"id": row["id"], **result})
                            code, market = normalize_stock_code(row["code"])
                            for source in enabled:
                                task = source_pool.submit(
                                    get_source, source, code, result.get("name") or code, market,
                                    {**options, "trade_date": result.get("date")},
                                    result.get("quote") or result.get("close"),
                                )
                                lookups[task] = (row["id"], source, result.get("token"))
                        else:
                            row_id, source, token = lookups.pop(job)
                            result = job.result()
                            if token:
                                with web_tasks.ACTIVE_LOCK:
                                    if record := web_tasks.ACTIVE.get(token):
                                        record["sources"][source] = result
                            send({"id": row_id, "source": source, "result": result})
            finally:
                for job in jobs.keys() | lookups.keys():
                    job.cancel()
        send({"done": True})


def main() -> None:
    if sys.argv[1:] == ["--worker"]:
        worker_main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--history-db", type=Path, help="Optional read-only historical database")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    with ThreadingHTTPServer((HOST, args.port), WebHandler) as server:
        server.history_db = args.history_db
        print(f"http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
