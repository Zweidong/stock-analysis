from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
import unittest
from unittest.mock import Mock, patch

import requests

import local_web
from src import web_tasks
from src.quant_detail import SECTIONS
from src.storage import HistoryStore
from src.web_sources import search_source, source_link, tiktok_items
from tests.test_core import _build_synthetic_rich_context


def fixture_context():
    return _build_synthetic_rich_context("300308", "cn", "中际旭创")


@contextmanager
def serve():
    with ThreadingHTTPServer(("127.0.0.1", 0), local_web.WebHandler) as server:
        server.history_db = None
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}"

        def post(path, data):
            return requests.post(root + path, json=data, headers={"Origin": root}, timeout=5)

        try:
            yield post
        finally:
            server.shutdown()
            thread.join()


class LocalWebTests(unittest.TestCase):
    def test_chart_history_and_legacy_results(self):
        from datetime import date, timedelta

        context = fixture_context()
        context.pop("recent_bars_10d", None)
        self.assertEqual(local_web.result_from_context(context)["bars"], [])
        rows = [dict(date=str(date(2025, 1, 1) + timedelta(days=i)), open=i, high=i+1,
                     low=i, close=i, volume=0) for i in range(1, 121)]
        bars = local_web.result_from_context(dict(context, chart_history=rows))["bars"]
        self.assertEqual(len(bars), 60)
        self.assertEqual(bars[0]["ma60"], 31.5)
        self.assertEqual([bars[-1][f"ma{d}"] for d in (5, 10, 20, 60)], [118, 115.5, 110.5, 90.5])
        rows[-2]["close"] = float("nan")
        rows[-1].pop("volume")
        legacy = local_web.result_from_context(dict(context, recent_bars_10d=rows[-10:]))["bars"]
        self.assertEqual(len(legacy), 9)
        for key in ("volume", "ma5", "ma60"):
            self.assertIsNone(legacy[-1][key])

    def test_defaults_and_switches(self):
        self.assertEqual(local_web.source_selection({"codes": "NVDA"}), ())
        self.assertEqual(local_web.settings({}), {
            "days": 300, "bias_threshold": 5, "strategy": "auto",
            "social_depth": "default", "pm_keywords": [],
        })
        html = (local_web.ROOT / "web/index.html").read_text(encoding="utf-8")
        for source in local_web.PROVIDERS:
            with self.subTest(source=source):
                control = next(line for line in html.splitlines() if f'data-source="{source}"' in line)
                self.assertEqual(" checked" in control, source == "polymarket")
                self.assertEqual(local_web.source_selection({"sources": {source: True}}), (source,))
        with self.assertRaises(ValueError):
            local_web.source_selection({"sources": {"reddit": "true"}})

    def test_source_calls_and_no_calls_when_off(self):
        statuses = {"status": "empty", "items": []}
        with serve() as post, patch.object(local_web, "analyze", return_value={"status": "success"}), \
                patch.object(local_web, "search_source", return_value=statuses) as fetch:
            for selected in [(), ("polymarket",), ("reddit",), ("tiktok",), ("news",)]:
                choice = {source: source in selected for source in local_web.PROVIDERS}
                response = post("/api/analyze", {"codes": "NVDA NVDA", "sources": choice})
                events = [json.loads(line) for line in response.iter_lines()]
                self.assertEqual(events[0]["duplicates"], 1)
                self.assertEqual(events[1]["status"], "success")
                self.assertEqual([event["source"] for event in events if "source" in event], list(selected))
                self.assertEqual(fetch.call_count, len(selected))
                if selected:
                    self.assertEqual(events[2]["result"]["status"], "empty")
                    self.assertEqual(fetch.call_args.args[:2], (selected[0], "NVDA"))
                fetch.reset_mock()

    def test_parallel_search_with_partial_failure(self):
        barrier = Barrier(2)

        def lookup(source, code, *_):
            if code == "NVDA":
                barrier.wait(timeout=2)
            if source == "reddit":
                raise TimeoutError()
            return {"status": "partial", "items": [{"title": code}]}

        with serve() as post, patch.object(local_web, "analyze", return_value={"status": "success"}), \
                patch.object(local_web, "search_source", side_effect=lookup) as fetch:
            response = post("/api/analyze", {"codes": "NVDA AAPL", "sources": {"reddit": True, "tiktok": True}})
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(fetch.call_count, 4)
            self.assertEqual(sum(event.get("status") == "success" for event in events), 2)
            for row_id in (0, 1):
                row_events = [event for event in events if event.get("id") == row_id]
                self.assertEqual(row_events[0]["status"], "success")
                self.assertEqual({event["source"]: event["result"]["status"] for event in row_events[1:]},
                                 {"reddit": "unavailable", "tiktok": "partial"})

    def test_link_allowlist_and_index_filtering(self):
        for source, url in [
            ("polymarket", "https://polymarket.com/event/nvidia"),
            ("reddit", "https://www.reddit.com/r/stocks/comments/abc123/"),
            ("tiktok", "https://www.tiktok.com/@name/video/7715131651684175118"),
            ("news", "https://news.google.com/rss/articles/CBabc"),
        ]:
            self.assertEqual(source_link(source, url + "?tracking=x"), url)
            for invalid in (url.replace("https://", "http://"), url.replace("https://", "https://evil@"),
                            url.replace(".com", ".com.example.org"), "javascript:alert(1)", url + "/%2F.."):
                self.assertIsNone(source_link(source, invalid))
        self.assertIsNone(source_link("reddit", "https://www.reddit.com/search?q=NVDA"))
        self.assertIsNone(source_link("tiktok", "https://www.tiktok.com/@name"))
        self.assertIsNone(source_link("news", "https://news.google.com/url?url=https://example.org"))

        source = Mock()
        source.get.return_value = """
          <div class="mc_vtvc" mmeta='{"pgurl":"https://www.tiktok.com/@name/video/7715131651684175118"}'>
            <div class="mc_vtvc_title" title="Apple earnings discussion"></div>
            <span class="meta_pd_content">2 days ago</span>
          </div>
          <div class="mc_vtvc" mmeta='{"pgurl":"https://www.tiktok.com/@name/video/7715131651684175119"}'>
            <div class="mc_vtvc_title" title="Unrelated video"></div>
          </div>
          <div class="mc_vtvc" mmeta='{"pgurl":"https://example.com/news"}'>
            <div class="mc_vtvc_title" title="Apple news"></div>
          </div>
        """
        items = tiktok_items(source, "Apple AAPL", ["Apple", "AAPL"], 10)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["time"], "2 days ago")
        self.assertEqual(tiktok_items(source, "NVIDIA", ["NVIDIA"], 10), [])
        with patch("src.web_sources.reddit_items", return_value=[]):
            self.assertEqual(search_source("reddit", "NVDA", "NVIDIA", "us", {})["status"], "empty")

    def test_preview_archive_history_and_no_real_notification(self):
        context = fixture_context()
        row = local_web.result_from_context(context)
        row["reference"] = web_tasks.sections(row.pop("supplement"))
        token = web_tasks.remember(context["code"], row, context)
        with serve() as post, TemporaryDirectory() as folder, patch.object(web_tasks, "BASE", Path(folder)), \
                patch.object(web_tasks, "notify", return_value={"chunks": 1}) as notify:
            preview = post("/api/task", {"action": "preview", "token": token, "variant": "full"})
            self.assertEqual(len(preview.json()["sections"]), 4)
            self.assertTrue(preview.json()["reference"])
            self.assertEqual(post("/api/task", {"action": "download", "token": token, "variant": "mobile"}).status_code, 200)
            archived = post("/api/task", {"action": "archive", "token": token}).json()
            self.assertTrue((Path(archived["path"]) / "mobile.md").is_file())
            self.assertTrue((Path(archived["path"]) / "full.md").is_file())
            found = post("/api/task", {"action": "history", "code": context["code"]}).json()
            self.assertEqual(len(found["reports"]), 1)
            self.assertEqual(post("/api/task", {"action": "notify", "token": token}).status_code, 422)
            notify.assert_not_called()
            self.assertEqual(post("/api/task", {"action": "notify", "token": token, "confirm": True}).json()["chunks"], 1)

    def test_formal_history_read_only_and_model_mock(self):
        context = fixture_context()
        token = web_tasks.remember(context["code"], local_web.result_from_context(context), context)
        with TemporaryDirectory() as folder, patch.object(web_tasks, "BASE", Path(folder)):
            db = Path(folder) / "formal.db"
            HistoryStore(db)
            before = db.read_bytes()
            store = HistoryStore(db, read_only=True)
            self.assertEqual(web_tasks.history(context["code"], db)["official"]["analyses"], [])
            self.assertEqual(db.read_bytes(), before)
            with self.assertRaises(sqlite3.OperationalError):
                with store._connect() as connection:
                    connection.execute("DELETE FROM analysis_history")
        response = {"choices": [{"message": {"content": json.dumps({
            "code": context["code"], "quant_commentary": {section.key: "趋势仍需确认。" for section in SECTIONS},
        })}}]}
        calls = []

        class ModelFixture(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                result = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), ModelFixture) as model, serve() as post:
            thread = Thread(target=model.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {
                    "STOCK_WEB_AI_URL": f"http://127.0.0.1:{model.server_port}/v1/chat/completions",
                    "STOCK_WEB_AI_MODEL": "fixture", "STOCK_WEB_AI_API_KEY": "",
                }):
                    result = post("/api/task", {"action": "ai", "token": token}).json()
                self.assertEqual(result["model"], "fixture")
                self.assertTrue(all(section["commentary"] for section in result["sections"]))
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], "/v1/chat/completions")
                self.assertEqual(calls[0][1]["model"], "fixture")
            finally:
                model.shutdown()
                thread.join()
        with patch.dict(os.environ, {
            "WECHAT_WEBHOOK_URL": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=fixture",
        }), patch("src.notifier.requests.post") as wecom:
            wecom.return_value.json.return_value = {"errcode": 0}
            result = web_tasks.notify(web_tasks.result_for(token))
            self.assertGreater(result["chunks"], 0)
            self.assertEqual(result["chunks"], wecom.call_count)


if __name__ == "__main__":
    unittest.main()
