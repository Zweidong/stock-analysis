"""The fixed template through the browser projection and real CLI dispatch."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import local_web
import main
from src.quant_detail import MISSING, SECTIONS, build_quant_detail, forecast_ranges
from tests.test_core import _build_synthetic_rich_context


class QuantTemplateTests(unittest.TestCase):
    def setUp(self):
        self.context = _build_synthetic_rich_context("300308", "cn", "中际旭创")
        self.context["realtime"].update(price=125.5, source="Tencent")
        self.context["trend_analysis"]["bias_ma5"] = 0
        self.context["polymarket"] = None

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["main.py", *map(str, args)]), redirect_stdout(stdout), redirect_stderr(stderr):
            status = main.main()
        return status, stdout.getvalue(), stderr.getvalue()

    def test_cli_context_prompt_render_and_web_use_same_values_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "context.json"
            verdict = Path(directory) / "ai.json"
            with patch.object(main, "build_analysis_context", return_value=self.context):
                status, _, error = self.cli("context", "300308", "--compact", "--no-polymarket", "--save-context", snapshot)
            self.assertEqual(status, 0, error)
            saved_context, = json.loads(snapshot.read_text(encoding="utf-8"))
            status, prompt, _ = self.cli("quant-prompt")
            self.assertEqual(status, 0)
            schema = json.loads(prompt.split("```json\n")[1].split("```")[0])
            self.assertEqual(list(schema["quant_commentary"]), [section.key for section in SECTIONS])
            schema["code"] = "sz300308"
            schema["quant_commentary"] = {"provenance": "以最新日线为准。", "technical": "趋势结构偏强。"}
            verdict.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
            web = local_web.result_from_context(saved_context)
            self.assertEqual(web["detail"], build_quant_detail(saved_context))
            self.assertEqual(web["horizons"], forecast_ranges(saved_context))
            self.assertIn("基本面与分红", web["supplement"])
            self.assertIn("筹码与主力资金", web["supplement"])
            self.assertIn("策略适配度 Top 候选对比", web["supplement"])
            self.assertNotIn("显著异动必查提示", web["supplement"])
            for mode in ("full", "mobile"):
                status, rendered, error = self.cli("render", verdict, "--merge-context", snapshot, "--quant-template", "--mode", mode)
                self.assertEqual(status, 0, error)
                self.assertEqual([line[4:] for line in rendered.splitlines() if line.startswith("### ")],
                                 [section["title"] for section in web["detail"]])
                self.assertIn("趋势结构偏强。", rendered)
                self.assertIn("以最新日线为准。", rendered)
                self.assertIn("暂无解读", rendered)
                self.assertIn("**MA5 乖离率** — 0%", rendered)
                for row in web["detail"][0]["rows"]:
                    if "区间" in row["label"] and row["value"]:
                        self.assertIn(row["value"], rendered)

    def test_partial_context_does_not_surface_defaults_or_invalid_ranges(self):
        self.context.update(
            latest_bar={}, data_quality_issues=["daily_bars_insufficient"],
            price_bounds={"sufficient_data": False, "horizons": {"1": {"lower_80": 1, "upper_80": 2}}},
        )
        web = local_web.result_from_context(self.context)
        self.assertEqual(web["status"], "partial")
        self.assertEqual(web["quote"], 125.5)
        self.assertIsNone(web["score"])
        self.assertIsNone(web["supplement"])
        self.assertEqual(web["horizons"], {1: {}, 5: {}, 20: {}})
        self.assertTrue(all(row["value"] is None for row in web["detail"][0]["rows"]))
        self.assertEqual(web["detail"][-1]["rows"][1]["value"], "Tencent")
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "context.json"
            verdict = Path(directory) / "ai.json"
            snapshot.write_text(json.dumps(self.context), encoding="utf-8")
            verdict.write_text('{"code":"300308","quant_commentary":{"technical":null}}', encoding="utf-8")
            status, rendered, error = self.cli("render", verdict, "--merge-context", snapshot, "--quant-template")
            self.assertEqual(status, 0, error)
            self.assertIn(f"**技术趋势评分** — {MISSING}", rendered)
            self.assertIn(f"**1 日 · 80% 区间** — {MISSING}", rendered)
            self.assertIn("可用日线不足", rendered)

    def test_cli_rejects_contract_drift_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "context.json"
            verdict = Path(directory) / "ai.json"
            output = Path(directory) / "out.md"
            snapshot.write_text(json.dumps([self.context]), encoding="utf-8")
            examples = (
                ({"code": "300308", "price_bounds": {}}, "unexpected field(s): price_bounds"),
                ({"code": "300308", "quant_commentary": []}, "quant_commentary: expected an object"),
                ({"code": "300308", "quant_commentary": {"volume": "未知"}}, "unknown section(s): volume"),
                ({"code": "300308", "quant_commentary": {"technical": 99}}, "quant_commentary.technical"),
                ({"code": "300308", "quant_commentary": {"technical": "MA5高于预期"}}, "quant_commentary.technical"),
                ({"code": 300308}, "item 1.code"),
                ({"code": "AAPL"}, "no saved context"),
            )
            for payload, message in examples:
                with self.subTest(payload=payload):
                    verdict.write_text(json.dumps(payload), encoding="utf-8")
                    status, _, error = self.cli("render", verdict, "--merge-context", snapshot, "--quant-template", "--out", output)
                    self.assertEqual(status, 2)
                    self.assertIn(message, error)
                    self.assertFalse(output.exists())
            verdict.write_text('{"code":"300308","dashboard":{"data_perspective":{"price_position":[]}}}', encoding="utf-8")
            status, _, error = self.cli("render", verdict, "--merge-context", snapshot)
            self.assertEqual(status, 2)
            self.assertIn("dashboard.data_perspective.price_position", error)

    def test_invalid_and_partial_range_pairs(self):
        self.context["price_bounds"] = {"sufficient_data": True, "horizons": {
            "1": {"lower_80": 12, "upper_80": 10, "lower_95": 0.015, "upper_95": 20},
            "5": {"lower_80": True, "upper_80": 40, "lower_95": 1, "upper_95": float("inf")},
        }}
        self.assertEqual(forecast_ranges(self.context), {1: {95: (0.015, 20)}, 5: {}, 20: {}})


if __name__ == "__main__":
    unittest.main()
