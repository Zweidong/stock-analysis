# -*- coding: utf-8 -*-
"""
Lightweight SQLite persistence for analysis history & trend comparison.
Mirrors ZhuLinsen/daily_stock_analysis/src/storage.py history tracking.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from src.price_bounds import compute_log_winkler_score


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stock_analysis.db"


class HistoryStore:
    def __init__(self, db_path: Optional[Path] = None, *, read_only: bool = False):
        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            env_db = os.environ.get("STOCK_ANALYSIS_DB_PATH", "").strip()
            self.db_path = Path(env_db) if env_db else DEFAULT_DB_PATH
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = (
            sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)
            if self.read_only else sqlite3.connect(self.db_path)
        )
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL,
                    stock_name TEXT,
                    market TEXT,
                    analysis_date TEXT,
                    created_at TEXT NOT NULL,
                    sentiment_score INTEGER,
                    operation_advice TEXT,
                    decision_type TEXT,
                    action TEXT,
                    trend_prediction TEXT,
                    confidence_level TEXT,
                    strategy_name TEXT,
                    dashboard_json TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hist_code_created ON analysis_history(code, created_at DESC)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS polymarket_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL,
                    event_slug TEXT NOT NULL,
                    event_title TEXT,
                    top_outcome TEXT,
                    prob_pct REAL,
                    delta_1d_pts REAL,
                    delta_1w_pts REAL,
                    delta_1m_pts REAL,
                    scope TEXT,
                    captured_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pm_code_slug_time ON polymarket_snapshots(code, event_slug, captured_at DESC)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS price_bound_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL,
                    market TEXT,
                    pred_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    current_price REAL NOT NULL,
                    quant_lower_80 REAL NOT NULL,
                    quant_upper_80 REAL NOT NULL,
                    quant_lower_95 REAL NOT NULL,
                    quant_upper_95 REAL NOT NULL,
                    fused_lower_80 REAL NOT NULL,
                    fused_upper_80 REAL NOT NULL,
                    fused_lower_95 REAL NOT NULL,
                    fused_upper_95 REAL NOT NULL,
                    pm_weight REAL,
                    pm_scope TEXT,
                    regime TEXT,
                    calibration_mode TEXT,
                    pm_ladder_json TEXT,
                    evaluated_at TEXT,
                    target_end_date TEXT,
                    actual_high REAL,
                    actual_low REAL,
                    actual_close REAL,
                    quant_hit_80 INTEGER,
                    quant_hit_95 INTEGER,
                    fused_hit_80 INTEGER,
                    fused_hit_95 INTEGER,
                    quant_winkler_80 REAL,
                    fused_winkler_80 REAL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pb_code_date_h ON price_bound_predictions(code, pred_date DESC, horizon_days)"
            )

    def save_result(self, payload: Dict[str, Any], strategy_name: str = "default") -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_history (
                    code, stock_name, market, analysis_date, created_at,
                    sentiment_score, operation_advice, decision_type, action,
                    trend_prediction, confidence_level, strategy_name, dashboard_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload.get("code", "")),
                    str(payload.get("stock_name", "")),
                    str(payload.get("market", "")),
                    str(payload.get("analysis_date", now[:10])),
                    now,
                    payload.get("sentiment_score"),
                    str(payload.get("operation_advice", "")),
                    str(payload.get("decision_type", "")),
                    str(payload.get("action", "")),
                    str(payload.get("trend_prediction", "")),
                    str(payload.get("confidence_level", "")),
                    strategy_name,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def get_recent(self, code: str, limit: int = 5) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, code, stock_name, analysis_date, created_at,
                       sentiment_score, operation_advice, decision_type, action,
                       trend_prediction, confidence_level, strategy_name
                FROM analysis_history
                WHERE code = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (code, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_latest_polymarket_by_slug(self, code: str) -> Dict[str, Dict[str, Any]]:
        """Return the latest recorded snapshot per Polymarket event slug for a ticker."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_slug, event_title, top_outcome, prob_pct, captured_at
                FROM polymarket_snapshots
                WHERE code = ?
                ORDER BY captured_at DESC, id DESC
                """,
                (code,),
            ).fetchall()
        latest: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            slug = str(r["event_slug"])
            if slug not in latest:
                latest[slug] = dict(r)
        return latest

    def save_polymarket_snapshots(self, code: str, polymarket_data: Optional[Dict[str, Any]]) -> int:
        """Persist current Polymarket odds snapshots for future delta comparisons."""
        if not polymarket_data or not polymarket_data.get("markets"):
            return 0
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        scope = str(polymarket_data.get("scope") or "stock")
        count = 0
        with self._connect() as conn:
            for m in polymarket_data.get("markets") or []:
                outcomes = m.get("outcomes") or []
                if not outcomes:
                    continue
                top = outcomes[0]
                conn.execute(
                    """
                    INSERT INTO polymarket_snapshots (
                        code, event_slug, event_title, top_outcome, prob_pct,
                        delta_1d_pts, delta_1w_pts, delta_1m_pts, scope, captured_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(code),
                        str(m.get("slug", "")),
                        str(m.get("title", "")),
                        str(top.get("label", "")),
                        top.get("prob_pct"),
                        top.get("delta_1d_pts"),
                        top.get("delta_1w_pts"),
                        top.get("delta_1m_pts"),
                        scope,
                        now,
                    ),
                )
                count += 1
        return count

    def get_recent_polymarket(self, code: str, limit: int = 8) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_slug, event_title, top_outcome, prob_pct,
                       delta_1d_pts, delta_1w_pts, scope, captured_at
                FROM polymarket_snapshots
                WHERE code = ?
                ORDER BY captured_at DESC, id DESC
                LIMIT ?
                """,
                (code, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_price_bound_predictions(
        self,
        code: str,
        market: str,
        price_bounds: Optional[Dict[str, Any]],
        regime: str = "",
    ) -> int:
        """Persist dual-track (pure-quant vs PM-fused) price bound predictions safely per date/horizon."""
        if not price_bounds or not price_bounds.get("sufficient_data"):
            return 0
        horizons = price_bounds.get("horizons") or {}
        if not horizons:
            return 0

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pred_date = str(price_bounds.get("asof_date") or now[:10])[:10]
        pm_scope = str(price_bounds.get("pm_scope") or "none")
        saved = 0

        with self._connect() as conn:
            for h_key, h_data in horizons.items():
                if not isinstance(h_data, dict):
                    continue
                try:
                    h_days = int(h_data.get("horizon_days") or h_key)
                except (TypeError, ValueError):
                    continue
                qb = h_data.get("quant_bounds") or {}
                fb = h_data.get("fused_bounds") or h_data
                cur_p = float(h_data.get("current_price") or price_bounds.get("current_price") or 0.0)
                if cur_p <= 0:
                    continue
                q_l80 = float(qb.get("lower_80") or fb.get("lower_80") or 0.0)
                q_u80 = float(qb.get("upper_80") or fb.get("upper_80") or 0.0)
                q_l95 = float(qb.get("lower_95") or fb.get("lower_95") or 0.0)
                q_u95 = float(qb.get("upper_95") or fb.get("upper_95") or 0.0)
                f_l80 = float(fb.get("lower_80") or q_l80)
                f_u80 = float(fb.get("upper_80") or q_u80)
                f_l95 = float(fb.get("lower_95") or q_l95)
                f_u95 = float(fb.get("upper_95") or q_u95)
                pm_weight = float(h_data.get("pm_weight") or 0.0)
                cal_mode = str(h_data.get("calibration_mode") or "")
                ladder_json = json.dumps(
                    {
                        "pm_tier": h_data.get("pm_tier"),
                        "pm_implied_bounds": h_data.get("pm_implied_bounds"),
                        "used_markets": h_data.get("pm_used_markets"),
                        "structural_anchors": h_data.get("structural_anchors"),
                    },
                    ensure_ascii=False,
                )

                existing = conn.execute(
                    """
                    SELECT id, evaluated_at FROM price_bound_predictions
                    WHERE code = ? AND pred_date = ? AND horizon_days = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (str(code), pred_date, h_days),
                ).fetchone()

                if existing is not None:
                    if existing["evaluated_at"] is not None:
                        continue
                    conn.execute(
                        """
                        UPDATE price_bound_predictions
                        SET market = ?, created_at = ?, current_price = ?,
                            quant_lower_80 = ?, quant_upper_80 = ?, quant_lower_95 = ?, quant_upper_95 = ?,
                            fused_lower_80 = ?, fused_upper_80 = ?, fused_lower_95 = ?, fused_upper_95 = ?,
                            pm_weight = ?, pm_scope = ?, regime = ?, calibration_mode = ?, pm_ladder_json = ?
                        WHERE id = ?
                        """,
                        (
                            str(market), now, cur_p,
                            q_l80, q_u80, q_l95, q_u95,
                            f_l80, f_u80, f_l95, f_u95,
                            pm_weight, pm_scope, str(regime), cal_mode, ladder_json,
                            int(existing["id"]),
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO price_bound_predictions (
                            code, market, pred_date, created_at, horizon_days, current_price,
                            quant_lower_80, quant_upper_80, quant_lower_95, quant_upper_95,
                            fused_lower_80, fused_upper_80, fused_lower_95, fused_upper_95,
                            pm_weight, pm_scope, regime, calibration_mode, pm_ladder_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(code), str(market), pred_date, now, h_days, cur_p,
                            q_l80, q_u80, q_l95, q_u95,
                            f_l80, f_u80, f_l95, f_u95,
                            pm_weight, pm_scope, str(regime), cal_mode, ladder_json,
                        ),
                    )
                saved += 1
        return saved

    def evaluate_matured_predictions(self, code: str, df: Optional[pd.DataFrame]) -> int:
        """Evaluate unevaluated predictions once H trading bars exist strictly after pred_date."""
        if df is None or df.empty or "date" not in df.columns:
            return 0
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
        for col in ("high", "low", "close"):
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work = work.dropna(subset=["high", "low", "close"]).sort_values("date").reset_index(drop=True)
        if work.empty:
            return 0

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        evaluated_count = 0

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT * FROM price_bound_predictions
                WHERE code = ? AND evaluated_at IS NULL
                ORDER BY pred_date ASC, horizon_days ASC
                """,
                (str(code),),
            ).fetchall()

            for row in pending:
                pred_date = str(row["pred_date"])[:10]
                h_days = int(row["horizon_days"])
                after = work[work["date"] > pred_date]
                if len(after) < h_days:
                    continue
                win = after.iloc[:h_days]
                act_hi = float(win["high"].max())
                act_lo = float(win["low"].min())
                act_cl = float(win["close"].iloc[-1])
                target_end = str(win["date"].iloc[-1])
                ref_p = float(row["current_price"])

                q_hit80 = 1 if (act_lo >= float(row["quant_lower_80"]) and act_hi <= float(row["quant_upper_80"])) else 0
                q_hit95 = 1 if (act_lo >= float(row["quant_lower_95"]) and act_hi <= float(row["quant_upper_95"])) else 0
                f_hit80 = 1 if (act_lo >= float(row["fused_lower_80"]) and act_hi <= float(row["fused_upper_80"])) else 0
                f_hit95 = 1 if (act_lo >= float(row["fused_lower_95"]) and act_hi <= float(row["fused_upper_95"])) else 0

                q_w80 = compute_log_winkler_score(
                    ref_p, float(row["quant_lower_80"]), float(row["quant_upper_80"]), act_lo, act_hi, alpha=0.20
                )
                f_w80 = compute_log_winkler_score(
                    ref_p, float(row["fused_lower_80"]), float(row["fused_upper_80"]), act_lo, act_hi, alpha=0.20
                )

                conn.execute(
                    """
                    UPDATE price_bound_predictions
                    SET evaluated_at = ?, target_end_date = ?, actual_high = ?, actual_low = ?, actual_close = ?,
                        quant_hit_80 = ?, quant_hit_95 = ?, fused_hit_80 = ?, fused_hit_95 = ?,
                        quant_winkler_80 = ?, fused_winkler_80 = ?
                    WHERE id = ?
                    """,
                    (
                        now, target_end, round(act_hi, 4), round(act_lo, 4), round(act_cl, 4),
                        q_hit80, q_hit95, f_hit80, f_hit95, q_w80, f_w80, int(row["id"]),
                    ),
                )
                evaluated_count += 1
        return evaluated_count

    def get_price_bound_history(self, code: str, limit: int = 15) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, code, market, pred_date, created_at, horizon_days, current_price,
                       quant_lower_80, quant_upper_80, quant_lower_95, quant_upper_95,
                       fused_lower_80, fused_upper_80, fused_lower_95, fused_upper_95,
                       pm_weight, pm_scope, regime, calibration_mode,
                       evaluated_at, target_end_date, actual_high, actual_low, actual_close,
                       quant_hit_80, quant_hit_95, fused_hit_80, fused_hit_95,
                       quant_winkler_80, fused_winkler_80
                FROM price_bound_predictions
                WHERE code = ?
                ORDER BY pred_date DESC, horizon_days ASC, id DESC
                LIMIT ?
                """,
                (str(code), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_price_bound_track_record(self, code: str) -> Dict[str, Any]:
        """Aggregate dual-track accuracy & Winkler scores for matured predictions of a stock."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT horizon_days, pm_weight, quant_hit_80, quant_hit_95,
                       fused_hit_80, fused_hit_95, quant_winkler_80, fused_winkler_80
                FROM price_bound_predictions
                WHERE code = ? AND evaluated_at IS NOT NULL
                """,
                (str(code),),
            ).fetchall()

        if not rows:
            return {"code": code, "total_evaluated": 0, "by_horizon": {}}

        tot = len(rows)
        q80 = sum(int(r["quant_hit_80"] or 0) for r in rows)
        f80 = sum(int(r["fused_hit_80"] or 0) for r in rows)
        q95 = sum(int(r["quant_hit_95"] or 0) for r in rows)
        f95 = sum(int(r["fused_hit_95"] or 0) for r in rows)
        qw_vals = [float(r["quant_winkler_80"]) for r in rows if r["quant_winkler_80"] is not None]
        fw_vals = [float(r["fused_winkler_80"]) for r in rows if r["fused_winkler_80"] is not None]
        pm_ws = [float(r["pm_weight"]) for r in rows if r["pm_weight"] is not None]

        by_h: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            hk = str(r["horizon_days"])
            by_h.setdefault(hk, {"count": 0, "q80": 0, "f80": 0})
            by_h[hk]["count"] += 1
            by_h[hk]["q80"] += int(r["quant_hit_80"] or 0)
            by_h[hk]["f80"] += int(r["fused_hit_80"] or 0)

        by_h_out = {
            hk: {
                "count": d["count"],
                "quant_hit_80_pct": round(d["q80"] / d["count"] * 100.0, 1),
                "fused_hit_80_pct": round(d["f80"] / d["count"] * 100.0, 1),
            }
            for hk, d in by_h.items()
        }

        return {
            "code": code,
            "total_evaluated": tot,
            "quant_hit_80_pct": round(q80 / tot * 100.0, 1),
            "fused_hit_80_pct": round(f80 / tot * 100.0, 1),
            "quant_hit_95_pct": round(q95 / tot * 100.0, 1),
            "fused_hit_95_pct": round(f95 / tot * 100.0, 1),
            "quant_avg_winkler": round(sum(qw_vals) / len(qw_vals), 2) if qw_vals else None,
            "fused_avg_winkler": round(sum(fw_vals) / len(fw_vals), 2) if fw_vals else None,
            "avg_pm_weight_pct": round((sum(pm_ws) / len(pm_ws)) * 100.0, 1) if pm_ws else 0.0,
            "by_horizon": by_h_out,
        }
