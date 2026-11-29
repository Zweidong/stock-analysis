# -*- coding: utf-8 -*-
"""
Lightweight SQLite persistence for analysis history & trend comparison.
Mirrors ZhuLinsen/daily_stock_analysis/src/storage.py history tracking.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stock_analysis.db"


class HistoryStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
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
