"""Lightweight SQLite manager for saving and retrieving code review history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "review_history.db"


class DBManager:
    """Stores compact review summaries locally in SQLite."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    language TEXT NOT NULL,
                    overall_score INTEGER NOT NULL,
                    overall_grade TEXT NOT NULL,
                    errors_count INTEGER NOT NULL,
                    quality_count INTEGER NOT NULL,
                    security_count INTEGER NOT NULL,
                    test_cases_count INTEGER NOT NULL,
                    ai_mode TEXT NOT NULL,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_review(self, report_data: Dict[str, Any]) -> bool:
        """Persist a completed review record. Returns True on success."""
        metrics = report_data.get("metrics", {})
        compact_summary = {
            "executive_summary": report_data.get("executive_summary", ""),
            "recommendations": report_data.get("recommendations", [])[:5],
            "quality_score": metrics.get("quality_score", 0),
            "security_score": metrics.get("security_score", 0),
        }
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO reviews (
                        report_id, created_at, filename, language,
                        overall_score, overall_grade, errors_count,
                        quality_count, security_count, test_cases_count,
                        ai_mode, summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(report_data.get("report_id", "")),
                        str(report_data.get("generated_at", "")),
                        str(report_data.get("filename", "submitted_code.py")),
                        str(report_data.get("language", "Python")),
                        int(report_data.get("overall_score", 0)),
                        str(report_data.get("overall_grade", "N/A")),
                        int(metrics.get("total_errors", 0)),
                        int(metrics.get("total_quality_issues", 0)),
                        int(metrics.get("total_security_issues", 0)),
                        int(metrics.get("total_test_cases", 0)),
                        str(report_data.get("ai_mode", "Offline")),
                        json.dumps(compact_summary),
                    ),
                )
                conn.commit()
            return True
        except sqlite3.Error:
            return False

    def get_recent_reviews(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch most recent reviews ordered newest first."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT report_id, created_at, filename, language,
                           overall_score, overall_grade, errors_count,
                           quality_count, security_count, test_cases_count,
                           ai_mode, summary_json
                    FROM reviews
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            results: List[Dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["summary"] = json.loads(item.pop("summary_json", "{}"))
                except json.JSONDecodeError:
                    item["summary"] = {}
                results.append(item)
            return results
        except sqlite3.Error:
            return []

    def clear_history(self) -> bool:
        """Delete all saved review history records."""
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM reviews")
                conn.commit()
            return True
        except sqlite3.Error:
            return False
