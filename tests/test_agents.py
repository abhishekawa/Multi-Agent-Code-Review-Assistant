"""Automated pytest suite verifying all six agents, analyzers, reports, and database."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from agents import (
    CodeErrorDetectionAgent,
    CodeImprovementAgent,
    CodeQualityAgent,
    CodeSubmissionAgent,
    ReportGenerationAgent,
    TestCaseGenerationAgent,
)
from database.db_manager import DBManager
from utils.ai_client import AIClient, AIResponse
from utils.file_handler import decode_uploaded_bytes, detect_language, load_sample_code


def _offline_ai() -> AIClient:
    client = AIClient()
    client.gemini_api_key = ""
    client.groq_api_key = ""
    client.provider_preference = "auto"
    return client


def test_sample_codes_exist_and_load():
    for name in ("correct_code.py", "buggy_code.py", "security_issue.py"):
        content, err = load_sample_code(name)
        assert err is None, f"Failed to load {name}: {err}"
        assert len(content.strip()) > 50


def test_file_handler_language_detection_and_validation():
    lang, _ = detect_language("def foo():\n    return 1\n", "script.py")
    assert lang == "Python"

    lang_js, _ = detect_language("console.log('hi');", "app.js")
    assert lang_js == "JavaScript"

    text, err = decode_uploaded_bytes(b"print('hello')\n")
    assert err is None and "hello" in (text or "")

    _, bin_err = decode_uploaded_bytes(b"abc\x00def")
    assert bin_err is not None


def test_submission_agent_valid_and_invalid():
    ai = _offline_ai()
    agent = CodeSubmissionAgent(ai)

    empty = agent.run("")
    assert empty["status"] == "Failed"
    assert not empty["valid"]

    unsupported = agent.run("public class Main { public static void main(String[] args) {} }", filename="Main.java")
    assert unsupported["status"] == "Failed"
    assert not unsupported["valid"]

    code, _ = load_sample_code("correct_code.py")
    valid = agent.run(code, selected_language="Auto-detect", filename="correct_code.py")
    assert valid["status"] == "Completed"
    assert valid["valid"] is True
    assert valid["language"] == "Python"
    assert len(valid["metadata"]["functions"]) >= 3


def test_full_pipeline_on_correct_code():
    ai = _offline_ai()
    code, _ = load_sample_code("correct_code.py")

    sub = CodeSubmissionAgent(ai).run(code, "Python", "correct_code.py")
    err = CodeErrorDetectionAgent(ai).run(sub)
    qual = CodeQualityAgent(ai).run(sub)
    imp = CodeImprovementAgent(ai).run(sub, err, qual)
    tests = TestCaseGenerationAgent(ai).run(sub, err, imp)
    rep = ReportGenerationAgent(ai).run(sub, err, qual, imp, tests, ai_status=ai.get_status())

    assert err["status"] == "Completed"
    assert err["syntax_valid"] is True
    assert len(err["errors"]) == 0
    assert qual["status"] == "Completed"
    assert qual["security_score"] >= 90
    assert imp["status"] == "Completed"
    assert tests["status"] == "Completed"
    assert any(tc["category"] == "Normal" for tc in tests["test_cases"])
    assert any(tc["category"] == "Boundary" for tc in tests["test_cases"])
    assert any(tc["category"] == "Invalid" for tc in tests["test_cases"])
    assert all("Not Executed" in tc["status"] for tc in tests["test_cases"])
    assert rep["status"] == "Completed"
    assert "MULTI-AGENT CODE REVIEW ASSISTANT" in rep["txt_content"]
    assert rep["pdf_bytes"].startswith(b"%PDF")
    assert rep["report_data"]["overall_score"] >= 80


def test_buggy_code_error_and_quality_detection():
    ai = _offline_ai()
    code, _ = load_sample_code("buggy_code.py")

    sub = CodeSubmissionAgent(ai).run(code, "Python", "buggy_code.py")
    err = CodeErrorDetectionAgent(ai).run(sub)
    qual = CodeQualityAgent(ai).run(sub)
    imp = CodeImprovementAgent(ai).run(sub, err, qual)

    detected_types = {item["type"] for item in err["errors"]}
    assert "Mutable Default Argument" in detected_types
    assert "Unreachable Code" in detected_types
    assert "Zero Division" in detected_types
    assert "Undefined Variable" in detected_types
    assert "Bare Except" in detected_types
    assert "Mutating Sequence During Iteration" in detected_types

    categories = {item["category"] for item in qual["quality_issues"]}
    assert "Naming" in categories
    assert "Duplicate Code" in categories

    # Local safe improvements should clean up bare except and == None
    assert "except Exception as exc:" in imp["improved_code"]
    assert "is None" in imp["improved_code"]


def test_syntax_error_handled_gracefully():
    ai = _offline_ai()
    broken = "def broken(\n    print('missing paren')\n"

    sub = CodeSubmissionAgent(ai).run(broken, "Python", "broken.py")
    err = CodeErrorDetectionAgent(ai).run(sub)
    qual = CodeQualityAgent(ai).run(sub)
    imp = CodeImprovementAgent(ai).run(sub, err, qual)
    tests = TestCaseGenerationAgent(ai).run(sub, err, imp)
    rep = ReportGenerationAgent(ai).run(sub, err, qual, imp, tests, ai_status=ai.get_status())

    assert sub["valid"] is True
    assert err["syntax_valid"] is False
    assert err["errors"][0]["severity"] == "Critical"
    assert rep["status"] == "Completed"
    assert rep["pdf_bytes"].startswith(b"%PDF")


def test_security_issue_detection():
    ai = _offline_ai()
    code, _ = load_sample_code("security_issue.py")

    sub = CodeSubmissionAgent(ai).run(code, "Python", "security_issue.py")
    qual = CodeQualityAgent(ai).run(sub)

    sec_issues = qual["security_issues"]
    assert len(sec_issues) >= 4
    joined = " ".join(s["issue"].lower() for s in sec_issues)
    assert "hardcoded" in joined or "credential" in joined or "password" in joined
    assert "sql" in joined or "b608" in joined
    assert "eval" in joined or "b307" in joined
    assert "pickle" in joined or "b301" in joined
    assert qual["security_score"] < 50


def test_mocked_ai_integration_and_json_validation():
    mock_client = MagicMock(spec=AIClient)
    mock_client.is_available.return_value = True
    mock_client.generate_json.return_value = AIResponse(
        ok=True,
        provider="gemini",
        model="gemini-2.5-flash",
        data={
            "summary": "AI verified logic.",
            "errors": [
                {
                    "type": "Logic Error",
                    "severity": "Medium",
                    "line": 2,
                    "description": "Example AI finding.",
                    "suggestion": "Adjust condition.",
                }
            ],
        },
    )

    sub = CodeSubmissionAgent(_offline_ai()).run("def greet(name):\n    return name\n", "Python", "greet.py")
    err = CodeErrorDetectionAgent(mock_client).run(sub)
    assert err["ai_used"] is True
    assert any(e["description"] == "Example AI finding." for e in err["errors"])


def test_sqlite_db_manager_persistence(tmp_path: Path):
    db = DBManager(db_path=tmp_path / "test_history.db")
    ok = db.save_review(
        {
            "report_id": "REV-TEST-001",
            "generated_at": "2026-12-30 12:00:00",
            "filename": "demo.py",
            "language": "Python",
            "overall_score": 88,
            "overall_grade": "B",
            "ai_mode": "Offline",
            "executive_summary": "Clean code.",
            "recommendations": ["Add tests."],
            "metrics": {
                "total_errors": 0,
                "total_quality_issues": 2,
                "total_security_issues": 0,
                "total_test_cases": 3,
                "quality_score": 90,
                "security_score": 100,
            },
        }
    )
    assert ok is True
    rows = db.get_recent_reviews(5)
    assert len(rows) == 1
    assert rows[0]["report_id"] == "REV-TEST-001"
    assert db.clear_history() is True
    assert db.get_recent_reviews(5) == []


def test_ai_client_parses_fenced_json_and_handles_missing_keys():
    resp = AIClient._parse_and_validate(
        '```json\n{"summary": "ok"}\n```',
        provider="gemini",
        model="gemini-2.5-flash",
        required_keys=["summary", "errors"],
    )
    assert resp.ok is True
    assert resp.data == {"summary": "ok"}
    assert len(resp.warnings) == 1

    bad = AIClient._parse_and_validate("not json at all", "gemini", "gemini-2.5-flash", None)
    assert bad.ok is False
    assert bad.error_type == "invalid_json"
