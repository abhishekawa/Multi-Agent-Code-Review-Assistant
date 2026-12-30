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


def test_load_ai_config_from_env_and_missing_key(monkeypatch, tmp_path: Path):
    from utils.ai_client import load_ai_config

    monkeypatch.setattr("utils.ai_client._get_streamlit_secrets", lambda: ({}, None))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("AI_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    cfg = load_ai_config(env_path=empty_env)
    client = AIClient(config=cfg)
    status = client.get_status()
    assert status["available"] is False
    assert status["operating_mode"] == "Offline Static Analysis"
    assert status["credential_source"] == "Not Configured"

    # Load from .env file with quotes and models/ prefix
    env_file = tmp_path / "local.env"
    env_file.write_text(
        'AI_PROVIDER="auto"\n'
        'GEMINI_API_KEY="TEST_ONLY_FAKE_ENV_KEY_123456"\n'
        'GEMINI_MODEL="models/gemini-2.5-flash"\n',
        encoding="utf-8",
    )
    cfg2 = load_ai_config(env_path=env_file)
    assert cfg2.provider_preference == "auto"
    assert cfg2.gemini_api_key == "TEST_ONLY_FAKE_ENV_KEY_123456"
    assert cfg2.gemini_key_source == "env"
    assert cfg2.gemini_model == "gemini-2.5-flash"


def test_streamlit_secrets_precedence_and_nested_sections(monkeypatch, tmp_path: Path):
    from utils.ai_client import load_ai_config

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    # Placeholder env var must NOT shadow valid Streamlit Secrets
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("AI_PROVIDER", "auto")
    monkeypatch.setattr(
        "utils.ai_client._get_streamlit_secrets",
        lambda: (
            {
                "AI_PROVIDER": "auto",
                "GEMINI_API_KEY": "  FAKE_ST_SECRET_KEY_987654  ",
                "GEMINI_MODEL": "gemini-2.5-flash",
            },
            None,
        ),
    )
    cfg = load_ai_config(env_path=empty_env)
    assert cfg.gemini_api_key == "FAKE_ST_SECRET_KEY_987654"
    assert cfg.gemini_key_source == "streamlit_secrets"
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert AIClient(config=cfg).get_status()["credential_source"] == "Streamlit Secrets"

    # Also handle nested TOML section format [gemini] api_key = "..."
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        "utils.ai_client._get_streamlit_secrets",
        lambda: ({"gemini": {"api_key": "FAKE_NESTED_KEY_555555", "model": "gemini-2.5-pro"}}, None),
    )
    cfg_nested = load_ai_config(env_path=empty_env)
    assert cfg_nested.gemini_api_key == "FAKE_NESTED_KEY_555555"
    assert cfg_nested.gemini_model == "gemini-2.5-pro"
    assert cfg_nested.gemini_key_source == "streamlit_secrets"


def test_gemini_status_never_active_without_successful_call():
    from utils.ai_client import AIConfig

    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_UNIT_TEST_KEY_111111",
        gemini_model="gemini-2.5-flash",
        gemini_key_source="streamlit_secrets",
    )
    client = AIClient(config=cfg)
    status = client.get_status()
    assert status["available"] is True
    assert status["verified"] is False
    assert status["operating_mode"] == "Gemini Configured (Unverified)"
    assert "FAKE_UNIT_TEST_KEY_111111" not in str(status)


def test_gemini_sdk_mocked_success_and_model_forwarding(monkeypatch):
    import sys
    import types as pytypes
    from utils.ai_client import AIConfig

    captured = {}

    class FakeHttpOptions:
        def __init__(self, timeout=None):
            captured["timeout_ms"] = timeout

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            return pytypes.SimpleNamespace(
                text='{"improved_code": "def add(a, b):\\n    \\"\\"\\"Add two numbers.\\"\\"\\"\\n    return a + b\\n", '
                '"changes_explained": ["Added docstring."], '
                '"security_notes": ["No security risks detected."], '
                '"preserved_behavior_note": "Addition behavior preserved."}'
            )

    class FakeClient:
        def __init__(self, *, api_key, http_options=None):
            captured["api_key_present"] = bool(api_key)
            self.models = FakeModels()

    fake_google = pytypes.ModuleType("google")
    fake_genai = pytypes.ModuleType("google.genai")
    fake_types = pytypes.ModuleType("google.genai.types")
    fake_genai.Client = FakeClient
    fake_types.HttpOptions = FakeHttpOptions
    fake_types.GenerateContentConfig = FakeGenerateContentConfig
    fake_genai.types = fake_types
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_MOCK_GEMINI_KEY_ABC123",
        gemini_model="gemini-2.5-flash",
        gemini_key_source="streamlit_secrets",
    )
    client = AIClient(timeout_seconds=30, config=cfg)
    sub = CodeSubmissionAgent(_offline_ai()).run("def add(a,b):\n return a+b\n", "Python", "add.py")
    imp = CodeImprovementAgent(client).run(sub, {"errors": []}, {"quality_issues": [], "security_issues": []})

    assert captured["api_key_present"] is True
    assert captured["model"] == "gemini-2.5-flash"
    assert captured["timeout_ms"] == 30000
    assert captured["config"]["response_mime_type"] == "application/json"

    assert imp["ai_attempted"] is True
    assert imp["ai_used"] is True
    assert imp["operating_mode"] == "Gemini AI Active"
    assert imp["improvement_source"] == "Gemini AI (gemini-2.5-flash)"
    assert "Added docstring." in imp["changes_explained"]
    assert "No security risks detected." in imp["security_notes"]
    assert client.get_status()["operating_mode"] == "Gemini AI Active"
    assert client.get_status()["verified"] is True


def test_gemini_error_classification_fallback_and_secret_redaction(monkeypatch):
    import sys
    import types as pytypes
    from utils.ai_client import AIConfig, redact_secrets

    secret = "FAKE_SECRET_DO_NOT_LEAK_XYZ999"
    cases = [
        (RuntimeError(f"401 UNAUTHENTICATED API_KEY_INVALID for key={secret}"), "invalid_api_key", "Gemini API Configuration Error", 1),
        (RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"), "rate_limit", "Gemini Temporarily Unavailable", 3),
        (RuntimeError("404 NOT_FOUND models/bad-model is not found"), "model_error", "Gemini API Configuration Error", 1),
        (RuntimeError("Connection reset by peer / network unreachable"), "network_error", "Gemini Temporarily Unavailable", 1),
    ]

    for exc, expected_type, expected_mode, expected_attempts in cases:
        call_count = {"n": 0}
        sleeps = []

        class FakeModels:
            def generate_content(self, *, model, contents, config):
                call_count["n"] += 1
                raise exc

        class FakeClient:
            def __init__(self, *, api_key, http_options=None):
                self.models = FakeModels()

        fake_google = pytypes.ModuleType("google")
        fake_genai = pytypes.ModuleType("google.genai")
        fake_types = pytypes.ModuleType("google.genai.types")
        fake_genai.Client = FakeClient
        fake_types.HttpOptions = lambda **kw: kw
        fake_types.HttpRetryOptions = lambda **kw: kw
        fake_types.GenerateContentConfig = lambda **kw: kw
        fake_genai.types = fake_types
        fake_google.genai = fake_genai

        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

        cfg = AIConfig(
            provider_preference="gemini",
            gemini_api_key=secret,
            gemini_model="gemini-3.5-flash-lite",
            gemini_key_source="env",
        )
        client = AIClient(config=cfg, sleep_fn=sleeps.append)
        sub = CodeSubmissionAgent(_offline_ai()).run("x = 1\n", "Python", "t.py")
        imp = CodeImprovementAgent(client).run(sub, {"errors": []}, {"quality_issues": [], "security_issues": []})
        rep = ReportGenerationAgent(client).run(
            sub, {"errors": []}, {"quality_issues": [], "security_issues": [], "quality_score": 90, "security_score": 100},
            imp, {"test_cases": []}, ai_status=client.get_status(),
        )

        assert call_count["n"] == expected_attempts
        assert imp["ai_attempted"] is True
        assert imp["ai_used"] is False
        assert imp["ai_error_type"] == expected_type
        assert imp["operating_mode"] == expected_mode
        assert imp["improvement_source"] == "Local Automated Rules (Fallback)"
        assert client.get_status()["operating_mode"] == expected_mode
        assert secret not in imp["ai_warning"]
        assert secret not in rep["txt_content"]
        assert secret.encode("utf-8") not in rep["pdf_bytes"]
        assert secret not in str(client.get_status())
        assert expected_mode in rep["report_data"]["ai_mode"]
        assert "Gemini AI Active" not in rep["report_data"]["ai_mode"]

    assert "AIza" not in redact_secrets("bad url ?key=AIzaSyFakeKey12345678901234567890")


def test_gemini_malformed_json_and_empty_response(monkeypatch):
    import sys
    import types as pytypes
    from utils.ai_client import AIConfig

    for fake_resp in (
        pytypes.SimpleNamespace(text="{not valid json"),
        pytypes.SimpleNamespace(
            text="",
            candidates=[pytypes.SimpleNamespace(finish_reason="SAFETY", content=None)],
            prompt_feedback=None,
        ),
    ):
        class FakeModels:
            def generate_content(self, *, model, contents, config):
                return fake_resp

        class FakeClient:
            def __init__(self, *, api_key, http_options=None):
                self.models = FakeModels()

        fake_google = pytypes.ModuleType("google")
        fake_genai = pytypes.ModuleType("google.genai")
        fake_types = pytypes.ModuleType("google.genai.types")
        fake_genai.Client = FakeClient
        fake_types.HttpOptions = lambda **kw: kw
        fake_types.GenerateContentConfig = lambda **kw: kw
        fake_genai.types = fake_types
        fake_google.genai = fake_genai

        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

        cfg = AIConfig(
            provider_preference="auto",
            gemini_api_key="FAKE_KEY_JSON_TEST_123456",
            gemini_model="gemini-2.5-flash",
            gemini_key_source="env",
        )
        client = AIClient(config=cfg)
        resp = client.generate_json("sys", "usr", required_keys=["improved_code"])
        assert resp.ok is False
        assert resp.error_type in ("invalid_json", "invalid_response")
        assert client.get_status()["operating_mode"] == "Local Automated Rules (Fallback)"


def _install_fake_gemini(monkeypatch, handler):
    import sys
    import types as pytypes

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            return handler(model=model, contents=contents, config=config)

    class FakeClient:
        def __init__(self, *, api_key, http_options=None):
            self.http_options = http_options
            self.models = FakeModels()

    fake_google = pytypes.ModuleType("google")
    fake_genai = pytypes.ModuleType("google.genai")
    fake_types = pytypes.ModuleType("google.genai.types")
    fake_genai.Client = FakeClient
    fake_types.HttpOptions = lambda **kw: kw
    fake_types.HttpRetryOptions = lambda **kw: kw
    fake_types.GenerateContentConfig = lambda **kw: kw
    fake_genai.types = fake_types
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)


def test_gemini_retry_succeeds_first_attempt(monkeypatch):
    import types as pytypes
    from utils.ai_client import AIConfig

    calls = {"n": 0}
    sleeps = []

    def handler(**_kw):
        calls["n"] += 1
        return pytypes.SimpleNamespace(text='{"summary": "ok"}')

    _install_fake_gemini(monkeypatch, handler)
    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_RETRY_KEY_111111",
        gemini_model="gemini-3.5-flash-lite",
        gemini_key_source="env",
    )
    client = AIClient(config=cfg, sleep_fn=sleeps.append)
    resp = client.generate_json("sys", "usr", required_keys=["summary"])
    assert resp.ok is True
    assert resp.attempts == 1
    assert calls["n"] == 1
    assert sleeps == []
    assert client.total_retries == 0
    assert client.get_status()["operating_mode"] == "Gemini AI Active"


def test_gemini_retry_503_once_then_succeeds(monkeypatch):
    import types as pytypes
    from utils.ai_client import AIConfig

    calls = {"n": 0}
    sleeps = []
    retry_notices = []

    def handler(**_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
        return pytypes.SimpleNamespace(text='{"summary": "recovered"}')

    _install_fake_gemini(monkeypatch, handler)
    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_RETRY_KEY_222222",
        gemini_model="gemini-3.5-flash-lite",
        gemini_key_source="streamlit_secrets",
    )
    client = AIClient(
        config=cfg,
        sleep_fn=sleeps.append,
        on_retry=lambda *args: retry_notices.append(args),
    )
    resp = client.generate_json("sys", "usr", required_keys=["summary"])
    assert resp.ok is True
    assert resp.attempts == 2
    assert calls["n"] == 2
    assert sleeps == [2.0]
    assert len(retry_notices) == 1
    assert client.total_retries == 1
    assert client.get_status()["operating_mode"] == "Gemini AI Active"


def test_gemini_retry_fails_twice_succeeds_third_attempt(monkeypatch):
    import types as pytypes
    from utils.ai_client import AIConfig

    calls = {"n": 0}
    sleeps = []
    errors = [
        RuntimeError("503 UNAVAILABLE: high demand"),
        RuntimeError("500 INTERNAL server error"),
    ]

    def handler(**_kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise errors[calls["n"] - 1]
        return pytypes.SimpleNamespace(text='{"summary": "third time"}')

    _install_fake_gemini(monkeypatch, handler)
    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_RETRY_KEY_333333",
        gemini_model="gemini-3.5-flash-lite",
        gemini_key_source="env",
    )
    client = AIClient(config=cfg, sleep_fn=sleeps.append)
    resp = client.generate_json("sys", "usr", required_keys=["summary"])
    assert resp.ok is True
    assert resp.attempts == 3
    assert calls["n"] == 3
    assert sleeps == [2.0, 4.0]
    assert client.total_retries == 2
    assert client.get_status()["operating_mode"] == "Gemini AI Active"


def test_gemini_retry_exhausted_503_falls_back_and_opens_circuit(monkeypatch):
    from utils.ai_client import AIConfig

    calls = {"n": 0}
    sleeps = []

    def handler(**_kw):
        calls["n"] += 1
        raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")

    _install_fake_gemini(monkeypatch, handler)
    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_RETRY_KEY_444444",
        gemini_model="gemini-3.5-flash-lite",
        gemini_key_source="streamlit_secrets",
    )
    client = AIClient(config=cfg, sleep_fn=sleeps.append)
    sub = CodeSubmissionAgent(_offline_ai()).run("def f(x):\n    return x\n", "Python", "f.py")
    imp = CodeImprovementAgent(client).run(sub, {"errors": []}, {"quality_issues": [], "security_issues": []})

    assert calls["n"] == 3
    assert sleeps == [2.0, 4.0]
    assert imp["ai_attempted"] is True
    assert imp["ai_used"] is False
    assert imp["operating_mode"] == "Gemini Temporarily Unavailable"
    assert imp["improvement_source"] == "Local Automated Rules (Fallback)"
    assert client.get_status()["operating_mode"] == "Gemini Temporarily Unavailable"

    # Subsequent agent call in same session short-circuits without hammering 503 again
    second = client.generate_json("sys", "usr")
    assert second.ok is False
    assert second.skipped is True
    assert calls["n"] == 3


def test_gemini_permanent_errors_do_not_retry(monkeypatch):
    from utils.ai_client import AIConfig

    for err_msg in (
        "404 NOT_FOUND: model not found",
        "400 INVALID_ARGUMENT: bad request",
        "401 UNAUTHENTICATED: invalid credentials",
        "403 PERMISSION_DENIED: access denied",
    ):
        calls = {"n": 0}
        sleeps = []

        def handler(**_kw):
            calls["n"] += 1
            raise RuntimeError(err_msg)

        _install_fake_gemini(monkeypatch, handler)
        cfg = AIConfig(
            provider_preference="auto",
            gemini_api_key="FAKE_PERM_KEY_555555",
            gemini_model="gemini-3.5-flash-lite",
            gemini_key_source="env",
        )
        client = AIClient(config=cfg, sleep_fn=sleeps.append)
        resp = client.generate_json("sys", "usr")
        assert resp.ok is False
        assert calls["n"] == 1
        assert sleeps == []
        assert client.total_retries == 0
        assert client.get_status()["operating_mode"] == "Gemini API Configuration Error"


def test_gemini_429_triggers_retries(monkeypatch):
    from utils.ai_client import AIConfig

    calls = {"n": 0}
    sleeps = []

    def handler(**_kw):
        calls["n"] += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    _install_fake_gemini(monkeypatch, handler)
    cfg = AIConfig(
        provider_preference="auto",
        gemini_api_key="FAKE_429_KEY_666666",
        gemini_model="gemini-3.5-flash-lite",
        gemini_key_source="env",
    )
    client = AIClient(config=cfg, sleep_fn=sleeps.append)
    resp = client.generate_json("sys", "usr")
    assert resp.ok is False
    assert resp.error_type == "rate_limit"
    assert calls["n"] == 3
    assert sleeps == [2.0, 4.0]
    assert client.get_status()["operating_mode"] == "Gemini Temporarily Unavailable"
