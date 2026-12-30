"""Multi-Agent Code Review Assistant — Streamlit SaaS Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

import streamlit as st

from agents import (
    CodeErrorDetectionAgent,
    CodeImprovementAgent,
    CodeQualityAgent,
    CodeSubmissionAgent,
    ReportGenerationAgent,
    TestCaseGenerationAgent,
)
from database.db_manager import DBManager
from utils.ai_client import AIClient
from utils.file_handler import (
    SUPPORTED_LANGUAGES,
    decode_uploaded_bytes,
    list_sample_codes,
    load_sample_code,
    sanitize_filename,
)

st.set_page_config(
    page_title="Multi-Agent Code Review Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Home Dashboard",
    "Code Submission",
    "Agent Execution",
    "Error Detection",
    "Code Quality",
    "Security Analysis",
    "Code Improvement",
    "Test Cases",
    "Final Report",
]

AGENT_CATALOG = [
    ("1. Code Submission Agent", "Validates code, detects language, and extracts AST metadata."),
    ("2. Code Error Detection Agent", "Finds syntax, undefined variable, and logical bugs (AST + AI)."),
    ("3. Code Quality Agent", "Checks PEP 8, naming, duplicates, Pylint, Flake8 & Bandit security."),
    ("4. Code Improvement Agent", "Refactors code while preserving intent and explains changes."),
    ("5. Test Case Generation Agent", "Creates normal, boundary & invalid tests in Safe Mode."),
    ("6. Report Generation Agent", "Consolidates findings into TXT & PDF downloadable reports."),
]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .hero-card {
            background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #6366F1 100%);
            color: #FFFFFF;
            padding: 1.6rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.18);
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-card p {
            margin: 0;
            font-size: 0.98rem;
            color: #E0E7FF;
            line-height: 1.5;
        }
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .metric-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.2rem;
        }
        .agent-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #4F46E5;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .agent-card.completed { border-left-color: #16A34A; }
        .agent-card.failed { border-left-color: #DC2626; }
        .agent-card.skipped { border-left-color: #94A3B8; }
        .agent-card.running { border-left-color: #2563EB; }
        .badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            vertical-align: middle;
        }
        .badge-critical { background: #FEE2E2; color: #991B1B; }
        .badge-high { background: #FFEDD5; color: #9A3412; }
        .badge-medium { background: #FEF3C7; color: #92400E; }
        .badge-low { background: #DBEAFE; color: #1E40AF; }
        .badge-ok { background: #DCFCE7; color: #166534; }
        .badge-fail { background: #FEE2E2; color: #991B1B; }
        .badge-skip { background: #E2E8F0; color: #475569; }
        .badge-neutral { background: #EEF2FF; color: #3730A3; }
        .finding-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .finding-title {
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.25rem;
            font-size: 0.94rem;
        }
        .finding-body {
            color: #334155;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .sidebar-status {
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.7rem 0.8rem;
            font-size: 0.82rem;
            color: #334155;
            margin-top: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _severity_badge(severity: str) -> str:
    sev = (severity or "Low").strip().title()
    cls = {
        "Critical": "badge-critical",
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(sev, "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(sev)}</span>'


def _status_badge(status: str) -> str:
    st_val = (status or "Pending").strip()
    cls = {
        "Completed": "badge-ok",
        "Failed": "badge-fail",
        "Skipped": "badge-skip",
        "Running": "badge-low",
        "Pending": "badge-neutral",
    }.get(st_val, "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(st_val)}</span>'


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "active_page": "Home Dashboard",
        "code_input": "",
        "filename_input": "submitted_code.py",
        "selected_language": "Auto-detect",
        "review_results": None,
        "agent_log": [],
        "last_ai_status": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _effective_ai_status(live_status: Dict[str, Any], last_status: Dict[str, Any] | None) -> Dict[str, Any]:
    """Use last verified/errored runtime status when credentials have not changed."""
    if (
        isinstance(last_status, dict)
        and last_status.get("provider_id") == live_status.get("provider_id")
        and last_status.get("model") == live_status.get("model")
        and last_status.get("credential_source") == live_status.get("credential_source")
        and (last_status.get("calls_attempted") or 0) > 0
    ):
        return last_status
    return live_status


def _ai_mode_indicator(ai_status: Dict[str, Any]) -> tuple[str, str]:
    """Return (emoji, short_mode_label) reflecting real runtime verification."""
    mode = str(ai_status.get("operating_mode") or "Offline Static Analysis")
    if "Active" in mode:
        return "🟢", mode
    if "Temporarily Unavailable" in mode:
        return "🟠", mode
    if "Configuration Error" in mode or "Error" in mode:
        return "🔴", mode
    return "🟡", mode


def _clear_submission() -> None:
    st.session_state["code_input"] = ""
    st.session_state["filename_input"] = "submitted_code.py"
    st.session_state["selected_language"] = "Auto-detect"
    st.session_state["review_results"] = None
    st.session_state["agent_log"] = []


def _load_sample_callback(sample_filename: str) -> None:
    content, err = load_sample_code(sample_filename)
    if not err:
        st.session_state["code_input"] = content
        st.session_state["filename_input"] = sample_filename
        st.session_state["selected_language"] = "Python"


def _run_review_pipeline(
    code: str,
    filename: str,
    selected_language: str,
    ai_client: AIClient,
    db: DBManager,
) -> Dict[str, Any]:
    """Execute all 6 agents sequentially with real status tracking."""
    progress_bar = st.progress(0.0, text="Initializing Multi-Agent pipeline...")
    retry_notice = st.empty()
    status_container = st.container()
    status_slots = [status_container.empty() for _ in range(6)]

    # Attach live retry feedback & gentle pacing for sequential agent API calls.
    ai_client.min_call_interval_seconds = 0.5

    def _show_retry(next_attempt: int, max_attempts: int, wait_s: float, _err_type: str, msg: str) -> None:
        retry_notice.info(f"⏳ {msg}")

    ai_client.on_retry = _show_retry

    agent_log: List[Dict[str, Any]] = [
        {"name": name, "role": role, "status": "Pending", "duration_ms": 0.0, "summary": "Waiting..."}
        for name, role in AGENT_CATALOG
    ]

    def paint_slot(idx: int) -> None:
        item = agent_log[idx]
        css_cls = item["status"].lower()
        status_slots[idx].markdown(
            f"""
            <div class="agent-card {css_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                    <strong>{html.escape(item['name'])}</strong>
                    <span>{_status_badge(item['status'])}</span>
                </div>
                <div style="font-size:0.83rem;color:#475569;margin-top:4px;">
                    {html.escape(item['summary'])}
                    {" &middot; <code>" + str(item['duration_ms']) + " ms</code>" if item['duration_ms'] else ""}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for i in range(6):
        paint_slot(i)

    # Agent 1: Submission
    agent_log[0]["status"] = "Running"
    agent_log[0]["summary"] = "Validating code and detecting programming language..."
    paint_slot(0)
    progress_bar.progress(0.08, text="Running Agent 1: Code Submission Agent...")

    submission_res = CodeSubmissionAgent(ai_client).run(
        code=code,
        selected_language=selected_language,
        filename=filename,
    )
    agent_log[0].update(
        status=submission_res["status"],
        duration_ms=submission_res["duration_ms"],
        summary=submission_res["summary"],
    )
    paint_slot(0)
    progress_bar.progress(0.18, text="Agent 1 finished.")

    # Stop downstream agents honestly if submission validation failed
    if not submission_res.get("valid"):
        for idx in range(1, 6):
            agent_log[idx]["status"] = "Skipped"
            agent_log[idx]["summary"] = "Skipped because Agent 1 validation failed."
            paint_slot(idx)
        progress_bar.progress(1.0, text="Review stopped: submission validation failed.")
        return {
            "submission": submission_res,
            "errors": None,
            "quality": None,
            "improvement": None,
            "tests": None,
            "report": None,
            "agent_log": agent_log,
            "ai_status": ai_client.get_status(),
            "saved_to_db": False,
        }

    # Agent 2: Error Detection
    agent_log[1]["status"] = "Running"
    agent_log[1]["summary"] = "Checking AST syntax, undefined names, and logical mistakes..."
    paint_slot(1)
    progress_bar.progress(0.28, text="Running Agent 2: Code Error Detection Agent...")
    try:
        error_res = CodeErrorDetectionAgent(ai_client).run(submission_res)
    except Exception as exc:
        error_res = {
            "agent": "Code Error Detection Agent",
            "status": "Failed",
            "syntax_valid": False,
            "errors": [],
            "duration_ms": 0.0,
            "summary": f"Agent failed unexpectedly: {exc}",
            "ai_warning": str(exc),
        }
    agent_log[1].update(
        status=error_res["status"],
        duration_ms=error_res.get("duration_ms", 0.0),
        summary=error_res.get("summary", ""),
    )
    paint_slot(1)

    # Agent 3: Code Quality & Security
    agent_log[2]["status"] = "Running"
    agent_log[2]["summary"] = "Running AST quality checks, Flake8, Pylint, and Bandit..."
    paint_slot(2)
    progress_bar.progress(0.46, text="Running Agent 3: Code Quality & Security Agent...")
    try:
        quality_res = CodeQualityAgent(ai_client).run(submission_res)
    except Exception as exc:
        quality_res = {
            "agent": "Code Quality Agent",
            "status": "Failed",
            "quality_issues": [],
            "security_issues": [],
            "recommendations": [],
            "quality_score": 0,
            "security_score": 0,
            "tool_status": {},
            "duration_ms": 0.0,
            "summary": f"Agent failed unexpectedly: {exc}",
            "ai_warning": str(exc),
        }
    agent_log[2].update(
        status=quality_res["status"],
        duration_ms=quality_res.get("duration_ms", 0.0),
        summary=quality_res.get("summary", ""),
    )
    paint_slot(2)

    # Agent 4: Code Improvement
    agent_log[3]["status"] = "Running"
    agent_log[3]["summary"] = "Generating improved code and change explanations..."
    paint_slot(3)
    progress_bar.progress(0.64, text="Running Agent 4: Code Improvement Agent...")
    try:
        improvement_res = CodeImprovementAgent(ai_client).run(
            submission_res, error_res, quality_res
        )
    except Exception as exc:
        improvement_res = {
            "agent": "Code Improvement Agent",
            "status": "Failed",
            "original_code": code,
            "improved_code": code,
            "changes_explained": [],
            "diff": "",
            "improvement_source": "Error",
            "duration_ms": 0.0,
            "summary": f"Agent failed unexpectedly: {exc}",
            "ai_warning": str(exc),
        }
    agent_log[3].update(
        status=improvement_res["status"],
        duration_ms=improvement_res.get("duration_ms", 0.0),
        summary=improvement_res.get("summary", ""),
    )
    paint_slot(3)

    # Agent 5: Test Case Generation
    agent_log[4]["status"] = "Running"
    agent_log[4]["summary"] = "Creating normal, boundary & invalid test cases (Safe Mode)..."
    paint_slot(4)
    progress_bar.progress(0.80, text="Running Agent 5: Test Case Generation Agent...")
    try:
        test_res = TestCaseGenerationAgent(ai_client).run(
            submission_res, error_res, improvement_res
        )
    except Exception as exc:
        test_res = {
            "agent": "Test Case Generation Agent",
            "status": "Failed",
            "test_cases": [],
            "pytest_code": "",
            "execution_note": "Test generation failed.",
            "duration_ms": 0.0,
            "summary": f"Agent failed unexpectedly: {exc}",
            "ai_warning": str(exc),
        }
    agent_log[4].update(
        status=test_res["status"],
        duration_ms=test_res.get("duration_ms", 0.0),
        summary=test_res.get("summary", ""),
    )
    paint_slot(4)

    # Agent 6: Report Generation
    agent_log[5]["status"] = "Running"
    agent_log[5]["summary"] = "Consolidating findings into PDF & TXT reports..."
    paint_slot(5)
    progress_bar.progress(0.92, text="Running Agent 6: Report Generation Agent...")
    ai_status = ai_client.get_status()
    try:
        report_res = ReportGenerationAgent(ai_client).run(
            submission_res,
            error_res,
            quality_res,
            improvement_res,
            test_res,
            ai_status=ai_status,
        )
    except Exception as exc:
        report_res = {
            "agent": "Report Generation Agent",
            "status": "Failed",
            "report_data": {},
            "txt_content": "",
            "pdf_bytes": b"",
            "duration_ms": 0.0,
            "summary": f"Agent failed unexpectedly: {exc}",
            "ai_warning": str(exc),
        }
    # Refresh after Agent 6 completes so counts include Agent 6's API call too.
    ai_status = ai_client.get_status()
    if isinstance(report_res.get("report_data"), dict):
        any_ai_used = any(
            isinstance(part, dict) and part.get("ai_used")
            for part in (submission_res, error_res, quality_res, improvement_res, test_res, report_res)
        )
        if any_ai_used and ai_status.get("provider_id") == "gemini":
            report_res["report_data"]["ai_mode"] = f"Gemini AI Active ({ai_status.get('model', '')})"
        elif any_ai_used and ai_status.get("provider_id") == "groq":
            report_res["report_data"]["ai_mode"] = f"Groq AI Active ({ai_status.get('model', '')})"
        elif (ai_status.get("calls_failed") or 0) > 0 and ai_status.get("configured"):
            report_res["report_data"]["ai_mode"] = str(
                ai_status.get("operating_mode") or "Local Automated Rules (Fallback)"
            )
    agent_log[5].update(
        status=report_res["status"],
        duration_ms=report_res.get("duration_ms", 0.0),
        summary=report_res.get("summary", ""),
    )
    paint_slot(5)
    retry_notice.empty()
    progress_bar.progress(1.0, text="All 6 agents finished execution.")

    saved = False
    if report_res.get("status") == "Completed" and report_res.get("report_data"):
        saved = db.save_review(report_res["report_data"])

    st.session_state["last_ai_status"] = ai_status

    return {
        "submission": submission_res,
        "errors": error_res,
        "quality": quality_res,
        "improvement": improvement_res,
        "tests": test_res,
        "report": report_res,
        "agent_log": agent_log,
        "ai_status": ai_status,
        "saved_to_db": saved,
    }


def _render_no_results_notice(section_name: str) -> None:
    st.info(
        f"No review data available for **{section_name}** yet. "
        "Go to **Code Submission** in the sidebar, paste or upload Python code, and click **Submit for Review**."
    )


def _render_ai_warnings(results: Dict[str, Any]) -> None:
    grouped: Dict[str, List[str]] = {}
    for key in ("submission", "errors", "quality", "improvement", "tests", "report"):
        part = results.get(key)
        if isinstance(part, dict) and part.get("ai_warning"):
            msg = str(part["ai_warning"]).strip()
            agent_name = str(part.get("agent", key.title()))
            grouped.setdefault(msg, [])
            if agent_name not in grouped[msg]:
                grouped[msg].append(agent_name)

    config_warnings = (results.get("ai_status") or {}).get("config_warnings") or []
    for cw in config_warnings:
        msg = str(cw).strip()
        grouped.setdefault(msg, ["Configuration"])

    if grouped:
        op_mode = str((results.get("ai_status") or {}).get("operating_mode") or "Fallback Notice")
        with st.expander(f"AI Status & Fallback Notices — {op_mode}", expanded=True):
            for msg, agents in grouped.items():
                affected = ", ".join(agents)
                if "temporarily unavailable" in msg.lower() or "rate limit" in msg.lower():
                    st.warning(f"{msg}\n\n*Affected stages: {affected}*")
                else:
                    st.error(f"{msg}\n\n*Affected stages: {affected}*")


def _page_home(ai_status: Dict[str, Any], db: DBManager) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>Multi-Agent Code Review Assistant</h1>
            <p>
                An AI-powered collaborative review pipeline featuring six specialized Python agents
                for validation, error detection, code quality, security scanning, refactoring,
                safe test-case generation, and downloadable PDF/TXT reporting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Total Agents</div>'
            '<div class="metric-value">6</div>'
            '<div class="metric-sub">Independent review modules</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Supported Languages</div>'
            f'<div class="metric-value">{html.escape(", ".join(SUPPORTED_LANGUAGES))}</div>'
            f'<div class="metric-sub">AST, Pylint, Flake8 &amp; Bandit</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        dot, mode_label = _ai_mode_indicator(ai_status)
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">AI Engine</div>'
            f'<div class="metric-value" style="font-size:1.15rem;">{dot} {html.escape(mode_label)}</div>'
            f'<div class="metric-sub">{html.escape(ai_status.get("model", ""))}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Test Security</div>'
            '<div class="metric-value">Safe Mode</div>'
            '<div class="metric-sub">No untrusted server execution</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### How It Works")
    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        for title, desc in AGENT_CATALOG:
            st.markdown(
                f"""
                <div class="agent-card">
                    <strong>{html.escape(title)}</strong><br/>
                    <span style="font-size:0.85rem;color:#475569;">{html.escape(desc)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with right:
        st.markdown(
            """
            <div class="finding-card">
                <div class="finding-title">Quick Start Instructions</div>
                <ol style="font-size:0.9rem;color:#334155;padding-left:1.2rem;line-height:1.65;">
                    <li>Open <strong>Code Submission</strong> from the sidebar.</li>
                    <li>Paste Python code, upload a <code>.py</code> file, or load a built-in sample program.</li>
                    <li>Click <strong>Submit for Review</strong> to run all six agents sequentially.</li>
                    <li>Inspect findings across <strong>Error Detection</strong>, <strong>Code Quality</strong>, <strong>Security Analysis</strong>, <strong>Code Improvement</strong>, and <strong>Test Cases</strong>.</li>
                    <li>Download your consolidated <strong>PDF</strong> or <strong>TXT</strong> report from <strong>Final Report</strong>.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not ai_status["available"]:
            st.info(
                "**Running in Offline Static Analysis Mode.** "
                "All static tools (AST, Pylint, Flake8, Bandit, local refactoring, safe test templates, PDF/TXT export) work right now. "
                "Add a free `GEMINI_API_KEY` or `GROQ_API_KEY` in `.env` (or Streamlit Secrets) to enable LLM-powered explanations and rewrites."
            )
        elif "Temporarily Unavailable" in str(ai_status.get("operating_mode", "")):
            st.warning(
                f"**{ai_status.get('operating_mode')}**: {ai_status.get('last_error') or ai_status.get('reason')}"
            )
        elif "Error" in str(ai_status.get("operating_mode", "")):
            st.error(
                f"**{ai_status.get('operating_mode')}**: {ai_status.get('last_error') or ai_status.get('reason')}"
            )
        for cw in ai_status.get("config_warnings") or []:
            st.warning(f"**AI Config Notice:** {cw}")

        if st.button("Go to Code Submission", type="primary", width="stretch"):
            st.session_state["active_page"] = "Code Submission"
            st.rerun()

    # Recent Review History (SQLite)
    history = db.get_recent_reviews(limit=6)
    if history:
        st.markdown("### Recent Review History")
        rows = [
            {
                "Report ID": item["report_id"],
                "File": item["filename"],
                "Score": f"{item['overall_score']}/100 ({item['overall_grade']})",
                "Errors": item["errors_count"],
                "Quality": item["quality_count"],
                "Security": item["security_count"],
                "Tests": item["test_cases_count"],
                "Date": item["created_at"],
            }
            for item in history
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


def _page_submission(ai_client: AIClient, db: DBManager) -> None:
    st.markdown("## Code Submission")
    st.caption("Paste your Python source code, upload a file, or test with one of the included sample programs.")

    samples = list_sample_codes()
    if samples:
        st.markdown("**Load a sample program:**")
        scols = st.columns(len(samples))
        for col, sample in zip(scols, samples):
            with col:
                st.button(
                    sample["label"],
                    key=f"sample_{sample['filename']}",
                    on_click=_load_sample_callback,
                    args=(sample["filename"],),
                    width="stretch",
                )

    c1, c2 = st.columns([1, 1])
    with c1:
        lang_choice = st.selectbox(
            "Programming Language",
            options=["Auto-detect", "Python", "JavaScript", "Java", "C++"],
            key="selected_language",
            help="Initially Python is supported. Other selections help validate unsupported files clearly.",
        )
    with c2:
        uploaded = st.file_uploader(
            "Upload Source Code File",
            type=["py", "pyw", "txt", "js", "java", "cpp", "c"],
            help="Max 200 KB plain-text source file.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            decoded, err = decode_uploaded_bytes(raw_bytes)
            if err:
                st.error(err)
            elif decoded is not None:
                # Avoid overwriting editor if user didn't change uploaded file
                upload_token = f"{uploaded.name}:{len(raw_bytes)}"
                if st.session_state.get("_last_upload_token") != upload_token:
                    st.session_state["_last_upload_token"] = upload_token
                    st.session_state["code_input"] = decoded
                    st.session_state["filename_input"] = uploaded.name
                    st.success(f"Loaded '{uploaded.name}' ({len(decoded.splitlines())} lines).")

    st.text_input("Filename (used in reports)", key="filename_input")
    code_text = st.text_area(
        "Python Code Editor",
        key="code_input",
        height=310,
        placeholder="# Paste your Python code here...\ndef add(a, b):\n    return a + b\n",
    )

    btn1, btn2, _ = st.columns([1.2, 0.8, 2.0])
    with btn1:
        submit_clicked = st.button("Submit for Review", type="primary", width="stretch")
    with btn2:
        st.button("Clear", on_click=_clear_submission, width="stretch")

    if submit_clicked:
        st.markdown("---")
        st.markdown("### Live Multi-Agent Execution")
        results = _run_review_pipeline(
            code=code_text,
            filename=st.session_state["filename_input"],
            selected_language=lang_choice,
            ai_client=ai_client,
            db=db,
        )
        st.session_state["review_results"] = results
        st.session_state["agent_log"] = results["agent_log"]

        sub = results["submission"]
        if not sub.get("valid"):
            for err_msg in sub.get("validation_errors", []):
                st.error(err_msg)
        else:
            st.success(
                f"Review completed for **{sub['filename']}**! "
                "Explore each tab in the sidebar to inspect detailed results and download reports."
            )
            _render_ai_warnings(results)


def _page_execution(results: Dict[str, Any] | None) -> None:
    st.markdown("## Agent Execution Status")
    agent_log = (results or {}).get("agent_log") or st.session_state.get("agent_log") or []
    if not agent_log:
        _render_no_results_notice("Agent Execution")
        return

    completed = sum(1 for a in agent_log if a["status"] == "Completed")
    failed = sum(1 for a in agent_log if a["status"] == "Failed")
    skipped = sum(1 for a in agent_log if a["status"] == "Skipped")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Completed", completed)
    m2.metric("Failed", failed)
    m3.metric("Skipped", skipped)
    m4.metric("Total Agents", len(agent_log))

    st.progress(completed / max(len(agent_log), 1), text=f"{completed} of {len(agent_log)} agents completed successfully.")

    for item in agent_log:
        css_cls = item["status"].lower()
        st.markdown(
            f"""
            <div class="agent-card {css_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
                    <div>
                        <strong>{html.escape(item['name'])}</strong>
                        <span style="color:#64748B;font-size:0.82rem;"> &mdash; {html.escape(item.get('role', ''))}</span>
                    </div>
                    <div>{_status_badge(item['status'])}</div>
                </div>
                <div style="font-size:0.86rem;color:#334155;margin-top:6px;">
                    {html.escape(item.get('summary', ''))}
                    <span style="color:#64748B;"> &middot; Execution time: {item.get('duration_ms', 0)} ms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sub = (results or {}).get("submission") or {}
    if sub.get("valid"):
        with st.expander("Agent 1 Submission Metadata", expanded=False):
            st.write(f"**File:** {sub.get('filename')}")
            st.write(f"**Detected Language:** {sub.get('language')} ({sub.get('detection_reason')})")
            st.write(f"**Program Summary:** {sub.get('purpose_summary')}")
            if sub.get("warnings"):
                for w in sub["warnings"]:
                    st.warning(w)
            st.json(sub.get("metadata", {}))

    if results:
        _render_ai_warnings(results)


def _page_errors(results: Dict[str, Any] | None) -> None:
    st.markdown("## Error Detection")
    err_res = (results or {}).get("errors")
    if not err_res:
        _render_no_results_notice("Error Detection")
        return

    if err_res.get("status") != "Completed":
        st.error(err_res.get("summary", "Error Detection Agent did not complete."))
        return

    if err_res.get("ai_warning"):
        warn_fn = st.warning if "temporarily unavailable" in err_res["ai_warning"].lower() else st.error
        warn_fn(f"**AI Error Detection Fallback:** {err_res['ai_warning']}")

    errors = err_res.get("errors", [])
    c1, c2, c3 = st.columns(3)
    c1.metric("Syntax Status", "Valid" if err_res.get("syntax_valid") else "Syntax Error")
    c2.metric("Total Findings", len(errors))
    critical_high = sum(1 for e in errors if e.get("severity") in ("Critical", "High"))
    c3.metric("Critical / High", critical_high)

    st.caption(err_res.get("analysis_summary", ""))

    if not errors:
        st.success("No syntax errors, undefined variables, or obvious logical mistakes were detected.")
        return

    for err in errors:
        snippet = err.get("code_snippet")
        snippet_html = (
            f'<pre style="background:#F8FAFC;padding:6px 8px;border-radius:6px;font-size:0.8rem;margin:6px 0;">'
            f'{html.escape(snippet)}</pre>'
            if snippet
            else ""
        )
        st.markdown(
            f"""
            <div class="finding-card">
                <div class="finding-title">
                    {_severity_badge(err.get('severity', 'Medium'))}
                    &nbsp; {html.escape(err.get('type', 'Error'))}
                    <span style="color:#64748B;font-weight:400;font-size:0.84rem;">
                        &middot; Line {html.escape(str(err.get('line', '?')))}
                        &middot; Source: {html.escape(err.get('source', 'AST'))}
                    </span>
                </div>
                <div class="finding-body">
                    {html.escape(err.get('description', ''))}
                    {snippet_html}
                    <div style="margin-top:5px;color:#1E3A8A;">
                        <strong>Suggested fix:</strong> {html.escape(err.get('suggestion', ''))}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _page_quality(results: Dict[str, Any] | None) -> None:
    st.markdown("## Code Quality Analysis")
    q_res = (results or {}).get("quality")
    if not q_res:
        _render_no_results_notice("Code Quality")
        return

    if q_res.get("status") != "Completed":
        st.error(q_res.get("summary", "Code Quality Agent did not complete."))
        return

    if q_res.get("ai_warning"):
        warn_fn = st.warning if "temporarily unavailable" in q_res["ai_warning"].lower() else st.error
        warn_fn(f"**AI Code Quality Fallback:** {q_res['ai_warning']}")

    issues = q_res.get("quality_issues", [])
    c1, c2, c3 = st.columns(3)
    c1.metric("Quality Score", f"{q_res.get('quality_score', 0)}/100")
    c2.metric("Total Findings", len(issues))
    c3.metric("AI Enriched", "Yes" if q_res.get("ai_used") else "No (Static)")

    tool_status = q_res.get("tool_status", {})
    if tool_status:
        st.markdown(
            " ".join(
                f'<span class="badge {"badge-ok" if v == "OK" else "badge-skip"}">{html.escape(k.title())}: {html.escape(v)}</span>'
                for k, v in tool_status.items()
            ),
            unsafe_allow_html=True,
        )

    st.caption(q_res.get("quality_summary", ""))

    recs = q_res.get("recommendations", [])
    if recs:
        with st.expander("Key Recommendations", expanded=True):
            for rec in recs:
                st.markdown(f"- {rec}")

    if not issues:
        st.success("Great job! No PEP 8, naming, readability, or duplicate-code issues detected.")
        return

    categories = sorted({i.get("category", "General") for i in issues})
    selected_cat = st.multiselect("Filter by Category", options=categories, default=categories)
    filtered = [i for i in issues if i.get("category", "General") in selected_cat]

    rows = [
        {
            "Line": i.get("line", "?"),
            "Severity": i.get("severity", "Low"),
            "Category": i.get("category", "Quality"),
            "Code": i.get("code", ""),
            "Issue": i.get("description", ""),
            "Recommendation": i.get("recommendation", ""),
            "Source": i.get("source", ""),
        }
        for i in filtered
    ]
    st.dataframe(rows, width="stretch", hide_index=True)


def _page_security(results: Dict[str, Any] | None) -> None:
    st.markdown("## Security Analysis")
    q_res = (results or {}).get("quality")
    if not q_res:
        _render_no_results_notice("Security Analysis")
        return

    if q_res.get("status") != "Completed":
        st.error(q_res.get("summary", "Security analysis did not complete."))
        return

    sec_issues = q_res.get("security_issues", [])
    c1, c2, c3 = st.columns(3)
    c1.metric("Security Score", f"{q_res.get('security_score', 0)}/100")
    c2.metric("Issues Detected", len(sec_issues))
    high_crit = sum(1 for s in sec_issues if s.get("severity") in ("Critical", "High"))
    c3.metric("Critical / High", high_crit)

    if not sec_issues:
        st.success("No security vulnerabilities were detected by Bandit or AST security rules.")
        return

    for sec in sec_issues:
        snippet = sec.get("code_snippet")
        snippet_html = (
            f'<pre style="background:#FFF1F2;padding:6px 8px;border-radius:6px;font-size:0.8rem;margin:6px 0;">'
            f'{html.escape(snippet)}</pre>'
            if snippet
            else ""
        )
        st.markdown(
            f"""
            <div class="finding-card">
                <div class="finding-title">
                    {_severity_badge(sec.get('severity', 'Medium'))}
                    &nbsp; {html.escape(sec.get('issue', 'Security Issue'))}
                    <span style="color:#64748B;font-weight:400;font-size:0.84rem;">
                        &middot; Line {html.escape(str(sec.get('line', '?')))}
                        &middot; {html.escape(sec.get('source', 'Bandit'))}
                    </span>
                </div>
                <div class="finding-body">
                    {html.escape(sec.get('explanation', ''))}
                    {snippet_html}
                    <div style="margin-top:5px;color:#065F46;">
                        <strong>Mitigation:</strong> {html.escape(sec.get('mitigation', ''))}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _page_improvement(results: Dict[str, Any] | None) -> None:
    st.markdown("## Code Improvement")
    imp_res = (results or {}).get("improvement")
    if not imp_res:
        _render_no_results_notice("Code Improvement")
        return

    if imp_res.get("status") != "Completed":
        st.error(imp_res.get("summary", "Code Improvement Agent did not complete."))
        return

    generator_label = imp_res.get("improvement_source", "Local Automated Rules (Offline Mode)")
    op_mode = imp_res.get("operating_mode", "Offline Static Analysis")
    note_text = imp_res.get("preserved_behavior_note", "")

    if imp_res.get("ai_used"):
        st.success(f"**Operating Mode:** {op_mode}  \n**Generator:** {generator_label}  \n{note_text}")
    elif imp_res.get("ai_attempted") and "Temporarily Unavailable" in op_mode:
        st.warning(
            f"**Operating Mode:** {op_mode}  \n"
            f"**Generator:** {generator_label}  \n"
            f"**Reason:** {imp_res.get('ai_warning') or note_text}"
        )
    elif imp_res.get("ai_attempted") and imp_res.get("ai_warning"):
        st.error(
            f"**Operating Mode:** {op_mode}  \n"
            f"**Generator:** {generator_label}  \n"
            f"**Reason:** {imp_res['ai_warning']}"
        )
    else:
        st.info(f"**Operating Mode:** {op_mode}  \n**Generator:** {generator_label}  \n{note_text}")

    changes = imp_res.get("changes_explained", [])
    if changes:
        st.markdown("### Changes Explained")
        for ch in changes:
            st.markdown(f"- {ch}")

    security_notes = imp_res.get("security_notes", [])
    if security_notes:
        st.markdown("### Security Notes")
        for sn in security_notes:
            st.markdown(f"- {sn}")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("### Original Code")
        st.code(imp_res.get("original_code", ""), language="python", line_numbers=True)
    with right:
        st.markdown("### Improved Code")
        st.code(imp_res.get("improved_code", ""), language="python", line_numbers=True)

    diff_text = imp_res.get("diff", "")
    if diff_text:
        with st.expander("View Unified Diff", expanded=False):
            st.code(diff_text, language="diff")

    filename = sanitize_filename((results.get("submission") or {}).get("filename", "improved_code.py"))
    base_name = filename.rsplit(".", 1)[0]
    st.download_button(
        "Download Improved Code (.py)",
        data=imp_res.get("improved_code", ""),
        file_name=f"{base_name}_improved.py",
        mime="text/x-python",
        type="primary",
    )


def _page_tests(results: Dict[str, Any] | None) -> None:
    st.markdown("## Test Cases")
    test_res = (results or {}).get("tests")
    if not test_res:
        _render_no_results_notice("Test Cases")
        return

    if test_res.get("status") != "Completed":
        st.error(test_res.get("summary", "Test Case Generation Agent did not complete."))
        return

    if test_res.get("ai_warning"):
        warn_fn = st.warning if "temporarily unavailable" in test_res["ai_warning"].lower() else st.error
        warn_fn(f"**AI Test Generation Fallback:** {test_res['ai_warning']}")

    st.warning(test_res.get("execution_note", "Untrusted user code is never executed on the server."))

    cases = test_res.get("test_cases", [])
    normal_cnt = sum(1 for c in cases if c.get("category") == "Normal")
    boundary_cnt = sum(1 for c in cases if c.get("category") == "Boundary")
    invalid_cnt = sum(1 for c in cases if c.get("category") == "Invalid")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Test Cases", len(cases))
    c2.metric("Normal", normal_cnt)
    c3.metric("Boundary", boundary_cnt)
    c4.metric("Invalid", invalid_cnt)

    if cases:
        rows = [
            {
                "Category": tc.get("category", "Normal"),
                "Test Case": tc.get("name", ""),
                "Input": tc.get("input", ""),
                "Expected Output": tc.get("expected_output", ""),
                "Actual Output": tc.get("actual_output") or "— (Not executed)",
                "Status": tc.get("status", "Not Executed (Safe Mode)"),
            }
            for tc in cases
        ]
        st.dataframe(rows, width="stretch", hide_index=True)

    pytest_code = test_res.get("pytest_code", "")
    if pytest_code:
        with st.expander("Generated Pytest Starter File", expanded=False):
            st.code(pytest_code, language="python", line_numbers=True)
        filename = sanitize_filename((results.get("submission") or {}).get("filename", "module.py"))
        base_name = filename.rsplit(".", 1)[0]
        st.download_button(
            "Download Pytest Suite (.py)",
            data=pytest_code,
            file_name=f"test_{base_name}.py",
            mime="text/x-python",
        )


def _page_report(results: Dict[str, Any] | None) -> None:
    st.markdown("## Final Consolidated Report")
    rep_res = (results or {}).get("report")
    if not rep_res:
        _render_no_results_notice("Final Report")
        return

    if rep_res.get("status") != "Completed" or not rep_res.get("report_data"):
        st.error(rep_res.get("summary", "Report Generation Agent did not complete."))
        return

    report = rep_res["report_data"]
    metrics = report.get("metrics", {})

    st.markdown(
        f"""
        <div class="hero-card">
            <h1 style="font-size:1.5rem;">Review Report: {html.escape(report.get('filename', ''))}</h1>
            <p>
                Report ID: <strong>{html.escape(report.get('report_id', ''))}</strong> &middot;
                Generated: {html.escape(report.get('generated_at', ''))} &middot;
                Mode: {html.escape(report.get('ai_mode', ''))}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Overall Grade", f"{report.get('overall_grade', 'N/A')} ({report.get('overall_score', 0)}/100)")
    c2.metric("Errors", metrics.get("total_errors", 0))
    c3.metric("Quality Issues", metrics.get("total_quality_issues", 0))
    c4.metric("Security Issues", metrics.get("total_security_issues", 0))
    c5.metric("Test Cases", metrics.get("total_test_cases", 0))

    d1, d2, d3 = st.columns([1, 1, 2])
    base = sanitize_filename(report.get("report_id", "code_review"))
    with d1:
        st.download_button(
            "Download PDF Report",
            data=rep_res.get("pdf_bytes", b""),
            file_name=f"{base}_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download TXT Report",
            data=rep_res.get("txt_content", ""),
            file_name=f"{base}_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d3:
        if results.get("saved_to_db"):
            st.caption("Saved compact review summary to local SQLite history.")

    st.markdown("### Executive Summary")
    st.write(report.get("executive_summary", ""))

    st.markdown("### Key Recommendations")
    for rec in report.get("recommendations", []):
        st.markdown(f"- {rec}")

    st.markdown("### Agent Summary")
    st.dataframe(
        [
            {
                "Agent": a.get("name"),
                "Status": a.get("status"),
                "Duration (ms)": a.get("duration_ms"),
                "Summary": a.get("summary"),
            }
            for a in report.get("agent_statuses", [])
        ],
        width="stretch",
        hide_index=True,
    )

    with st.expander("Preview Plain-Text Report", expanded=False):
        st.text(rep_res.get("txt_content", ""))

    if results:
        _render_ai_warnings(results)


def main() -> None:
    _inject_styles()
    _init_state()

    ai_client = AIClient()
    live_ai_status = ai_client.get_status()
    ai_status = _effective_ai_status(live_ai_status, st.session_state.get("last_ai_status"))
    db = DBManager()

    with st.sidebar:
        st.markdown("## 🛡️ Code Review AI")
        st.caption("6-Agent Python Review Pipeline")
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["active_page"])
            if st.session_state["active_page"] in NAV_PAGES
            else 0,
            key="nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected_page

        dot, mode_label = _ai_mode_indicator(ai_status)
        st.markdown(
            f"""
            <div class="sidebar-status">
                <strong>{dot} {html.escape(mode_label)}</strong><br/>
                <span style="color:#64748B;">Model: {html.escape(ai_status['model'])}</span><br/>
                <span style="color:#64748B;">Source: {html.escape(ai_status.get('credential_source', 'Not Configured'))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        results = st.session_state.get("review_results")
        if results and (results.get("report") or {}).get("report_data"):
            rep = results["report"]["report_data"]
            st.markdown(
                f"""
                <div class="sidebar-status">
                    <strong>Latest Review</strong><br/>
                    {html.escape(rep.get('filename', ''))}<br/>
                    Grade: <strong>{html.escape(rep.get('overall_grade', 'N/A'))} ({rep.get('overall_score', 0)}/100)</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

    page = st.session_state["active_page"]
    results = st.session_state.get("review_results")

    if page == "Home Dashboard":
        _page_home(ai_status, db)
    elif page == "Code Submission":
        _page_submission(ai_client, db)
    elif page == "Agent Execution":
        _page_execution(results)
    elif page == "Error Detection":
        _page_errors(results)
    elif page == "Code Quality":
        _page_quality(results)
    elif page == "Security Analysis":
        _page_security(results)
    elif page == "Code Improvement":
        _page_improvement(results)
    elif page == "Test Cases":
        _page_tests(results)
    elif page == "Final Report":
        _page_report(results)


if __name__ == "__main__":
    main()
