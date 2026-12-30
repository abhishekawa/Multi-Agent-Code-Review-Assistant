"""Agent 1: Code Submission Agent.

Accepts raw code or uploaded file content, detects programming language,
validates submission rules, extracts structural metadata, and forwards
valid code to downstream agents.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from utils.ai_client import AIClient
from utils.code_analyzer import extract_code_metadata
from utils.file_handler import (
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_LANGUAGES,
    detect_language,
    sanitize_filename,
)

SUBMISSION_SYSTEM_PROMPT = """You are the Code Submission Agent in a Multi-Agent Code Review system.
Your task is to inspect submitted source code, identify its programming language,
summarize what the program appears to do in 1-2 simple sentences, and note any submission concerns.
Return strictly valid JSON with keys:
{
  "detected_language": "Python",
  "purpose_summary": "Short plain-English summary of what the code does.",
  "complexity_level": "Beginner | Intermediate | Advanced",
  "notes": ["Optional brief submission note"]
}"""


class CodeSubmissionAgent:
    """Validates and prepares user-submitted code for multi-agent review."""

    name = "Code Submission Agent"
    role = "Input Validation & Language Detection"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(
        self,
        code: str,
        selected_language: str = "Auto-detect",
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        raw_code = code if isinstance(code, str) else ""
        clean_name = sanitize_filename(filename or "submitted_code.py", fallback="submitted_code.py")
        if "." not in clean_name and selected_language in ("Auto-detect", "Python"):
            clean_name += ".py"

        errors = []
        warnings = []

        if not raw_code.strip():
            errors.append("No source code was submitted. Please paste code or upload a file.")
        elif len(raw_code.encode("utf-8", errors="ignore")) > MAX_FILE_SIZE_BYTES:
            errors.append(
                f"Submitted code exceeds the maximum size limit of {MAX_FILE_SIZE_BYTES // 1024} KB."
            )

        detected_lang, detection_reason = detect_language(raw_code, filename=clean_name if filename else None)

        if selected_language and selected_language != "Auto-detect":
            effective_language = selected_language
            if detected_lang not in ("Unknown", selected_language) and raw_code.strip():
                warnings.append(
                    f"Selected language is {selected_language}, but code resembles {detected_lang} ({detection_reason})."
                )
        else:
            effective_language = detected_lang

        if raw_code.strip() and effective_language not in SUPPORTED_LANGUAGES:
            errors.append(
                f"Detected language '{effective_language}' is not yet supported. "
                f"Currently supported: {', '.join(SUPPORTED_LANGUAGES)}."
            )

        metadata = extract_code_metadata(raw_code) if not errors else {
            "total_lines": len(raw_code.splitlines()),
            "code_lines": 0,
            "blank_lines": 0,
            "comment_lines": 0,
            "characters": len(raw_code),
            "has_syntax_error": False,
            "syntax_error": None,
            "functions": [],
            "classes": [],
            "imports": [],
        }

        if metadata.get("has_syntax_error"):
            syn = metadata["syntax_error"] or {}
            warnings.append(
                f"Syntax issue detected on line {syn.get('line', '?')}: {syn.get('message', 'Invalid syntax')}. "
                "Downstream agents will analyze and explain it."
            )

        ai_summary = ""
        ai_complexity = ""
        ai_used = False
        ai_warning = ""

        if not errors and self.ai_client.is_available():
            user_prompt = (
                f"Filename: {clean_name}\n"
                f"Detected Language: {effective_language}\n"
                f"Source Code:\n```python\n{raw_code[:8000]}\n```"
            )
            resp = self.ai_client.generate_json(
                SUBMISSION_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["detected_language", "purpose_summary"],
            )
            if resp.ok and resp.data:
                ai_used = True
                ai_summary = str(resp.data.get("purpose_summary") or "").strip()
                ai_complexity = str(resp.data.get("complexity_level") or "").strip()
                for note in resp.data.get("notes") or []:
                    if isinstance(note, str) and note.strip():
                        warnings.append(note.strip())
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        if not ai_summary and not errors:
            fn_count = len(metadata.get("functions", []))
            cls_count = len(metadata.get("classes", []))
            lines_count = metadata.get("total_lines", 0)
            ai_summary = (
                f"Python script with {lines_count} lines, {fn_count} function(s), "
                f"and {cls_count} class(es)."
            )

        valid = len(errors) == 0
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed" if valid else "Failed",
            "valid": valid,
            "filename": clean_name,
            "language": effective_language,
            "detection_reason": detection_reason,
            "code": raw_code,
            "metadata": metadata,
            "purpose_summary": ai_summary,
            "complexity_level": ai_complexity or "Unknown",
            "validation_errors": errors,
            "warnings": warnings,
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": (
                f"Validated {effective_language} code ({metadata.get('total_lines', 0)} lines)."
                if valid
                else errors[0]
            ),
        }
