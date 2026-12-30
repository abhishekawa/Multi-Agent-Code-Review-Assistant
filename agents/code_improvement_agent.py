"""Agent 4: Code Improvement Agent.

Generates an improved version of the submitted Python code preserving original
intent, identifies security risks, explains every change in simple English,
and provides a unified diff. Uses Gemini/Groq AI when available and clearly
reports when falling back to local automated rules.
"""

from __future__ import annotations

import difflib
import json
import time
from typing import Any, Dict, List, Optional

from utils.ai_client import AIClient
from utils.code_analyzer import apply_local_safe_improvements

IMPROVEMENT_SYSTEM_PROMPT = """You are the Code Improvement Agent in a Multi-Agent Code Review system.
Analyze and rewrite the submitted Python code to:
1. Fix detected syntax, runtime, and logical errors.
2. Improve readability, naming, modularity, and PEP 8 compliance.
3. Mitigate security vulnerabilities and clearly list any potential security risks found.
4. STRICTLY preserve the program's original intended functionality.
Keep the code clean, beginner-friendly, and well-documented with docstrings.
Return strictly valid JSON with schema:
{
  "improved_code": "Full improved Python source code as a string.",
  "changes_explained": ["Clear explanation of change 1", "Clear explanation of change 2"],
  "security_notes": ["Potential security issue noticed or mitigation applied"],
  "preserved_behavior_note": "One sentence confirming how intended functionality is preserved."
}"""


def _build_unified_diff(original: str, improved: str, filename: str) -> str:
    diff_lines = difflib.unified_diff(
        original.splitlines(keepends=True),
        improved.splitlines(keepends=True),
        fromfile=f"original/{filename}",
        tofile=f"improved/{filename}",
    )
    return "".join(diff_lines)


def _operating_mode_label(provider: str, ai_used: bool, ai_attempted: bool, ai_error_type: str = "") -> str:
    short_label = "Gemini" if provider == "gemini" else ("Groq" if provider == "groq" else "AI")
    if ai_used:
        return f"{short_label} AI Active"
    if ai_attempted:
        if ai_error_type in ("service_unavailable", "rate_limit", "server_error", "timeout", "network_error"):
            return f"{short_label} Temporarily Unavailable"
        if ai_error_type in ("invalid_api_key", "invalid_argument", "model_error", "missing_dependency"):
            return f"{short_label} API Configuration Error"
        return "Local Automated Rules (Fallback)"
    return "Offline Static Analysis"


class CodeImprovementAgent:
    """Produces improved Python code and explains recommended modifications."""

    name = "Code Improvement Agent"
    role = "Refactoring & Automated Code Fixes"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(
        self,
        submission: Dict[str, Any],
        error_result: Dict[str, Any],
        quality_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        if not submission or not submission.get("valid"):
            return {
                "agent": self.name,
                "role": self.role,
                "status": "Skipped",
                "original_code": "",
                "improved_code": "",
                "changes_explained": [],
                "security_notes": [],
                "diff": "",
                "improvement_source": "None",
                "operating_mode": "Offline Static Analysis",
                "ai_attempted": False,
                "ai_used": False,
                "ai_provider": "none",
                "ai_model": "",
                "ai_error_type": "",
                "ai_warning": "",
                "duration_ms": 0.0,
                "summary": "Skipped because submission validation failed.",
            }

        original_code = submission.get("code", "")
        filename = submission.get("filename", "submitted_code.py")
        errors = error_result.get("errors", [])
        quality_issues = quality_result.get("quality_issues", [])
        security_issues = quality_result.get("security_issues", [])

        improved_code = ""
        changes: List[str] = []
        security_notes: List[str] = []
        preserved_note = ""
        improvement_source = "Local Automated Rules (Offline Mode)"
        ai_attempted = False
        ai_used = False
        ai_provider = "none"
        ai_model = ""
        ai_error_type = ""
        ai_warning = ""

        if self.ai_client.is_available():
            ai_attempted = True
            status_info = self.ai_client.get_status()
            if isinstance(status_info, dict):
                ai_provider = str(status_info.get("provider_id") or "none")
                ai_model = str(status_info.get("model") or "")

            user_prompt = (
                f"Detected Errors:\n{json.dumps(errors[:15], indent=2)}\n\n"
                f"Detected Quality Issues:\n{json.dumps(quality_issues[:20], indent=2)}\n\n"
                f"Detected Security Issues:\n{json.dumps(security_issues[:15], indent=2)}\n\n"
                f"Original Python Code:\n```python\n{original_code[:10000]}\n```"
            )
            resp = self.ai_client.generate_json(
                IMPROVEMENT_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["improved_code", "changes_explained"],
            )
            if resp.provider and resp.provider != "none":
                ai_provider = resp.provider
            if resp.model:
                ai_model = resp.model

            if resp.ok and resp.data:
                candidate = str(resp.data.get("improved_code") or "").strip()
                if candidate:
                    improved_code = candidate + ("\n" if not candidate.endswith("\n") else "")
                    changes = [
                        str(c).strip()
                        for c in (resp.data.get("changes_explained") or [])
                        if str(c).strip()
                    ]
                    security_notes = [
                        str(n).strip()
                        for n in (resp.data.get("security_notes") or [])
                        if str(n).strip()
                    ]
                    preserved_note = str(resp.data.get("preserved_behavior_note") or "").strip()
                    if not preserved_note:
                        preserved_note = "AI refactoring requested while preserving original program intent."
                    provider_label = "Gemini AI" if resp.provider == "gemini" else f"{resp.provider.title()} AI"
                    improvement_source = f"{provider_label} ({resp.model})"
                    ai_used = True
                else:
                    ai_error_type = "invalid_response"
                    ai_warning = (
                        f"{ai_provider.title()} returned valid JSON, but the 'improved_code' field was empty. "
                        "Falling back to local automated rules."
                    )
            elif resp.error_type != "not_configured":
                ai_error_type = resp.error_type
                ai_warning = resp.error
            else:
                ai_attempted = False

        # Fallback: conservative local PEP 8 & safety cleanups (never disguised as AI output)
        if not improved_code:
            improved_code, local_changes = apply_local_safe_improvements(original_code)
            changes = list(local_changes)
            if not changes:
                changes.append("No automatic formatting or safe syntax cleanups were required.")

            if ai_attempted:
                provider_label = "Gemini" if ai_provider == "gemini" else ai_provider.title()
                improvement_source = "Local Automated Rules (Fallback)"
                if ai_error_type in ("service_unavailable", "rate_limit", "server_error", "timeout", "network_error"):
                    preserved_note = (
                        f"{provider_label} is temporarily unavailable right now. "
                        "Local Automated Rules were applied as a safe fallback; your code analysis completed normally."
                    )
                elif ai_error_type in ("invalid_api_key", "invalid_argument", "model_error", "missing_dependency"):
                    preserved_note = (
                        f"{provider_label} could not be reached due to an API configuration error. "
                        "Local Automated Rules were applied as a safe fallback."
                    )
                else:
                    preserved_note = (
                        f"{provider_label} did not return a usable improvement. "
                        "Local Automated Rules were applied as a safe fallback."
                    )
            else:
                improvement_source = "Local Automated Rules (Fallback)"
                if errors or security_issues:
                    changes.append(
                        "Configure GEMINI_API_KEY or GROQ_API_KEY in .env or Streamlit Secrets to enable "
                        "AI-rewritten logic and security fixes. Review the Error Detection and Security tabs for manual fixes."
                    )
                preserved_note = (
                    "Only conservative, behavior-preserving style/safety cleanups were applied locally."
                )

            if security_issues and not security_notes:
                security_notes = [
                    f"Line {s.get('line', '?')}: {s.get('issue', 'Security issue')} — {s.get('mitigation', '')}".strip()
                    for s in security_issues[:8]
                ]

        operating_mode = _operating_mode_label(ai_provider, ai_used, ai_attempted, ai_error_type)
        diff_text = _build_unified_diff(original_code, improved_code, filename)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "original_code": original_code,
            "improved_code": improved_code,
            "changes_explained": changes,
            "security_notes": security_notes,
            "preserved_behavior_note": preserved_note,
            "diff": diff_text,
            "has_changes": original_code != improved_code,
            "improvement_source": improvement_source,
            "operating_mode": operating_mode,
            "ai_attempted": ai_attempted,
            "ai_used": ai_used,
            "ai_provider": ai_provider,
            "ai_model": ai_model,
            "ai_error_type": ai_error_type,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": (
                f"Generated improved code with {len(changes)} explained item(s) via {improvement_source}."
            ),
        }
