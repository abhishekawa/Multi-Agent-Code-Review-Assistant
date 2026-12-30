"""Agent 4: Code Improvement Agent.

Generates an improved version of the submitted Python code preserving original
intent, explains every change in simple English, and provides a unified diff.
"""

from __future__ import annotations

import difflib
import json
import time
from typing import Any, Dict, List, Optional

from utils.ai_client import AIClient
from utils.code_analyzer import apply_local_safe_improvements

IMPROVEMENT_SYSTEM_PROMPT = """You are the Code Improvement Agent in a Multi-Agent Code Review system.
Rewrite the submitted Python code to fix detected errors, improve readability, follow PEP 8,
and mitigate security issues while STRICTLY preserving the program's original intended functionality.
Keep the code clean, beginner-friendly, and well-documented with docstrings.
Return strictly valid JSON with schema:
{
  "improved_code": "Full improved Python source code as a string.",
  "changes_explained": ["Clear explanation of change 1", "Clear explanation of change 2"],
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
                "diff": "",
                "improvement_source": "None",
                "ai_used": False,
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
        preserved_note = ""
        improvement_source = "Local Automated Rules"
        ai_used = False
        ai_warning = ""

        if self.ai_client.is_available():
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
            if resp.ok and resp.data:
                candidate = str(resp.data.get("improved_code") or "").strip()
                if candidate:
                    improved_code = candidate + ("\n" if not candidate.endswith("\n") else "")
                    changes = [
                        str(c).strip()
                        for c in (resp.data.get("changes_explained") or [])
                        if str(c).strip()
                    ]
                    preserved_note = str(resp.data.get("preserved_behavior_note") or "").strip()
                    improvement_source = f"AI ({resp.provider.title()} - {resp.model})"
                    ai_used = True
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        # Fallback: conservative local PEP 8 & safety cleanups
        if not improved_code:
            improved_code, local_changes = apply_local_safe_improvements(original_code)
            changes = list(local_changes)
            if not changes:
                changes.append("No automatic formatting or safe syntax cleanups were required.")
            if errors or security_issues:
                changes.append(
                    "Note: Configure GEMINI_API_KEY or GROQ_API_KEY in .env to enable AI-rewritten "
                    "logic and security fixes. Review the Error Detection and Security tabs for exact manual fixes."
                )
            preserved_note = (
                "Only conservative, behavior-preserving style/safety cleanups were applied locally."
            )

        diff_text = _build_unified_diff(original_code, improved_code, filename)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "original_code": original_code,
            "improved_code": improved_code,
            "changes_explained": changes,
            "preserved_behavior_note": preserved_note,
            "diff": diff_text,
            "has_changes": original_code != improved_code,
            "improvement_source": improvement_source,
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": (
                f"Generated improved code with {len(changes)} explained item(s) via {improvement_source}."
            ),
        }
