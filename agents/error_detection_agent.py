"""Agent 2: Code Error Detection Agent.

Combines Python AST static checks with AI analysis to identify syntax errors,
undefined variables, logical mistakes, and suspicious loops or conditions.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from utils.ai_client import AIClient
from utils.code_analyzer import detect_ast_errors

ERROR_DETECTION_SYSTEM_PROMPT = """You are the Code Error Detection Agent in a Multi-Agent Code Review system.
Inspect the Python code for syntax errors, undefined variables, logical bugs, wrong conditions,
off-by-one loop mistakes, unhandled edge cases (e.g., division by zero, empty collections),
and incorrect return values. Explain each issue in simple English suitable for a college student.
Do NOT invent bugs that are not actually present in the code.
Return strictly valid JSON with schema:
{
  "summary": "Brief plain-English summary of error status.",
  "errors": [
    {
      "type": "Logic Error | Syntax Error | Undefined Variable | Runtime Risk | Loop Error | Condition Error",
      "severity": "Critical | High | Medium | Low",
      "line": 1,
      "description": "Clear simple-English explanation.",
      "suggestion": "How to fix it."
    }
  ]
}"""


def _normalize_severity(raw: Any) -> str:
    val = str(raw or "Medium").strip().title()
    return val if val in ("Critical", "High", "Medium", "Low") else "Medium"


class CodeErrorDetectionAgent:
    """Detects syntax, undefined variable, and logical errors in Python code."""

    name = "Code Error Detection Agent"
    role = "Syntax & Logic Error Detection"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(self, submission: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        if not submission or not submission.get("valid"):
            return {
                "agent": self.name,
                "role": self.role,
                "status": "Skipped",
                "syntax_valid": False,
                "errors": [],
                "ai_used": False,
                "ai_warning": "",
                "duration_ms": 0.0,
                "summary": "Skipped because submission validation failed.",
            }

        code = submission.get("code", "")
        ast_result = detect_ast_errors(code)
        combined_errors: List[Dict[str, Any]] = list(ast_result.get("errors", []))
        syntax_valid = bool(ast_result.get("syntax_valid", True))

        ai_used = False
        ai_warning = ""
        ai_summary = ""

        if self.ai_client.is_available():
            numbered_code = "\n".join(
                f"{idx}: {line}" for idx, line in enumerate(code.splitlines(), start=1)
            )
            user_prompt = (
                f"Existing AST findings:\n{json.dumps(combined_errors, indent=2)}\n\n"
                f"Line-numbered Python code:\n```python\n{numbered_code[:10000]}\n```\n"
                "Identify any additional logical errors, subtle runtime bugs, wrong loop bounds, "
                "or incorrect conditions. Avoid duplicating already-listed AST findings unless adding clearer explanation."
            )
            resp = self.ai_client.generate_json(
                ERROR_DETECTION_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["summary", "errors"],
            )
            if resp.ok and resp.data:
                ai_used = True
                ai_summary = str(resp.data.get("summary") or "").strip()
                seen: Set[Tuple[int, str]] = {
                    (int(e.get("line") or 0), str(e.get("type") or "").lower())
                    for e in combined_errors
                }
                for item in resp.data.get("errors") or []:
                    if not isinstance(item, dict):
                        continue
                    line_no = item.get("line", 1)
                    try:
                        line_int = max(int(line_no), 1)
                    except (TypeError, ValueError):
                        line_int = 1
                    err_type = str(item.get("type") or "Logic Error").strip()
                    key = (line_int, err_type.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    combined_errors.append(
                        {
                            "type": err_type,
                            "severity": _normalize_severity(item.get("severity")),
                            "line": line_int,
                            "description": str(item.get("description") or "Potential issue detected.").strip(),
                            "suggestion": str(item.get("suggestion") or "Review this line carefully.").strip(),
                            "code_snippet": "",
                            "source": f"AI ({resp.provider.title()})",
                        }
                    )
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        combined_errors.sort(key=lambda e: (sev_rank.get(e.get("severity", "Medium"), 4), e.get("line", 0)))

        if not ai_summary:
            if not syntax_valid:
                ai_summary = "A syntax error prevented full parsing. Fix the highlighted line first and re-run the review."
            elif combined_errors:
                ai_summary = f"Detected {len(combined_errors)} potential error(s) or logical issue(s) using Python AST analysis."
            else:
                ai_summary = "No syntax or obvious logical errors were detected by static AST checks."

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "syntax_valid": syntax_valid,
            "errors": combined_errors,
            "error_count": len(combined_errors),
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "analysis_summary": ai_summary,
            "duration_ms": duration_ms,
            "summary": (
                f"Found {len(combined_errors)} issue(s) ({'syntax invalid' if not syntax_valid else 'syntax valid'})."
            ),
        }
