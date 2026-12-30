"""Agent 3: Code Quality Agent (including Security Analysis via Bandit).

Performs naming, indentation, readability, duplicate code detection, Pylint,
Flake8, and Bandit security scanning, optionally enriched with AI guidance.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from utils.ai_client import AIClient
from utils.code_analyzer import (
    check_quality_ast,
    run_bandit,
    run_flake8,
    run_pylint,
)

QUALITY_SYSTEM_PROMPT = """You are the Code Quality & Security Agent in a Multi-Agent Code Review system.
Evaluate Python code for naming conventions, readability, maintainability, modularity,
duplicate code, PEP 8 violations, and security vulnerabilities.
Provide beginner-friendly, actionable recommendations.
Return strictly valid JSON with schema:
{
  "quality_summary": "Short overall readability and maintainability assessment.",
  "recommendations": ["Actionable recommendation 1", "Actionable recommendation 2"],
  "additional_quality_issues": [
    {
      "category": "Naming | Readability | Duplicate Code | Style | Maintainability",
      "severity": "High | Medium | Low",
      "line": 1,
      "description": "Clear issue description.",
      "recommendation": "How to improve."
    }
  ],
  "additional_security_issues": [
    {
      "issue": "Vulnerability name",
      "severity": "Critical | High | Medium | Low",
      "line": 1,
      "explanation": "Why this is risky.",
      "mitigation": "How to fix securely."
    }
  ]
}"""


def _compute_score(issues: List[Dict[str, Any]], weights: Dict[str, int]) -> int:
    penalty = sum(weights.get(str(item.get("severity", "Low")), 2) for item in issues)
    return max(0, min(100, 100 - penalty))


class CodeQualityAgent:
    """Runs AST quality checks, Pylint, Flake8, Bandit, and AI quality analysis."""

    name = "Code Quality Agent"
    role = "Quality, Standards & Security Analysis"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(self, submission: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        if not submission or not submission.get("valid"):
            return {
                "agent": self.name,
                "role": self.role,
                "status": "Skipped",
                "quality_issues": [],
                "security_issues": [],
                "recommendations": [],
                "quality_score": 0,
                "security_score": 0,
                "tool_status": {},
                "ai_used": False,
                "ai_warning": "",
                "duration_ms": 0.0,
                "summary": "Skipped because submission validation failed.",
            }

        code = submission.get("code", "")

        ast_issues = check_quality_ast(code)
        flake8_res = run_flake8(code)
        pylint_res = run_pylint(code)
        bandit_res = run_bandit(code)

        quality_issues: List[Dict[str, Any]] = []
        seen_q: Set[Tuple[int, str, str]] = set()
        for src_list in (ast_issues, flake8_res.get("issues", []), pylint_res.get("issues", [])):
            for item in src_list:
                key = (
                    int(item.get("line") or 0),
                    str(item.get("code") or ""),
                    str(item.get("description") or "")[:40].lower(),
                )
                if key not in seen_q:
                    seen_q.add(key)
                    quality_issues.append(item)

        security_issues: List[Dict[str, Any]] = list(bandit_res.get("issues", []))
        recommendations: List[str] = []

        ai_used = False
        ai_warning = ""
        quality_summary = ""

        if self.ai_client.is_available():
            numbered_code = "\n".join(
                f"{idx}: {line}" for idx, line in enumerate(code.splitlines(), start=1)
            )
            user_prompt = (
                f"Static quality issues found (sample): {json.dumps(quality_issues[:20])}\n"
                f"Security issues found: {json.dumps(security_issues[:15])}\n\n"
                f"Line-numbered Python code:\n```python\n{numbered_code[:10000]}\n```"
            )
            resp = self.ai_client.generate_json(
                QUALITY_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["quality_summary", "recommendations"],
            )
            if resp.ok and resp.data:
                ai_used = True
                quality_summary = str(resp.data.get("quality_summary") or "").strip()
                for rec in resp.data.get("recommendations") or []:
                    if isinstance(rec, str) and rec.strip():
                        recommendations.append(rec.strip())

                for item in resp.data.get("additional_quality_issues") or []:
                    if not isinstance(item, dict):
                        continue
                    try:
                        line_int = max(int(item.get("line") or 1), 1)
                    except (TypeError, ValueError):
                        line_int = 1
                    desc = str(item.get("description") or "").strip()
                    key = (line_int, "AI-QUAL", desc[:40].lower())
                    if desc and key not in seen_q:
                        seen_q.add(key)
                        quality_issues.append(
                            {
                                "category": str(item.get("category") or "Readability").strip(),
                                "severity": str(item.get("severity") or "Low").strip().title(),
                                "line": line_int,
                                "code": "AI-QUAL",
                                "description": desc,
                                "recommendation": str(item.get("recommendation") or "").strip(),
                                "source": f"AI ({resp.provider.title()})",
                            }
                        )

                existing_sec = {(int(s.get("line") or 0), str(s.get("issue") or "")[:30].lower()) for s in security_issues}
                for sec in resp.data.get("additional_security_issues") or []:
                    if not isinstance(sec, dict):
                        continue
                    try:
                        line_int = max(int(sec.get("line") or 1), 1)
                    except (TypeError, ValueError):
                        line_int = 1
                    issue_name = str(sec.get("issue") or "").strip()
                    skey = (line_int, issue_name[:30].lower())
                    if issue_name and skey not in existing_sec:
                        existing_sec.add(skey)
                        security_issues.append(
                            {
                                "issue": issue_name,
                                "severity": str(sec.get("severity") or "Medium").strip().title(),
                                "line": line_int,
                                "code": "AI-SEC",
                                "explanation": str(sec.get("explanation") or "").strip(),
                                "mitigation": str(sec.get("mitigation") or "").strip(),
                                "code_snippet": "",
                                "source": f"AI ({resp.provider.title()})",
                            }
                        )
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        # Build helpful default recommendations from detected categories if none provided
        if not recommendations:
            categories = {item.get("category", "") for item in quality_issues}
            if "Naming" in categories:
                recommendations.append("Follow PEP 8 naming conventions: snake_case for functions/variables and PascalCase for classes.")
            if "Documentation" in categories:
                recommendations.append("Add concise docstrings to functions and classes to improve maintainability.")
            if "Indentation" in categories:
                recommendations.append("Use consistent 4-space indentation instead of tabs throughout the file.")
            if "Duplicate Code" in categories:
                recommendations.append("Extract duplicated logic into reusable helper functions.")
            if "Readability" in categories:
                recommendations.append("Break long lines or deeply nested blocks into simpler, readable statements.")
            if security_issues:
                recommendations.append("Address high/critical security vulnerabilities before deploying or sharing this code.")
            if not recommendations:
                recommendations.append("Code adheres well to standard Python style and basic security checks.")

        sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        quality_issues.sort(key=lambda i: (sev_rank.get(i.get("severity", "Low"), 4), i.get("line", 0)))
        security_issues.sort(key=lambda i: (sev_rank.get(i.get("severity", "Low"), 4), i.get("line", 0)))

        quality_score = _compute_score(quality_issues, {"Critical": 15, "High": 10, "Medium": 5, "Low": 2})
        security_score = _compute_score(security_issues, {"Critical": 30, "High": 20, "Medium": 10, "Low": 4})

        if not quality_summary:
            quality_summary = (
                f"Found {len(quality_issues)} quality finding(s) and {len(security_issues)} security finding(s) "
                f"using AST checks, Pylint, Flake8, and Bandit."
            )

        tool_status = {
            "flake8": "OK" if flake8_res.get("available") and not flake8_res.get("error") else (flake8_res.get("error") or "Unavailable"),
            "pylint": "OK" if pylint_res.get("available") and not pylint_res.get("error") else (pylint_res.get("error") or "Unavailable"),
            "bandit": "OK" if bandit_res.get("available") and not bandit_res.get("error") else (bandit_res.get("error") or "Unavailable"),
        }

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "quality_issues": quality_issues,
            "security_issues": security_issues,
            "recommendations": recommendations,
            "quality_summary": quality_summary,
            "quality_score": quality_score,
            "security_score": security_score,
            "tool_status": tool_status,
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": (
                f"Quality score {quality_score}/100 ({len(quality_issues)} findings); "
                f"Security score {security_score}/100 ({len(security_issues)} findings)."
            ),
        }
