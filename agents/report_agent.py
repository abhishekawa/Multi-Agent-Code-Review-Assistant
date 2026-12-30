"""Agent 6: Report Generation Agent.

Collects findings from all agents, computes an overall review score and grade,
creates an executive summary, and builds downloadable TXT and PDF reports.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from utils.ai_client import AIClient
from utils.report_generator import build_pdf_report, build_txt_report

REPORT_SYSTEM_PROMPT = """You are the Report Generation Agent in a Multi-Agent Code Review system.
Summarize the consolidated findings from all previous agents in clear, beginner-friendly English.
Return strictly valid JSON with schema:
{
  "executive_summary": "A concise 3-4 sentence overall assessment of the code.",
  "top_priorities": ["Priority 1", "Priority 2", "Priority 3"]
}"""


def _letter_grade(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 55:
        return "D"
    return "F"


class ReportGenerationAgent:
    """Consolidates multi-agent results into structured, TXT, and PDF reports."""

    name = "Report Generation Agent"
    role = "Consolidated Reporting & Export"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(
        self,
        submission: Dict[str, Any],
        error_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        improvement_result: Dict[str, Any],
        test_result: Dict[str, Any],
        ai_status: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        report_id = f"REV-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        errors = error_result.get("errors", [])
        quality_issues = quality_result.get("quality_issues", [])
        security_issues = quality_result.get("security_issues", [])
        test_cases = test_result.get("test_cases", [])

        error_penalty = sum(
            {"Critical": 25, "High": 15, "Medium": 8, "Low": 3}.get(str(e.get("severity", "Medium")), 5)
            for e in errors
        )
        error_score = max(0, 100 - error_penalty)
        quality_score = int(quality_result.get("quality_score", 100))
        security_score = int(quality_result.get("security_score", 100))

        # Weighted overall score across correctness, quality, and security
        overall_score = round(error_score * 0.40 + quality_score * 0.30 + security_score * 0.30)
        overall_grade = _letter_grade(overall_score)

        recommendations: List[str] = []
        if errors:
            recommendations.append(
                f"Fix the {len(errors)} detected error(s)/logic issue(s) first, starting with Critical/High severity lines."
            )
        if security_issues:
            recommendations.append(
                f"Remediate {len(security_issues)} security finding(s) before sharing or deploying this code."
            )
        for rec in quality_result.get("recommendations", []):
            if rec not in recommendations:
                recommendations.append(rec)
        recommendations.append(
            "Download the generated pytest starter suite and run it locally after verifying assertions."
        )

        executive_summary = ""
        ai_used = False
        ai_warning = ""

        if self.ai_client.is_available() and submission.get("valid"):
            user_prompt = (
                f"Filename: {submission.get('filename')}\n"
                f"Overall Score: {overall_score}/100 (Grade {overall_grade})\n"
                f"Errors count: {len(errors)} -> {json.dumps(errors[:6])}\n"
                f"Quality issues count: {len(quality_issues)} (Score: {quality_score}/100)\n"
                f"Security issues count: {len(security_issues)} (Score: {security_score}/100)\n"
                f"Test cases generated: {len(test_cases)}"
            )
            resp = self.ai_client.generate_json(
                REPORT_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["executive_summary"],
            )
            if resp.ok and resp.data:
                ai_used = True
                executive_summary = str(resp.data.get("executive_summary") or "").strip()
                priorities = resp.data.get("top_priorities") or []
                for p in reversed(priorities):
                    if isinstance(p, str) and p.strip() and p.strip() not in recommendations:
                        recommendations.insert(0, p.strip())
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        if not executive_summary:
            executive_summary = (
                f"Automated multi-agent review of '{submission.get('filename', 'submitted_code.py')}' "
                f"achieved an overall score of {overall_score}/100 (Grade {overall_grade}). "
                f"The review identified {len(errors)} error/logic finding(s), "
                f"{len(quality_issues)} code quality issue(s), and {len(security_issues)} security finding(s), "
                f"and generated {len(test_cases)} test case(s) in Safe Mode."
            )

        agent_statuses = [
            {
                "name": submission.get("agent", "Code Submission Agent"),
                "status": submission.get("status", "Unknown"),
                "duration_ms": submission.get("duration_ms", 0),
                "summary": submission.get("summary", ""),
            },
            {
                "name": error_result.get("agent", "Code Error Detection Agent"),
                "status": error_result.get("status", "Unknown"),
                "duration_ms": error_result.get("duration_ms", 0),
                "summary": error_result.get("summary", ""),
            },
            {
                "name": quality_result.get("agent", "Code Quality Agent"),
                "status": quality_result.get("status", "Unknown"),
                "duration_ms": quality_result.get("duration_ms", 0),
                "summary": quality_result.get("summary", ""),
            },
            {
                "name": improvement_result.get("agent", "Code Improvement Agent"),
                "status": improvement_result.get("status", "Unknown"),
                "duration_ms": improvement_result.get("duration_ms", 0),
                "summary": improvement_result.get("summary", ""),
            },
            {
                "name": test_result.get("agent", "Test Case Generation Agent"),
                "status": test_result.get("status", "Unknown"),
                "duration_ms": test_result.get("duration_ms", 0),
                "summary": test_result.get("summary", ""),
            },
        ]

        ai_mode_label = "Offline Static Analysis"
        any_ai_used = any(
            bool(part.get("ai_used"))
            for part in (submission, error_result, quality_result, improvement_result, test_result)
        ) or ai_used
        any_ai_error = any(
            bool(part.get("ai_warning"))
            for part in (submission, error_result, quality_result, improvement_result, test_result)
        ) or bool(ai_warning)

        if any_ai_used and ai_status:
            provider_short = "Gemini" if ai_status.get("provider_id") == "gemini" else ai_status.get("provider", "AI")
            ai_mode_label = f"{provider_short} AI Active ({ai_status.get('model', '')})"
        elif any_ai_error and ai_status and ai_status.get("configured"):
            op_mode = str(ai_status.get("operating_mode") or "Local Automated Rules (Fallback)")
            if "Unverified" in op_mode:
                op_mode = "Local Automated Rules (Fallback)"
            ai_mode_label = op_mode
        elif ai_status and ai_status.get("configured"):
            ai_mode_label = str(ai_status.get("operating_mode") or "Offline Static Analysis")

        report_data: Dict[str, Any] = {
            "report_id": report_id,
            "generated_at": generated_at,
            "filename": submission.get("filename", "submitted_code.py"),
            "language": submission.get("language", "Python"),
            "ai_mode": ai_mode_label,
            "overall_score": overall_score,
            "overall_grade": overall_grade,
            "executive_summary": executive_summary,
            "metrics": {
                "total_errors": len(errors),
                "total_quality_issues": len(quality_issues),
                "total_security_issues": len(security_issues),
                "total_test_cases": len(test_cases),
                "error_score": error_score,
                "quality_score": quality_score,
                "security_score": security_score,
            },
            "errors": errors,
            "quality_issues": quality_issues,
            "security_issues": security_issues,
            "original_code": improvement_result.get("original_code", submission.get("code", "")),
            "improved_code": improvement_result.get("improved_code", submission.get("code", "")),
            "improvement_source": improvement_result.get("improvement_source", "Local Automated Rules"),
            "improvement_changes": improvement_result.get("changes_explained", []),
            "test_cases": test_cases,
            "test_execution_note": test_result.get("execution_note", ""),
            "recommendations": recommendations[:10],
            "agent_statuses": agent_statuses,
        }

        txt_content = build_txt_report(report_data)
        pdf_bytes = build_pdf_report(report_data)

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        report_data["agent_statuses"].append(
            {
                "name": self.name,
                "status": "Completed",
                "duration_ms": duration_ms,
                "summary": f"Generated consolidated TXT & PDF report ({report_id}).",
            }
        )
        # Refresh TXT/PDF with final self-entry included
        txt_content = build_txt_report(report_data)
        pdf_bytes = build_pdf_report(report_data)

        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "report_id": report_id,
            "report_data": report_data,
            "txt_content": txt_content,
            "pdf_bytes": pdf_bytes,
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": f"Compiled report {report_id} (Grade {overall_grade}, {overall_score}/100) for TXT/PDF download.",
        }
