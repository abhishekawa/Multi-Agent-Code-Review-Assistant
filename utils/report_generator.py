"""Generate downloadable TXT and PDF consolidated code review reports."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _safe_text(val: Any) -> str:
    return escape(str(val if val is not None else ""))


def _truncate_code(code: str, max_lines: int = 120) -> str:
    lines = (code or "").splitlines()
    if len(lines) <= max_lines:
        return code or "# (No code provided)"
    return "\n".join(lines[:max_lines]) + f"\n# ... ({len(lines) - max_lines} more lines truncated in PDF)"


def build_txt_report(report: Dict[str, Any]) -> str:
    """Render a clean plain-text code review report."""
    sep = "=" * 78
    sub = "-" * 78
    lines: List[str] = [
        sep,
        "MULTI-AGENT CODE REVIEW ASSISTANT - CONSOLIDATED REPORT",
        sep,
        f"Report ID       : {report.get('report_id', 'N/A')}",
        f"Generated At    : {report.get('generated_at', 'N/A')}",
        f"Source File     : {report.get('filename', 'submitted_code.py')}",
        f"Language        : {report.get('language', 'Python')}",
        f"Overall Grade   : {report.get('overall_grade', 'N/A')} ({report.get('overall_score', 0)}/100)",
        f"AI Mode         : {report.get('ai_mode', 'Offline Static Analysis')}",
        "",
        "EXECUTIVE SUMMARY",
        sub,
        report.get("executive_summary", "No summary available."),
        "",
        "AGENT EXECUTION STATUS",
        sub,
    ]

    for agent in report.get("agent_statuses", []):
        lines.append(
            f"- {agent.get('name', 'Agent')}: {agent.get('status', 'Unknown')} "
            f"({agent.get('duration_ms', 0)} ms) | {agent.get('summary', '')}"
        )

    lines.extend(["", "METRICS OVERVIEW", sub])
    metrics = report.get("metrics", {})
    lines.append(f"Errors Detected   : {metrics.get('total_errors', 0)}")
    lines.append(f"Quality Issues    : {metrics.get('total_quality_issues', 0)}")
    lines.append(f"Security Issues   : {metrics.get('total_security_issues', 0)}")
    lines.append(f"Test Cases        : {metrics.get('total_test_cases', 0)}")
    lines.append(f"Quality Score     : {metrics.get('quality_score', 'N/A')}/100")
    lines.append(f"Security Score    : {metrics.get('security_score', 'N/A')}/100")

    lines.extend(["", "1. ERROR DETECTION FINDINGS", sub])
    errors = report.get("errors", [])
    if errors:
        for idx, err in enumerate(errors, 1):
            lines.append(
                f"{idx}. [{err.get('severity', 'Medium')}] {err.get('type', 'Error')} (Line {err.get('line', '?')})"
            )
            lines.append(f"   Description: {err.get('description', '')}")
            lines.append(f"   Suggestion : {err.get('suggestion', '')}")
    else:
        lines.append("No syntax or logical errors detected.")

    lines.extend(["", "2. CODE QUALITY FINDINGS", sub])
    quality_issues = report.get("quality_issues", [])
    if quality_issues:
        for idx, item in enumerate(quality_issues, 1):
            lines.append(
                f"{idx}. [{item.get('severity', 'Low')}] {item.get('category', 'Quality')} "
                f"({item.get('code', '')}, Line {item.get('line', '?')}, {item.get('source', '')})"
            )
            lines.append(f"   Issue         : {item.get('description', '')}")
            lines.append(f"   Recommendation: {item.get('recommendation', '')}")
    else:
        lines.append("No code quality issues detected.")

    lines.extend(["", "3. SECURITY ANALYSIS FINDINGS", sub])
    sec_issues = report.get("security_issues", [])
    if sec_issues:
        for idx, sec in enumerate(sec_issues, 1):
            lines.append(
                f"{idx}. [{sec.get('severity', 'Low')}] {sec.get('issue', 'Security Issue')} (Line {sec.get('line', '?')})"
            )
            lines.append(f"   Explanation: {sec.get('explanation', '')}")
            lines.append(f"   Mitigation : {sec.get('mitigation', '')}")
    else:
        lines.append("No security vulnerabilities detected by automated checks.")

    lines.extend(["", "4. CODE IMPROVEMENT", sub])
    lines.append(f"Generator: {report.get('improvement_source', 'Local Rules')}")
    changes = report.get("improvement_changes", [])
    if changes:
        lines.append("Changes Explained:")
        for ch in changes:
            lines.append(f"  * {ch}")
    lines.append("\n--- ORIGINAL CODE ---")
    lines.append(report.get("original_code", ""))
    lines.append("\n--- IMPROVED CODE ---")
    lines.append(report.get("improved_code", ""))

    lines.extend(["", "5. GENERATED TEST CASES", sub])
    lines.append(f"Execution Note: {report.get('test_execution_note', 'Tests were not executed on the server for security.')}")
    test_cases = report.get("test_cases", [])
    if test_cases:
        for idx, tc in enumerate(test_cases, 1):
            lines.append(
                f"{idx}. [{tc.get('category', 'Normal')}] {tc.get('name', 'Test')} | Status: {tc.get('status', 'Not Executed')}"
            )
            lines.append(f"   Input   : {tc.get('input', '')}")
            lines.append(f"   Expected: {tc.get('expected_output', '')}")
            if tc.get("actual_output") not in (None, ""):
                lines.append(f"   Actual  : {tc.get('actual_output')}")
    else:
        lines.append("No test cases generated.")

    lines.extend(["", "6. KEY RECOMMENDATIONS", sub])
    recs = report.get("recommendations", [])
    for idx, rec in enumerate(recs, 1):
        lines.append(f"{idx}. {rec}")

    lines.extend(["", sep, "End of Report", sep])
    return "\n".join(lines)


def build_pdf_report(report: Dict[str, Any]) -> bytes:
    """Render a professional consolidated PDF code review report using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Multi-Agent Code Review Report",
    )

    styles = getSampleStyleSheet()
    primary = colors.HexColor("#4F46E5")
    dark_text = colors.HexColor("#0F172A")
    muted = colors.HexColor("#475569")
    border_col = colors.HexColor("#CBD5E1")
    bg_light = colors.HexColor("#F1F5F9")

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.white,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#E0E7FF"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=primary,
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=dark_text,
    )
    small_style = ParagraphStyle(
        "SmallCell",
        parent=styles["Normal"],
        fontSize=7.8,
        leading=10,
        textColor=dark_text,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        fontName="Courier",
        fontSize=6.8,
        leading=8.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=bg_light,
        borderColor=border_col,
        borderWidth=0.5,
        borderPadding=6,
        leftIndent=0,
        rightIndent=0,
    )

    story: List[Any] = []

    # Header Banner
    banner_data = [
        [
            Paragraph("Multi-Agent Code Review Report", title_style),
        ],
        [
            Paragraph(
                f"File: {_safe_text(report.get('filename', 'submitted_code.py'))} &nbsp;|&nbsp; "
                f"Language: {_safe_text(report.get('language', 'Python'))} &nbsp;|&nbsp; "
                f"Generated: {_safe_text(report.get('generated_at', 'N/A'))} &nbsp;|&nbsp; "
                f"Report ID: {_safe_text(report.get('report_id', 'N/A'))}",
                subtitle_style,
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[7.3 * inch])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), primary),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # KPI Summary Row
    metrics = report.get("metrics", {})
    kpi_table = Table(
        [
            ["Overall Grade", "Errors", "Quality Issues", "Security Issues", "Test Cases"],
            [
                f"{report.get('overall_grade', 'N/A')} ({report.get('overall_score', 0)}/100)",
                str(metrics.get("total_errors", 0)),
                str(metrics.get("total_quality_issues", 0)),
                str(metrics.get("total_security_issues", 0)),
                str(metrics.get("total_test_cases", 0)),
            ],
        ],
        colWidths=[1.7 * inch, 1.4 * inch, 1.4 * inch, 1.4 * inch, 1.4 * inch],
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), bg_light),
                ("TEXTCOLOR", (0, 0), (-1, 0), muted),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 12),
                ("TEXTCOLOR", (0, 1), (-1, 1), dark_text),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    # Executive Summary
    story.append(Paragraph("Executive Summary", h2_style))
    story.append(Paragraph(_safe_text(report.get("executive_summary", "")), body_style))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            f"<b>AI Engine Mode:</b> {_safe_text(report.get('ai_mode', 'Offline Static Analysis'))}",
            small_style,
        )
    )

    # Agent Execution Status
    story.append(Paragraph("Agent Execution Summary", h2_style))
    agent_rows = [["Agent", "Status", "Time (ms)", "Summary"]]
    for ag in report.get("agent_statuses", []):
        agent_rows.append(
            [
                Paragraph(_safe_text(ag.get("name", "")), small_style),
                Paragraph(_safe_text(ag.get("status", "")), small_style),
                Paragraph(_safe_text(ag.get("duration_ms", 0)), small_style),
                Paragraph(_safe_text(ag.get("summary", "")), small_style),
            ]
        )
    ag_table = Table(agent_rows, colWidths=[1.9 * inch, 1.0 * inch, 0.8 * inch, 3.6 * inch], repeatRows=1)
    ag_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), bg_light),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(ag_table)

    # Errors Section
    story.append(Paragraph("1. Error Detection Findings", h2_style))
    errors = report.get("errors", [])
    if errors:
        err_rows = [["Line", "Severity", "Type", "Description & Suggestion"]]
        for err in errors[:30]:
            err_rows.append(
                [
                    Paragraph(_safe_text(err.get("line", "?")), small_style),
                    Paragraph(_safe_text(err.get("severity", "")), small_style),
                    Paragraph(_safe_text(err.get("type", "")), small_style),
                    Paragraph(
                        f"{_safe_text(err.get('description', ''))}<br/><i>Fix: {_safe_text(err.get('suggestion', ''))}</i>",
                        small_style,
                    ),
                ]
            )
        t = Table(err_rows, colWidths=[0.5 * inch, 0.8 * inch, 1.4 * inch, 4.6 * inch], repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEE2E2")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)
    else:
        story.append(Paragraph("No syntax or logical errors detected.", body_style))

    # Code Quality Section
    story.append(Paragraph("2. Code Quality Findings", h2_style))
    q_issues = report.get("quality_issues", [])
    if q_issues:
        q_rows = [["Line", "Severity", "Category / Code", "Description & Recommendation"]]
        for item in q_issues[:35]:
            q_rows.append(
                [
                    Paragraph(_safe_text(item.get("line", "?")), small_style),
                    Paragraph(_safe_text(item.get("severity", "")), small_style),
                    Paragraph(
                        f"{_safe_text(item.get('category', ''))}<br/>({_safe_text(item.get('code', ''))})",
                        small_style,
                    ),
                    Paragraph(
                        f"{_safe_text(item.get('description', ''))}<br/><i>{_safe_text(item.get('recommendation', ''))}</i>",
                        small_style,
                    ),
                ]
            )
        t = Table(q_rows, colWidths=[0.5 * inch, 0.8 * inch, 1.4 * inch, 4.6 * inch], repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF3C7")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)
    else:
        story.append(Paragraph("No code quality issues detected.", body_style))

    # Security Analysis Section
    story.append(Paragraph("3. Security Analysis Findings", h2_style))
    sec_issues = report.get("security_issues", [])
    if sec_issues:
        s_rows = [["Line", "Severity", "Issue", "Explanation & Mitigation"]]
        for sec in sec_issues[:25]:
            s_rows.append(
                [
                    Paragraph(_safe_text(sec.get("line", "?")), small_style),
                    Paragraph(_safe_text(sec.get("severity", "")), small_style),
                    Paragraph(_safe_text(sec.get("issue", "")), small_style),
                    Paragraph(
                        f"{_safe_text(sec.get('explanation', ''))}<br/><i>Mitigation: {_safe_text(sec.get('mitigation', ''))}</i>",
                        small_style,
                    ),
                ]
            )
        t = Table(s_rows, colWidths=[0.5 * inch, 0.8 * inch, 1.9 * inch, 4.1 * inch], repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FCE7F3")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)
    else:
        story.append(Paragraph("No security vulnerabilities detected by automated checks.", body_style))

    # Code Improvement
    story.append(Paragraph("4. Code Improvement", h2_style))
    story.append(Paragraph(f"<b>Source:</b> {_safe_text(report.get('improvement_source', 'Local Rules'))}", small_style))
    for ch in report.get("improvement_changes", []):
        story.append(Paragraph(f"&bull; {_safe_text(ch)}", small_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Improved Code:</b>", small_style))
    story.append(Preformatted(_truncate_code(report.get("improved_code", "")), code_style))

    # Test Cases
    story.append(Paragraph("5. Generated Test Cases", h2_style))
    story.append(Paragraph(f"<i>{_safe_text(report.get('test_execution_note', ''))}</i>", small_style))
    story.append(Spacer(1, 4))
    test_cases = report.get("test_cases", [])
    if test_cases:
        tc_rows = [["Type", "Test Case", "Input", "Expected Output", "Status"]]
        for tc in test_cases[:30]:
            tc_rows.append(
                [
                    Paragraph(_safe_text(tc.get("category", "Normal")), small_style),
                    Paragraph(_safe_text(tc.get("name", "")), small_style),
                    Paragraph(_safe_text(tc.get("input", "")), small_style),
                    Paragraph(_safe_text(tc.get("expected_output", "")), small_style),
                    Paragraph(_safe_text(tc.get("status", "Not Executed")), small_style),
                ]
            )
        t = Table(tc_rows, colWidths=[0.75 * inch, 1.45 * inch, 1.9 * inch, 2.1 * inch, 1.1 * inch], repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DBEAFE")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t)
    else:
        story.append(Paragraph("No test cases generated.", body_style))

    # Recommendations
    story.append(Paragraph("6. Key Recommendations", h2_style))
    for rec in report.get("recommendations", []):
        story.append(Paragraph(f"&bull; {_safe_text(rec)}", body_style))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=border_col))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Generated by Multi-Agent Code Review Assistant. Untrusted user code is never executed directly on the server.",
            ParagraphStyle("Footer", parent=small_style, textColor=muted),
        )
    )

    def _add_page_number(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(muted)
        canvas.drawRightString(letter[0] - 0.6 * inch, 0.35 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return buffer.getvalue()
