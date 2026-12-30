"""Six independent AI agents powering the Multi-Agent Code Review Assistant."""

from agents.submission_agent import CodeSubmissionAgent
from agents.error_detection_agent import CodeErrorDetectionAgent
from agents.code_quality_agent import CodeQualityAgent
from agents.code_improvement_agent import CodeImprovementAgent
from agents.test_case_agent import TestCaseGenerationAgent
from agents.report_agent import ReportGenerationAgent

__all__ = [
    "CodeSubmissionAgent",
    "CodeErrorDetectionAgent",
    "CodeQualityAgent",
    "CodeImprovementAgent",
    "TestCaseGenerationAgent",
    "ReportGenerationAgent",
]
