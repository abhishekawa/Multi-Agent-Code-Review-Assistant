"""Agent 5: Test Case Generation Agent.

Analyzes submitted Python code and generates structured normal, boundary, and
invalid-input test cases plus a downloadable pytest file.

SECURITY GUARANTEE: Untrusted user-submitted code is NEVER executed directly
on the application server. Test statuses honestly report 'Not Executed (Safe Mode)'.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from utils.ai_client import AIClient

TEST_CASE_SYSTEM_PROMPT = """You are the Test Case Generation Agent in a Multi-Agent Code Review system.
Analyze the Python code and generate meaningful test cases covering:
- Normal cases (typical valid inputs)
- Boundary cases (empty inputs, 0, negative numbers, large numbers, single-item collections)
- Invalid input cases (wrong types, None, missing arguments, division by zero)

Also generate a clean pytest test module string users can download and run locally.
Never claim that tests were executed.
Return strictly valid JSON with schema:
{
  "test_cases": [
    {
      "name": "Descriptive test name",
      "category": "Normal | Boundary | Invalid",
      "target": "function_or_script_name",
      "input": "Example input description or call",
      "expected_output": "Expected result or raised exception",
      "rationale": "Why this case matters"
    }
  ],
  "pytest_code": "Complete pytest Python code as a string."
}"""


def _build_local_test_cases(metadata: Dict[str, Any], filename: str) -> tuple[List[Dict[str, Any]], str]:
    """Generate deterministic AST-based test cases when AI is unavailable."""
    functions = metadata.get("functions", [])
    module_name = filename.rsplit(".", 1)[0]
    cases: List[Dict[str, Any]] = []
    pytest_lines = [
        '"""Auto-generated pytest starter suite (review assertions before running locally)."""',
        "import pytest",
        f"# Adjust import path if needed: from {module_name} import ...",
        "",
    ]

    if not functions:
        cases.extend(
            [
                {
                    "name": "Normal script execution",
                    "category": "Normal",
                    "target": filename,
                    "input": "Standard expected input data",
                    "expected_output": "Script completes cleanly with valid output",
                    "actual_output": "",
                    "status": "Not Executed (Safe Mode)",
                    "rationale": "Verify happy-path behavior on typical input.",
                },
                {
                    "name": "Empty input handling",
                    "category": "Boundary",
                    "target": filename,
                    "input": "Empty string / 0 / empty collection",
                    "expected_output": "Graceful handling without crashing",
                    "actual_output": "",
                    "status": "Not Executed (Safe Mode)",
                    "rationale": "Ensure boundary inputs do not trigger unexpected errors.",
                },
                {
                    "name": "Invalid input type",
                    "category": "Invalid",
                    "target": filename,
                    "input": "None or unexpected data type",
                    "expected_output": "Clear validation error or handled exception",
                    "actual_output": "",
                    "status": "Not Executed (Safe Mode)",
                    "rationale": "Confirm defensive validation against invalid input.",
                },
            ]
        )
        pytest_lines.extend(
            [
                "def test_script_placeholder():",
                "    # Replace with assertions for your script's expected behavior.",
                "    assert True",
                "",
            ]
        )
        return cases, "\n".join(pytest_lines)

    for fn in functions[:6]:
        fn_name = fn.get("name", "func")
        args = fn.get("args", [])
        arg_str = ", ".join(args) if args else "(no arguments)"
        normal_args = ", ".join("1" for _ in args)
        boundary_args = ", ".join("0" for _ in args)
        invalid_args = ", ".join("None" for _ in args)

        cases.append(
            {
                "name": f"{fn_name}: typical valid input",
                "category": "Normal",
                "target": fn_name,
                "input": f"{fn_name}({normal_args})" if args else f"{fn_name}()",
                "expected_output": f"Valid return value matching intended logic for ({arg_str})",
                "actual_output": "",
                "status": "Not Executed (Safe Mode)",
                "rationale": "Checks normal functional behavior.",
            }
        )
        cases.append(
            {
                "name": f"{fn_name}: boundary value input",
                "category": "Boundary",
                "target": fn_name,
                "input": f"{fn_name}({boundary_args})" if args else f"{fn_name}()",
                "expected_output": "Handles edge values (0, empty list/string, min/max) safely",
                "actual_output": "",
                "status": "Not Executed (Safe Mode)",
                "rationale": "Catches off-by-one, empty-input, and zero-division bugs.",
            }
        )
        cases.append(
            {
                "name": f"{fn_name}: invalid input type",
                "category": "Invalid",
                "target": fn_name,
                "input": f"{fn_name}({invalid_args})" if args else f"{fn_name}('unexpected_arg')",
                "expected_output": "Raises TypeError/ValueError or returns controlled error message",
                "actual_output": "",
                "status": "Not Executed (Safe Mode)",
                "rationale": "Ensures graceful failure on invalid arguments.",
            }
        )

        pytest_lines.extend(
            [
                f"def test_{fn_name}_normal():",
                f"    # Example: result = {fn_name}({normal_args})",
                "    # assert result == <expected_value>",
                "    assert True",
                "",
                f"def test_{fn_name}_boundary():",
                f"    # Example: result = {fn_name}({boundary_args})",
                "    # assert result == <expected_boundary_value>",
                "    assert True",
                "",
            ]
        )

    return cases, "\n".join(pytest_lines)


class TestCaseGenerationAgent:
    """Generates normal, boundary, and invalid test cases without running untrusted code."""

    __test__ = False
    name = "Test Case Generation Agent"
    role = "Test Case & Pytest Suite Generation"

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or AIClient()

    def run(
        self,
        submission: Dict[str, Any],
        error_result: Optional[Dict[str, Any]] = None,
        improvement_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        if not submission or not submission.get("valid"):
            return {
                "agent": self.name,
                "role": self.role,
                "status": "Skipped",
                "test_cases": [],
                "pytest_code": "",
                "execution_mode": "Safe Mode (Not Executed)",
                "execution_note": "Skipped because submission validation failed.",
                "ai_used": False,
                "ai_warning": "",
                "duration_ms": 0.0,
                "summary": "Skipped because submission validation failed.",
            }

        code = (improvement_result or {}).get("improved_code") or submission.get("code", "")
        original_code = submission.get("code", "")
        filename = submission.get("filename", "submitted_code.py")
        metadata = submission.get("metadata", {})
        execution_note = (
            "Security Policy: User-submitted code is never executed directly on the server. "
            "Test cases and expected outputs are generated statically; download the pytest file "
            "below to run them safely in your own local environment."
        )

        test_cases: List[Dict[str, Any]] = []
        pytest_code = ""
        ai_used = False
        ai_warning = ""

        if self.ai_client.is_available():
            user_prompt = (
                f"Filename: {filename}\n"
                f"Detected functions/classes: {json.dumps(metadata.get('functions', []))}\n"
                f"Original Code:\n```python\n{original_code[:6000]}\n```\n"
                f"Reference Improved Code:\n```python\n{code[:6000]}\n```"
            )
            resp = self.ai_client.generate_json(
                TEST_CASE_SYSTEM_PROMPT,
                user_prompt,
                required_keys=["test_cases"],
            )
            if resp.ok and resp.data:
                raw_cases = resp.data.get("test_cases") or []
                for idx, tc in enumerate(raw_cases, start=1):
                    if not isinstance(tc, dict):
                        continue
                    category = str(tc.get("category") or "Normal").strip().title()
                    if category not in ("Normal", "Boundary", "Invalid"):
                        category = "Normal"
                    test_cases.append(
                        {
                            "name": str(tc.get("name") or f"Test Case {idx}").strip(),
                            "category": category,
                            "target": str(tc.get("target") or filename).strip(),
                            "input": str(tc.get("input") or "").strip(),
                            "expected_output": str(tc.get("expected_output") or "").strip(),
                            "actual_output": "",
                            "status": "Not Executed (Safe Mode)",
                            "rationale": str(tc.get("rationale") or "").strip(),
                        }
                    )
                pytest_code = str(resp.data.get("pytest_code") or "").strip()
                if test_cases:
                    ai_used = True
            elif resp.error_type != "not_configured":
                ai_warning = resp.error

        if not test_cases:
            test_cases, local_pytest = _build_local_test_cases(metadata, filename)
            if not pytest_code:
                pytest_code = local_pytest
        elif not pytest_code:
            _, pytest_code = _build_local_test_cases(metadata, filename)

        if not pytest_code.endswith("\n"):
            pytest_code += "\n"

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "agent": self.name,
            "role": self.role,
            "status": "Completed",
            "test_cases": test_cases,
            "total_cases": len(test_cases),
            "pytest_code": pytest_code,
            "execution_mode": "Safe Mode (Not Executed)",
            "execution_note": execution_note,
            "ai_used": ai_used,
            "ai_warning": ai_warning,
            "duration_ms": duration_ms,
            "summary": (
                f"Generated {len(test_cases)} test case(s) "
                f"(Normal/Boundary/Invalid). Server execution disabled for safety."
            ),
        }
