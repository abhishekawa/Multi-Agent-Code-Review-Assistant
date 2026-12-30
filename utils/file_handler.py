"""File validation, language detection, and sample-code loading helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CODES_DIR = PROJECT_ROOT / "sample_codes"
REPORTS_DIR = PROJECT_ROOT / "reports"

MAX_FILE_SIZE_BYTES = 200 * 1024  # 200 KB max source upload
SUPPORTED_LANGUAGES = ["Python"]

EXTENSION_LANGUAGE_MAP: Dict[str, str] = {
    ".py": "Python",
    ".pyw": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".jsx": "JavaScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".html": "HTML",
    ".css": "CSS",
    ".sql": "SQL",
    ".json": "JSON",
}


def sanitize_filename(name: str, fallback: str = "code_review") -> str:
    """Create a filesystem-safe base filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip())
    cleaned = cleaned.strip("._-")
    return cleaned or fallback


def decode_uploaded_bytes(raw_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Decode uploaded source file bytes into text."""
    if raw_bytes is None:
        return None, "No file data received."
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        kb = len(raw_bytes) / 1024
        return None, f"File is too large ({kb:.1f} KB). Maximum supported size is {MAX_FILE_SIZE_BYTES // 1024} KB."
    if b"\x00" in raw_bytes[:2048]:
        return None, "Binary file detected. Please upload a plain-text source code file."

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding), None
        except UnicodeDecodeError:
            continue
    return None, "Unable to decode file as text (UTF-8 or Latin-1)."


def detect_language(code: str, filename: Optional[str] = None) -> Tuple[str, str]:
    """Identify the programming language using file extension first, then content heuristics."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in EXTENSION_LANGUAGE_MAP:
            return EXTENSION_LANGUAGE_MAP[ext], f"Detected from file extension ({ext})"

    snippet = (code or "").strip()
    if not snippet:
        return "Unknown", "Empty submission"

    # Strong non-Python indicators
    if re.search(r"\bpublic\s+class\s+\w+", snippet) or "System.out.println(" in snippet:
        return "Java", "Detected Java syntax patterns"
    if re.search(r"#include\s*<[^>]+>", snippet):
        if any(tok in snippet for tok in ("std::", "cout", "cin", "class ")):
            return "C++", "Detected C++ header and syntax patterns"
        return "C", "Detected C #include directives"
    if re.search(r"\b(console\.log|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=)", snippet):
        return "JavaScript", "Detected JavaScript syntax patterns"
    if re.search(r"<!DOCTYPE\s+html>|<html\b|<div\b", snippet, flags=re.IGNORECASE):
        return "HTML", "Detected HTML tags"
    if re.search(r"^\s*(SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE)\b", snippet, flags=re.IGNORECASE | re.MULTILINE):
        return "SQL", "Detected SQL statements"
    if re.search(r"\bpackage\s+main\b|\bfunc\s+\w+\(", snippet):
        return "Go", "Detected Go syntax patterns"

    # Python indicators
    python_hits = sum(
        1
        for pat in (
            r"^\s*def\s+\w+\s*\(",
            r"^\s*class\s+\w+\s*[:(]",
            r"^\s*import\s+\w+",
            r"^\s*from\s+[\w.]+\s+import\s+",
            r"if\s+__name__\s*==\s*['\"]__main__['\"]",
            r"\bprint\s*\(",
            r"\belif\b",
            r"^\s*for\s+\w+\s+in\s+",
        )
        if re.search(pat, snippet, flags=re.MULTILINE)
    )
    if python_hits > 0:
        return "Python", "Detected Python syntax patterns"

    # Single-line Python expressions or assignments
    if re.search(r"^\s*[A-Za-z_]\w*\s*=\s*.+", snippet, flags=re.MULTILINE):
        return "Python", "Assumed Python based on simple assignment syntax"

    return "Unknown", "Could not reliably identify programming language"


def list_sample_codes() -> List[Dict[str, str]]:
    """Return available built-in sample Python files."""
    if not SAMPLE_CODES_DIR.exists():
        return []
    labels = {
        "correct_code.py": "Clean Python Program (correct_code.py)",
        "buggy_code.py": "Buggy Python Program (buggy_code.py)",
        "security_issue.py": "Vulnerable Python Program (security_issue.py)",
    }
    samples: List[Dict[str, str]] = []
    for path in sorted(SAMPLE_CODES_DIR.glob("*.py")):
        samples.append(
            {
                "filename": path.name,
                "label": labels.get(path.name, path.name),
                "path": str(path),
            }
        )
    return samples


def load_sample_code(filename: str) -> Tuple[str, Optional[str]]:
    """Load a sample code file safely from the project's sample_codes directory."""
    safe_name = Path(filename).name
    target = (SAMPLE_CODES_DIR / safe_name).resolve()
    if not str(target).startswith(str(SAMPLE_CODES_DIR.resolve())) or not target.exists():
        return "", f"Sample file '{safe_name}' was not found."
    try:
        return target.read_text(encoding="utf-8"), None
    except OSError as exc:
        return "", f"Could not read sample file '{safe_name}': {exc}"
