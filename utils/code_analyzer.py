"""Local Python static analysis engine using AST, Pylint, Flake8, and Bandit."""

from __future__ import annotations

import ast
import builtins
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PYTHON_BUILTINS: Set[str] = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
SECRET_NAME_RE = re.compile(r"(api[_-]?key|secret|password|passwd|pwd|token|auth[_-]?key|access[_-]?key)", re.IGNORECASE)
SNAKE_CASE_RE = re.compile(r"^_?[a-z][a-z0-9_]*_?$")
PASCAL_CASE_RE = re.compile(r"^_?[A-Z][a-zA-Z0-9]*$")
UPPER_CASE_RE = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
MAX_LINE_LENGTH = 100
MAX_FUNCTION_LINES = 40
MAX_NESTING_DEPTH = 4


def _get_line_snippet(lines: List[str], lineno: Optional[int]) -> str:
    if lineno is None or lineno < 1 or lineno > len(lines):
        return ""
    return lines[lineno - 1].strip()


def extract_code_metadata(code: str) -> Dict[str, Any]:
    """Extract basic metrics and AST structure from Python source code."""
    lines = code.splitlines()
    blank_lines = sum(1 for line in lines if not line.strip())
    comment_lines = sum(1 for line in lines if line.strip().startswith("#"))

    metadata: Dict[str, Any] = {
        "total_lines": len(lines),
        "code_lines": max(len(lines) - blank_lines - comment_lines, 0),
        "blank_lines": blank_lines,
        "comment_lines": comment_lines,
        "characters": len(code),
        "has_syntax_error": False,
        "syntax_error": None,
        "functions": [],
        "classes": [],
        "imports": [],
    }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        metadata["has_syntax_error"] = True
        metadata["syntax_error"] = {
            "line": exc.lineno or 1,
            "column": exc.offset or 0,
            "message": exc.msg,
            "text": (exc.text or "").strip(),
        }
        return metadata

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            metadata["functions"].append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "args": args,
                    "defaults_count": len(node.args.defaults),
                    "has_docstring": bool(ast.get_docstring(node)),
                    "is_async": isinstance(node, ast.AsyncFunctionDef),
                    "has_return": any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(node)),
                }
            )
        elif isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            metadata["classes"].append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "methods": methods,
                    "has_docstring": bool(ast.get_docstring(node)),
                }
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                metadata["imports"].append(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    metadata["imports"].append(f"{module}.*")
                else:
                    metadata["imports"].append(alias.asname or alias.name)

    metadata["imports"] = sorted(set(metadata["imports"]))
    return metadata


def _collect_target_names(target: ast.AST) -> Set[str]:
    names: Set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_collect_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_collect_target_names(target.value))
    return names


def _detect_undefined_names(tree: ast.AST, lines: List[str]) -> List[Dict[str, Any]]:
    """Lightweight scope-aware undefined variable detector."""
    findings: List[Dict[str, Any]] = []
    seen_issues: Set[Tuple[str, int]] = set()
    has_star_import = any(
        isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
        for node in ast.walk(tree)
    )
    if has_star_import:
        return findings

    def pre_collect_module_defs(body: List[ast.stmt]) -> Set[str]:
        defined: Set[str] = set()
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(stmt.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        defined.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    defined.update(_collect_target_names(target))
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                defined.add(stmt.target.id)
        return defined

    def record_undefined(name: str, lineno: int) -> None:
        key = (name, lineno)
        if key in seen_issues or name in PYTHON_BUILTINS:
            return
        seen_issues.add(key)
        findings.append(
            {
                "type": "Undefined Variable",
                "severity": "High",
                "line": lineno,
                "description": f"Name '{name}' is used before it is defined or imported in this scope.",
                "suggestion": f"Define '{name}', fix a possible typo, or import it before line {lineno}.",
                "code_snippet": _get_line_snippet(lines, lineno),
                "source": "Python AST",
            }
        )

    def check_expr(node: ast.AST, visible: Set[str]) -> None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in visible:
                record_undefined(node.id, getattr(node, "lineno", 1))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_scope = set(visible)
            for gen in node.generators:
                check_expr(gen.iter, comp_scope)
                comp_scope.update(_collect_target_names(gen.target))
                for if_clause in gen.ifs:
                    check_expr(if_clause, comp_scope)
            if isinstance(node, ast.DictComp):
                check_expr(node.key, comp_scope)
                check_expr(node.value, comp_scope)
            else:
                check_expr(node.elt, comp_scope)
        elif isinstance(node, ast.Lambda):
            lam_scope = set(visible)
            for arg in (
                node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            ):
                lam_scope.add(arg.arg)
            if node.args.vararg:
                lam_scope.add(node.args.vararg.arg)
            if node.args.kwarg:
                lam_scope.add(node.args.kwarg.arg)
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                check_expr(default, visible)
            check_expr(node.body, lam_scope)
        elif isinstance(node, ast.NamedExpr):
            check_expr(node.value, visible)
            if isinstance(node.target, ast.Name):
                visible.add(node.target.id)
        else:
            for child in ast.iter_child_nodes(node):
                check_expr(child, visible)

    def walk_body(stmts: List[ast.stmt], scope: Set[str], allow_forward_ref: bool = False) -> None:
        local_scope = set(scope)
        if allow_forward_ref:
            # Functions/classes defined at module or class level may reference each other.
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    local_scope.add(stmt.name)

        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    local_scope.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.Global):
                local_scope.update(stmt.names)
            elif isinstance(stmt, ast.Nonlocal):
                local_scope.update(stmt.names)
            elif isinstance(stmt, ast.Assign):
                check_expr(stmt.value, local_scope)
                for target in stmt.targets:
                    if not isinstance(target, ast.Name):
                        check_expr(target, local_scope)
                    local_scope.update(_collect_target_names(target))
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    check_expr(stmt.value, local_scope)
                if isinstance(stmt.target, ast.Name):
                    local_scope.add(stmt.target.id)
            elif isinstance(stmt, ast.AugAssign):
                check_expr(stmt.target, local_scope)
                check_expr(stmt.value, local_scope)
                local_scope.update(_collect_target_names(stmt.target))
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    check_expr(dec, local_scope)
                for default in stmt.args.defaults + [d for d in stmt.args.kw_defaults if d is not None]:
                    check_expr(default, local_scope)
                local_scope.add(stmt.name)
                fn_scope = set(local_scope)
                # Include module-level forward-referenced functions/imports
                fn_scope.update(module_forward_names)
                for arg in stmt.args.posonlyargs + stmt.args.args + stmt.args.kwonlyargs:
                    fn_scope.add(arg.arg)
                if stmt.args.vararg:
                    fn_scope.add(stmt.args.vararg.arg)
                if stmt.args.kwarg:
                    fn_scope.add(stmt.args.kwarg.arg)
                # Pre-collect local assignments inside function? No — check order,
                # so use-before-assign inside a function is caught.
                walk_body(stmt.body, fn_scope, allow_forward_ref=False)
            elif isinstance(stmt, ast.ClassDef):
                for base in stmt.bases:
                    check_expr(base, local_scope)
                for dec in stmt.decorator_list:
                    check_expr(dec, local_scope)
                local_scope.add(stmt.name)
                walk_body(stmt.body, set(local_scope) | module_forward_names, allow_forward_ref=True)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                check_expr(stmt.iter, local_scope)
                local_scope.update(_collect_target_names(stmt.target))
                walk_body(stmt.body, local_scope)
                walk_body(stmt.orelse, local_scope)
            elif isinstance(stmt, ast.While):
                check_expr(stmt.test, local_scope)
                walk_body(stmt.body, local_scope)
                walk_body(stmt.orelse, local_scope)
            elif isinstance(stmt, ast.If):
                check_expr(stmt.test, local_scope)
                branch_a = set(local_scope)
                branch_b = set(local_scope)
                walk_body(stmt.body, branch_a)
                walk_body(stmt.orelse, branch_b)
                # Keep names assigned inside branches visible afterward to avoid noisy false positives.
                local_scope.update(branch_a | branch_b)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    check_expr(item.context_expr, local_scope)
                    if item.optional_vars is not None:
                        local_scope.update(_collect_target_names(item.optional_vars))
                walk_body(stmt.body, local_scope)
            elif isinstance(stmt, ast.Try):
                walk_body(stmt.body, local_scope)
                for handler in stmt.handlers:
                    h_scope = set(local_scope)
                    if handler.type is not None:
                        check_expr(handler.type, local_scope)
                    if handler.name:
                        h_scope.add(handler.name)
                    walk_body(handler.body, h_scope)
                walk_body(stmt.orelse, local_scope)
                walk_body(stmt.finalbody, local_scope)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    check_expr(stmt.value, local_scope)
            elif isinstance(stmt, ast.Raise):
                if stmt.exc is not None:
                    check_expr(stmt.exc, local_scope)
                if stmt.cause is not None:
                    check_expr(stmt.cause, local_scope)
            elif isinstance(stmt, ast.Assert):
                check_expr(stmt.test, local_scope)
                if stmt.msg is not None:
                    check_expr(stmt.msg, local_scope)
            elif isinstance(stmt, ast.Expr):
                check_expr(stmt.value, local_scope)
            elif isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    check_expr(target, local_scope)

    module_body = tree.body if isinstance(tree, ast.Module) else []
    module_forward_names = pre_collect_module_defs(module_body)
    walk_body(module_body, set(PYTHON_BUILTINS), allow_forward_ref=True)
    return findings


def detect_ast_errors(code: str) -> Dict[str, Any]:
    """Run AST syntax and logical error detection on Python code."""
    lines = code.splitlines()
    errors: List[Dict[str, Any]] = []

    try:
        tree = ast.parse(code)
    except (SyntaxError, IndentationError, TabError) as exc:
        lineno = exc.lineno or 1
        err_type = type(exc).__name__
        errors.append(
            {
                "type": err_type,
                "severity": "Critical",
                "line": lineno,
                "description": f"{err_type}: {exc.msg} (near column {exc.offset or 0}).",
                "suggestion": "Check for missing colons, unmatched parentheses/quotes, or incorrect indentation around this line.",
                "code_snippet": _get_line_snippet(lines, lineno) or (exc.text or "").strip(),
                "source": "Python AST",
            }
        )
        return {"syntax_valid": False, "errors": errors, "tree": None}

    # 1. Undefined names
    errors.extend(_detect_undefined_names(tree, lines))

    # 2. Structural & logical AST checks
    for node in ast.walk(tree):
        # Unreachable code after return/break/continue/raise in any statement list
        for field_name in ("body", "orelse", "finalbody"):
            stmt_list = getattr(node, field_name, None)
            if isinstance(stmt_list, list) and len(stmt_list) > 1:
                for idx, stmt in enumerate(stmt_list[:-1]):
                    if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                        dead_stmt = stmt_list[idx + 1]
                        errors.append(
                            {
                                "type": "Unreachable Code",
                                "severity": "Medium",
                                "line": getattr(dead_stmt, "lineno", stmt.lineno),
                                "description": f"Code after '{type(stmt).__name__.lower()}' will never execute.",
                                "suggestion": "Remove the unreachable statement or restructure the conditional logic.",
                                "code_snippet": _get_line_snippet(lines, getattr(dead_stmt, "lineno", None)),
                                "source": "Python AST",
                            }
                        )
                        break

        # Division or modulo by literal zero
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if isinstance(node.right, ast.Constant) and node.right.value == 0 and not isinstance(node.right.value, bool):
                errors.append(
                    {
                        "type": "Zero Division",
                        "severity": "Critical",
                        "line": node.lineno,
                        "description": "Division or modulo by zero will crash the program with ZeroDivisionError.",
                        "suggestion": "Guard the denominator with a check (e.g., if divisor == 0) before dividing.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "Python AST",
                    }
                )

        # Bare except
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            errors.append(
                {
                    "type": "Bare Except",
                    "severity": "Medium",
                    "line": node.lineno,
                    "description": "Bare 'except:' catches every exception including KeyboardInterrupt and hides real bugs.",
                    "suggestion": "Catch specific exception types such as 'except ValueError:' or at least 'except Exception as exc:'.",
                    "code_snippet": _get_line_snippet(lines, node.lineno),
                    "source": "Python AST",
                }
            )

        # Mutable default arguments
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    errors.append(
                        {
                            "type": "Mutable Default Argument",
                            "severity": "High",
                            "line": node.lineno,
                            "description": f"Function '{node.name}' uses a mutable default argument (list/dict/set), which is shared across calls.",
                            "suggestion": "Use None as the default value and initialize the container inside the function body.",
                            "code_snippet": _get_line_snippet(lines, node.lineno),
                            "source": "Python AST",
                        }
                    )

        # Constant conditions
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            errors.append(
                {
                    "type": "Constant Condition",
                    "severity": "Low",
                    "line": node.lineno,
                    "description": f"Condition is always {node.test.value}, making one branch redundant.",
                    "suggestion": "Replace with a real condition or simplify the code by removing the dead branch.",
                    "code_snippet": _get_line_snippet(lines, node.lineno),
                    "source": "Python AST",
                }
            )

        # Self-comparison like x == x
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            right = node.comparators[0]
            if ast.dump(node.left) == ast.dump(right) and isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.Gt, ast.Is)):
                errors.append(
                    {
                        "type": "Suspicious Comparison",
                        "severity": "Medium",
                        "line": node.lineno,
                        "description": "Expression compares a value with itself, which is usually a typo or logic mistake.",
                        "suggestion": "Double-check the variable names on both sides of the comparison.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "Python AST",
                    }
                )

            # Using `is` / `is not` with strings or numbers
            if isinstance(op, (ast.Is, ast.IsNot)):
                if isinstance(right, ast.Constant) and isinstance(right.value, (int, float, str, bytes)) and not isinstance(right.value, bool):
                    errors.append(
                        {
                            "type": "Identity Comparison With Literal",
                            "severity": "Medium",
                            "line": node.lineno,
                            "description": "Using 'is' / 'is not' with a literal value checks object identity instead of equality.",
                            "suggestion": "Use '==' or '!=' for numbers, strings, and bytes. Reserve 'is' for None/True/False.",
                            "code_snippet": _get_line_snippet(lines, node.lineno),
                            "source": "Python AST",
                        }
                    )

        # Infinite loop heuristic: while True without break/return/raise
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
            has_exit = any(isinstance(sub, (ast.Break, ast.Return, ast.Raise)) for sub in ast.walk(node))
            if not has_exit:
                errors.append(
                    {
                        "type": "Potential Infinite Loop",
                        "severity": "High",
                        "line": node.lineno,
                        "description": "Loop 'while True:' has no break, return, or raise statement and may run forever.",
                        "suggestion": "Add a clear exit condition with break/return or use a bounded condition.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "Python AST",
                    }
                )

        # Modifying a list while iterating directly over it
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
            iter_name = node.iter.id
            for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == iter_name
                    and sub.func.attr in ("remove", "pop", "append", "clear", "insert")
                ):
                    errors.append(
                        {
                            "type": "Mutating Sequence During Iteration",
                            "severity": "High",
                            "line": sub.lineno,
                            "description": f"Calling '{iter_name}.{sub.func.attr}()' while iterating over '{iter_name}' can skip elements or cause bugs.",
                            "suggestion": f"Iterate over a copy (e.g., for item in {iter_name}.copy():) or build a new list with a comprehension.",
                            "code_snippet": _get_line_snippet(lines, sub.lineno),
                            "source": "Python AST",
                        }
                    )
                    break

    # Deduplicate by (type, line)
    unique: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int]] = set()
    for err in errors:
        key = (err["type"], int(err.get("line") or 0))
        if key not in seen:
            seen.add(key)
            unique.append(err)

    unique.sort(key=lambda item: (item.get("line") or 0, item.get("type", "")))
    return {"syntax_valid": True, "errors": unique, "tree": tree}


def _compute_nesting_depth(node: ast.AST, current: int = 0) -> int:
    max_depth = current
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
            max_depth = max(max_depth, _compute_nesting_depth(child, current + 1))
        else:
            max_depth = max(max_depth, _compute_nesting_depth(child, current))
    return max_depth


def check_quality_ast(code: str, tree: Optional[ast.AST] = None) -> List[Dict[str, Any]]:
    """Perform AST and formatting quality checks."""
    lines = code.splitlines()
    issues: List[Dict[str, Any]] = []

    # Line-level checks (work even if AST fails)
    for idx, line in enumerate(lines, start=1):
        if "\t" in line:
            issues.append(
                {
                    "category": "Indentation",
                    "severity": "Medium",
                    "line": idx,
                    "code": "IND-TAB",
                    "description": "Tab character used for indentation instead of 4 spaces (PEP 8).",
                    "recommendation": "Replace tabs with 4 spaces.",
                    "source": "AST Quality",
                }
            )
        if len(line) > MAX_LINE_LENGTH:
            issues.append(
                {
                    "category": "Readability",
                    "severity": "Low",
                    "line": idx,
                    "code": "LINE-LEN",
                    "description": f"Line is {len(line)} characters long (recommended max {MAX_LINE_LENGTH}).",
                    "recommendation": "Wrap long lines using parentheses or break into helper variables.",
                    "source": "AST Quality",
                }
            )

    if tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return issues

    # Naming, docstrings, function length, nesting depth
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not (node.name.startswith("__") and node.name.endswith("__")) and not SNAKE_CASE_RE.match(node.name):
                issues.append(
                    {
                        "category": "Naming",
                        "severity": "Low",
                        "line": node.lineno,
                        "code": "NAME-FUNC",
                        "description": f"Function '{node.name}' does not follow snake_case naming convention.",
                        "recommendation": "Rename the function using lowercase letters and underscores (PEP 8).",
                        "source": "AST Quality",
                    }
                )
            if not ast.get_docstring(node) and not node.name.startswith("_"):
                issues.append(
                    {
                        "category": "Documentation",
                        "severity": "Low",
                        "line": node.lineno,
                        "code": "DOC-FUNC",
                        "description": f"Function '{node.name}' is missing a docstring.",
                        "recommendation": "Add a brief docstring explaining parameters and return value.",
                        "source": "AST Quality",
                    }
                )
            end_line = getattr(node, "end_lineno", node.lineno)
            length = end_line - node.lineno + 1
            if length > MAX_FUNCTION_LINES:
                issues.append(
                    {
                        "category": "Readability",
                        "severity": "Medium",
                        "line": node.lineno,
                        "code": "FUNC-LEN",
                        "description": f"Function '{node.name}' is {length} lines long (recommended max {MAX_FUNCTION_LINES}).",
                        "recommendation": "Split it into smaller, single-purpose helper functions.",
                        "source": "AST Quality",
                    }
                )
            depth = _compute_nesting_depth(node)
            if depth >= MAX_NESTING_DEPTH:
                issues.append(
                    {
                        "category": "Readability",
                        "severity": "Medium",
                        "line": node.lineno,
                        "code": "NEST-DEPTH",
                        "description": f"Function '{node.name}' has nesting depth {depth}, making it harder to follow.",
                        "recommendation": "Use early returns or extract nested blocks into helper functions.",
                        "source": "AST Quality",
                    }
                )
        elif isinstance(node, ast.ClassDef):
            if not PASCAL_CASE_RE.match(node.name):
                issues.append(
                    {
                        "category": "Naming",
                        "severity": "Low",
                        "line": node.lineno,
                        "code": "NAME-CLASS",
                        "description": f"Class '{node.name}' does not follow PascalCase naming convention.",
                        "recommendation": "Rename the class in PascalCase (e.g., UserProfile).",
                        "source": "AST Quality",
                    }
                )
            if not ast.get_docstring(node):
                issues.append(
                    {
                        "category": "Documentation",
                        "severity": "Low",
                        "line": node.lineno,
                        "code": "DOC-CLASS",
                        "description": f"Class '{node.name}' is missing a docstring.",
                        "recommendation": "Add a concise class docstring describing its responsibility.",
                        "source": "AST Quality",
                    }
                )

    # Module-level variable naming
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and len(target.id) == 1 and target.id not in ("_", "i", "j", "k", "x", "y"):
                        issues.append(
                            {
                                "category": "Naming",
                                "severity": "Low",
                                "line": stmt.lineno,
                                "code": "NAME-VAR",
                                "description": f"Single-letter variable '{target.id}' is not descriptive.",
                                "recommendation": "Choose a meaningful variable name that explains what it holds.",
                                "source": "AST Quality",
                            }
                        )
                    elif isinstance(target, ast.Name):
                        if not (SNAKE_CASE_RE.match(target.id) or UPPER_CASE_RE.match(target.id)):
                            issues.append(
                                {
                                    "category": "Naming",
                                    "severity": "Low",
                                    "line": stmt.lineno,
                                    "code": "NAME-VAR",
                                    "description": f"Variable '{target.id}' does not follow snake_case or UPPER_CASE convention.",
                                    "recommendation": "Use snake_case for variables and UPPER_CASE for constants.",
                                    "source": "AST Quality",
                                }
                            )

    # Duplicate function body detection
    seen_bodies: Dict[str, Tuple[str, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(node.body) >= 2:
            body_sig = "|".join(ast.dump(s) for s in node.body)
            if body_sig in seen_bodies:
                orig_name, orig_line = seen_bodies[body_sig]
                issues.append(
                    {
                        "category": "Duplicate Code",
                        "severity": "Medium",
                        "line": node.lineno,
                        "code": "DUP-FUNC",
                        "description": f"Function '{node.name}' duplicates the exact logic of '{orig_name}' (line {orig_line}).",
                        "recommendation": "Consolidate duplicate logic into a single reusable function.",
                        "source": "AST Quality",
                    }
                )
            else:
                seen_bodies[body_sig] = (node.name, node.lineno)

    return issues


def _write_temp_py(code: str, tmpdir: str) -> str:
    path = Path(tmpdir) / "submitted_code.py"
    path.write_text(code, encoding="utf-8")
    return str(path)


def run_flake8(code: str, timeout: int = 20) -> Dict[str, Any]:
    """Run Flake8 on submitted Python code inside a temporary directory."""
    findings: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        target = _write_temp_py(code, tmpdir)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "flake8", "--max-line-length=100", "--format=%(row)d|%(col)d|%(code)s|%(text)s", target],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError:
            return {"available": False, "issues": [], "error": "Flake8 is not installed."}
        except subprocess.TimeoutExpired:
            return {"available": False, "issues": [], "error": "Flake8 timed out."}

        for raw in (proc.stdout or "").splitlines():
            parts = raw.split("|", 3)
            if len(parts) == 4:
                row_str, _col, code_id, text = parts
                line = int(row_str) if row_str.isdigit() else 1
                category = "Standard Violation"
                severity = "Low"
                if code_id.startswith("F"):
                    category = "Code Issue"
                    severity = "High" if code_id in ("F821", "F822", "F823") else "Medium"
                elif code_id.startswith("E9"):
                    category = "Syntax"
                    severity = "Critical"
                elif code_id.startswith("W"):
                    category = "Style"
                    severity = "Low"
                elif code_id.startswith("E1"):
                    category = "Indentation"
                    severity = "Medium"
                findings.append(
                    {
                        "category": category,
                        "severity": severity,
                        "line": line,
                        "code": code_id,
                        "description": text.strip(),
                        "recommendation": f"Resolve Flake8 rule {code_id} following PEP 8 guidelines.",
                        "source": "Flake8",
                    }
                )
        if proc.returncode not in (0, 1) and proc.stderr:
            return {"available": True, "issues": findings, "error": proc.stderr.strip()[:240]}
        return {"available": True, "issues": findings, "error": None}


def run_pylint(code: str, timeout: int = 25) -> Dict[str, Any]:
    """Run Pylint on submitted Python code inside a temporary directory."""
    findings: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        target = _write_temp_py(code, tmpdir)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pylint",
                    "--output-format=json",
                    "--score=n",
                    "--max-line-length=100",
                    "--disable=import-error,no-name-in-module",
                    target,
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError:
            return {"available": False, "issues": [], "error": "Pylint is not installed."}
        except subprocess.TimeoutExpired:
            return {"available": False, "issues": [], "error": "Pylint timed out."}

        output = (proc.stdout or "").strip()
        if output:
            try:
                items = json.loads(output)
                if isinstance(items, list):
                    sev_map = {
                        "fatal": "Critical",
                        "error": "High",
                        "warning": "Medium",
                        "refactor": "Low",
                        "convention": "Low",
                        "info": "Low",
                    }
                    for item in items:
                        msg_type = str(item.get("type", "convention")).lower()
                        findings.append(
                            {
                                "category": msg_type.title(),
                                "severity": sev_map.get(msg_type, "Low"),
                                "line": int(item.get("line") or 1),
                                "code": str(item.get("message-id") or item.get("symbol") or "PYL"),
                                "description": str(item.get("message") or "").strip(),
                                "recommendation": f"Fix Pylint symbol '{item.get('symbol', 'style')}' to improve maintainability.",
                                "source": "Pylint",
                            }
                        )
            except json.JSONDecodeError:
                return {"available": True, "issues": [], "error": "Could not parse Pylint JSON output."}

        return {"available": True, "issues": findings, "error": None}


def _detect_ast_security_issues(code: str) -> List[Dict[str, Any]]:
    """Supplemental AST security rules for common vulnerabilities."""
    issues: List[Dict[str, Any]] = []
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return issues

    dynamic_sql_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            is_dynamic_expr = isinstance(node.value, (ast.JoinedStr, ast.BinOp)) or (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "format"
            )
            if is_dynamic_expr:
                val_dump = ast.dump(node.value).lower()
                if any(kw in val_dump for kw in ("select ", "insert ", "update ", "delete ")):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            dynamic_sql_vars.add(target.id)

    for node in ast.walk(tree):
        # Hardcoded secret assignments
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and SECRET_NAME_RE.search(target.id):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and len(node.value.value) >= 4:
                        issues.append(
                            {
                                "issue": f"Hardcoded credential in variable '{target.id}'",
                                "severity": "High",
                                "line": node.lineno,
                                "code": "SEC-HARDCODED-SECRET",
                                "explanation": "Storing passwords, API keys, or tokens directly in source code risks leaking them in Git or logs.",
                                "mitigation": "Move secrets to environment variables (os.getenv) or a secrets manager / .env file.",
                                "code_snippet": _get_line_snippet(lines, node.lineno),
                                "source": "AST Security",
                            }
                        )

        # Dangerous calls
        if isinstance(node, ast.Call):
            call_name = ""
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                parent = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                call_name = f"{parent}.{node.func.attr}" if parent else node.func.attr

            if call_name in ("eval", "exec"):
                issues.append(
                    {
                        "issue": f"Unsafe dynamic execution using '{call_name}()'",
                        "severity": "Critical",
                        "line": node.lineno,
                        "code": "SEC-DYN-EXEC",
                        "explanation": f"Calling '{call_name}()' on untrusted input allows arbitrary code execution (RCE).",
                        "mitigation": "Avoid eval/exec; use ast.literal_eval() for safe data parsing or explicit dispatch logic.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "AST Security",
                    }
                )
            elif call_name == "os.system":
                issues.append(
                    {
                        "issue": "Command injection risk via 'os.system()'",
                        "severity": "High",
                        "line": node.lineno,
                        "code": "SEC-OS-SYSTEM",
                        "explanation": "os.system() invokes a shell and is vulnerable to command injection when input is concatenated.",
                        "mitigation": "Use subprocess.run([...], shell=False) with a list of validated arguments.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "AST Security",
                    }
                )
            elif call_name.startswith("subprocess.") and any(
                kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                issues.append(
                    {
                        "issue": f"Shell injection risk: '{call_name}(..., shell=True)'",
                        "severity": "High",
                        "line": node.lineno,
                        "code": "SEC-SHELL-TRUE",
                        "explanation": "Running subprocess with shell=True enables shell metacharacter injection.",
                        "mitigation": "Pass command arguments as a list and set shell=False.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "AST Security",
                    }
                )
            elif call_name.endswith(".execute") and node.args:
                first_arg = node.args[0]
                is_dynamic_sql = (
                    isinstance(first_arg, (ast.JoinedStr, ast.BinOp))
                    or (isinstance(first_arg, ast.Name) and first_arg.id in dynamic_sql_vars)
                    or (
                        isinstance(first_arg, ast.Call)
                        and isinstance(first_arg.func, ast.Attribute)
                        and first_arg.func.attr == "format"
                    )
                )
                if is_dynamic_sql:
                    issues.append(
                        {
                            "issue": "Potential SQL Injection in dynamic query",
                            "severity": "Critical",
                            "line": node.lineno,
                            "code": "SEC-SQLI",
                            "explanation": "Building SQL queries with f-strings, '+', or .format() lets attackers inject arbitrary SQL.",
                            "mitigation": "Use parameterized queries with placeholders, e.g., cursor.execute('SELECT * FROM users WHERE name = ?', (name,)).",
                            "code_snippet": _get_line_snippet(lines, node.lineno),
                            "source": "AST Security",
                        }
                    )
            elif call_name in ("pickle.load", "pickle.loads"):
                issues.append(
                    {
                        "issue": f"Insecure deserialization via '{call_name}()'",
                        "severity": "High",
                        "line": node.lineno,
                        "code": "SEC-PICKLE",
                        "explanation": "Unpickling untrusted data can execute arbitrary code.",
                        "mitigation": "Use JSON or another safe serialization format for untrusted inputs.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "AST Security",
                    }
                )
            elif call_name in ("hashlib.md5", "hashlib.sha1"):
                issues.append(
                    {
                        "issue": f"Weak cryptographic hash '{call_name}()'",
                        "severity": "Medium",
                        "line": node.lineno,
                        "code": "SEC-WEAK-HASH",
                        "explanation": "MD5 and SHA-1 are vulnerable to collision attacks and unsafe for passwords or integrity verification.",
                        "mitigation": "Use hashlib.sha256() for digests or bcrypt/argon2/pbkdf2_hmac for passwords.",
                        "code_snippet": _get_line_snippet(lines, node.lineno),
                        "source": "AST Security",
                    }
                )
    return issues


def run_bandit(code: str, timeout: int = 25) -> Dict[str, Any]:
    """Run Bandit security scanner combined with AST security checks."""
    findings: List[Dict[str, Any]] = []
    bandit_available = True
    bandit_error: Optional[str] = None
    lines = code.splitlines()

    with tempfile.TemporaryDirectory() as tmpdir:
        target = _write_temp_py(code, tmpdir)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "bandit", "-f", "json", "-q", target],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = (proc.stdout or "").strip()
            if output:
                data = json.loads(output)
                for item in data.get("results", []):
                    sev_raw = str(item.get("issue_severity", "LOW")).title()
                    line = int(item.get("line_number") or 1)
                    test_id = str(item.get("test_id") or "B000")
                    issue_text = str(item.get("issue_text") or "Security issue detected.").strip()
                    more_info = str(item.get("more_info") or "").strip()
                    mitigation = (
                        f"Review Bandit rule {test_id} and apply secure coding practices."
                        + (f" Reference: {more_info}" if more_info else "")
                    )
                    findings.append(
                        {
                            "issue": f"{test_id}: {issue_text}",
                            "severity": sev_raw,
                            "line": line,
                            "code": test_id,
                            "explanation": f"{issue_text} (Confidence: {str(item.get('issue_confidence', 'MEDIUM')).title()}).",
                            "mitigation": mitigation,
                            "code_snippet": _get_line_snippet(lines, line),
                            "source": "Bandit",
                        }
                    )
        except FileNotFoundError:
            bandit_available = False
            bandit_error = "Bandit is not installed."
        except subprocess.TimeoutExpired:
            bandit_available = False
            bandit_error = "Bandit timed out."
        except json.JSONDecodeError:
            bandit_error = "Could not parse Bandit JSON output."

    # Merge supplemental AST security checks without duplicating same line/type
    ast_sec = _detect_ast_security_issues(code)
    existing_keys = {(f["line"], f["source"], f["code"]) for f in findings}
    covered_lines_bandit = {(f["line"], f["code"]) for f in findings}
    for sec in ast_sec:
        # Avoid redundant noise if Bandit already flagged the exact same line with equivalent rule
        line = sec["line"]
        if sec["code"] == "SEC-DYN-EXEC" and any(l == line and c in ("B307", "B102") for l, c in covered_lines_bandit):
            continue
        if sec["code"] == "SEC-OS-SYSTEM" and any(l == line and c in ("B605", "B607") for l, c in covered_lines_bandit):
            continue
        if sec["code"] == "SEC-SHELL-TRUE" and any(l == line and c == "B602" for l, c in covered_lines_bandit):
            continue
        if sec["code"] == "SEC-PICKLE" and any(l == line and c == "B301" for l, c in covered_lines_bandit):
            continue
        if sec["code"] == "SEC-WEAK-HASH" and any(l == line and c in ("B324", "B303") for l, c in covered_lines_bandit):
            continue
        if sec["code"] == "SEC-SQLI" and any(l == line and c == "B608" for l, c in covered_lines_bandit):
            continue
        key = (sec["line"], sec["source"], sec["code"])
        if key not in existing_keys:
            findings.append(sec)

    sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    findings.sort(key=lambda item: (sev_rank.get(item.get("severity", "Low"), 4), item.get("line", 0)))

    return {"available": bandit_available, "issues": findings, "error": bandit_error}


def apply_local_safe_improvements(code: str) -> Tuple[str, List[str]]:
    """Apply conservative, behavior-preserving local style and safety cleanups."""
    changes: List[str] = []
    updated = code.replace("\r\n", "\n")

    if "\t" in updated:
        updated = updated.replace("\t", "    ")
        changes.append("Converted tab indentation to 4 spaces (PEP 8).")

    lines = updated.splitlines()
    trimmed = [line.rstrip() for line in lines]
    if trimmed != lines:
        changes.append("Removed trailing whitespace from lines.")
    lines = trimmed

    # Normalize safe PEP 8 patterns line-by-line (skipping comments)
    new_lines: List[str] = []
    replaced_none_eq = False
    replaced_bare_except = False
    for line in lines:
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            if re.search(r"==\s*None\b", line):
                line = re.sub(r"==\s*None\b", "is None", line)
                replaced_none_eq = True
            if re.search(r"!=\s*None\b", line):
                line = re.sub(r"!=\s*None\b", "is not None", line)
                replaced_none_eq = True
            if re.match(r"^\s*except\s*:\s*(#.*)?$", line):
                indent = line[: len(line) - len(stripped)]
                comment = ""
                if "#" in stripped:
                    comment = "  " + stripped[stripped.index("#") :]
                line = f"{indent}except Exception as exc:{comment}"
                replaced_bare_except = True
        new_lines.append(line)

    if replaced_none_eq:
        changes.append("Replaced '== None' / '!= None' with idiomatic 'is None' / 'is not None'.")
    if replaced_bare_except:
        changes.append("Replaced bare 'except:' with 'except Exception as exc:' to avoid catching system exits.")

    # Collapse 3+ consecutive blank lines down to 2
    collapsed: List[str] = []
    blank_run = 0
    collapsed_flag = False
    for line in new_lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                collapsed.append(line)
            else:
                collapsed_flag = True
        else:
            blank_run = 0
            collapsed.append(line)
    if collapsed_flag:
        changes.append("Collapsed excessive consecutive blank lines to comply with PEP 8.")

    result = "\n".join(collapsed)
    if result and not result.endswith("\n"):
        result += "\n"
        if not code.endswith("\n"):
            changes.append("Added missing final newline at end of file.")

    return result, changes
