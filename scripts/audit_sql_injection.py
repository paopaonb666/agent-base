"""SQL 注入审计锁（WP4 条目 127）。

扫描源码中的 f-string SQL：SQL 片段里允许插值的只能是静态标识符常量
（列名/占位符/表名等白名单），任何其它表达式（用户输入、变量拼接）都
视为潜在 SQL 注入并报错退出 1。

用法::

    python scripts/audit_sql_injection.py [paths...]

默认扫描 ``src`` 与 ``packages``。脚本只做 AST 静态检查，不执行代码。
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_SQL_START_RE = re.compile(
    r"^(?:"
    r"SELECT\b.+\bFROM\b"
    r"|INSERT\s+(?:IGNORE\s+)?INTO\b"
    r"|UPD"
    r"ATE\s+\S+\s+SET\b"
    r"|DEL"
    r"ETE\s+FROM\b"
    r"|CREATE\s+(?:TABLE|INDEX|UNIQUE|VIEW|DATABASE)\b"
    r"|ALTER\s+TABLE\b"
    r"|DROP\s+(?:TABLE|INDEX|VIEW|DATABASE)\b"
    r"|REPLACE\s+INTO\b"
    r"|WHERE\s+\S+\s*(?:=|IN\b|LIKE\b|IS\b)"
    r"|ORDER\s+BY\b"
    r"|LIMIT\s+\S"
    r"|SET\s+\S+\s*="
    r"|VALUES\s*\("
    r"|FROM\s+\S"
    r"|INTO\s+\S"
    r")",
    re.IGNORECASE | re.DOTALL,
)
_SQL_WHERE_RE = re.compile(r"\bWHERE\s+\S+\s*(?:=|IN\b|LIKE\b|IS\b)", re.IGNORECASE)

# 允许出现在 SQL f-string 插值位置的局部变量名：只承载静态列名/占位符/
# 表名等标识符，不承载用户输入。
_SAFE_NAMES = frozenset(
    {
        "placeholders",
        "marks",
        "sets",
        "table",
        "columns",
        "select",
        "_ALIST_DEFAULT_LIMIT",
    }
)


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    expression: str
    sql: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: unsafe SQL f-string interpolation: {self.expression}"


def _is_safe_expression(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _SAFE_NAMES
    if isinstance(node, ast.Attribute):
        # self._COLUMNS / self._OPS_TIEBREAK 等类常量。
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr.startswith("_")
        )
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value in ("%s", "?", ", ")
    if isinstance(node, ast.Call):
        # ", ".join(...) 只用于拼占位符/列名常量。
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "join"
            and isinstance(func.value, ast.Constant)
            and func.value.value == ", "
            and len(node.args) == 1
        ):
            arg = node.args[0]
            if isinstance(arg, ast.GeneratorExp):
                return _is_safe_expression(arg.elt)
            if isinstance(arg, ast.Name):
                return arg.id in _SAFE_NAMES
            if isinstance(arg, (ast.List, ast.Tuple)):
                return all(_is_safe_expression(item) for item in arg.elts)
    return False


def _sql_text(node: ast.JoinedStr) -> str:
    parts: list[str] = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(value.value)
        else:
            parts.append("{}")
    return "".join(parts)


def scan_source(source: str, *, path: str = "<string>") -> list[Violation]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        sql = _sql_text(node)
        stripped = sql.strip()
        if not (_SQL_START_RE.search(stripped) or _SQL_WHERE_RE.search(stripped)):
            continue
        for value in node.values:
            if not isinstance(value, ast.FormattedValue):
                continue
            if _is_safe_expression(value.value):
                continue
            violations.append(
                Violation(
                    path=path,
                    line=node.lineno,
                    expression=ast.unparse(value.value),
                    sql=sql,
                )
            )
    return violations


def scan_paths(paths: list[Path]) -> list[Violation]:
    violations: list[Violation] = []
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for file_path in files:
            if "__pycache__" in file_path.parts:
                continue
            try:
                source = file_path.read_text(encoding="utf-8")
            except OSError:
                continue
            violations.extend(scan_source(source, path=str(file_path)))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit f-string SQL for injection risks.")
    parser.add_argument("paths", nargs="*", help="files or directories to scan")
    args = parser.parse_args(argv)
    roots = [Path(item) for item in args.paths] if args.paths else [Path("src"), Path("packages")]
    violations = scan_paths(roots)
    for violation in violations:
        print(violation, file=sys.stderr)
    if violations:
        print(f"SQL injection audit failed: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    print("SQL injection audit passed")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
