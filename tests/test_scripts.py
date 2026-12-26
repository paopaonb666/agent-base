"""scripts/ 目录功能脚本的导入性回归守卫（脚本语法与依赖完整性）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_nightly_and_ingest_scripts_importable() -> None:
    """夜间批脚本与摄取脚本必须可导入（回归守卫：脚本语法/依赖完整）。"""
    for name in ("memory_nightly_capture", "kb_ingest"):
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


def test_sql_injection_audit_script_importable_and_detects_bad_fstring() -> None:
    """SQL 注入审计锁（WP4 条目 127）：脚本可导入、仓库通过、坏样例被拦截。"""
    spec = importlib.util.spec_from_file_location(
        "audit_sql_injection", _SCRIPTS / "audit_sql_injection.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["audit_sql_injection"] = module
    spec.loader.exec_module(module)
    assert module.scan_source("sql = f'SELECT * FROM t WHERE id = {user_id}'")
    assert not module.scan_source("sql = f'SELECT {self._COLUMNS} FROM t WHERE id = %s'")
    assert module.scan_paths([_SCRIPTS.parent / "src", _SCRIPTS.parent / "packages"]) == []
