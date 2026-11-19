"""scripts/ 目录功能脚本的导入性回归守卫（脚本语法与依赖完整性）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_nightly_and_ingest_scripts_importable() -> None:
    """夜间批脚本与摄取脚本必须可导入（回归守卫：脚本语法/依赖完整）。"""
    for name in ("memory_nightly_capture", "kb_ingest"):
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
