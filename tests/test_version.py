"""版本单源校验：agent_base.__version__ 必须与 pyproject.toml 一致。"""

import tomllib
from pathlib import Path

import agent_base


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as fh:
        data = tomllib.load(fh)
    assert agent_base.__version__ == data["project"]["version"]
