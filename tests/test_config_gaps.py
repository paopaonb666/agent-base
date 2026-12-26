"""config 校验器与归位逻辑的缺陷猎捕回归锁（批次 1，2026-11-22，账本 F1-F10）。

十条全部来自全新上下文对抗审查的实测验证后转正：

- F1 ``llm_fast`` 节名按节传参被 ``llm_`` 前缀劫持——整个快档配置静默丢弃
  （"llm_fast" 匹配 "llm_" 前缀，inner="fast" 塞进 LlmSettings 被
  ``extra="ignore"`` 吞掉；未配置时快档调用方静默回落主力模型）；
- F2 契约键 ``LLM_HEALTH_PROBE_MODEL``（.env.example:294）被静默吞——
  正确键是 HEALTH_PROBE_MODEL，契约文件与消费方失配；
- F3 节实例作为 init 参数时，同节任意 env 变量把它整体替换（违反
  "init > env > dotenv" 自述优先级）；
- F4 浮点时长校验接受 ``+inf``——工具池挂钟预算可被配置成永不超时；
- F5 ``CHECKPOINTER_SQLITE_PATH=""`` 通过启动——静默退化一次性临时库；
- F6 ``AGENT_MODULES=[]`` 显式空清单静默接受——服务零模块启动；
- F7 docstring 声称支持点号形式 ``Settings(**{"memory.enabled": ...})``，
  实际静默丢弃；
- F8 宿主继承的 ``ENV`` 变量（POSIX 登录 shell 惯例 ``ENV=~/.bashrc``）
  被当作自身契约字段校验并拒绝启动；
- F9 ``LLM_PROVIDER`` 与默认 ``LLM_BASE_URL`` 无交叉校验——provider 换了
  base_url 静默留在 deepseek 端点，直到首次调用才 401；
- F10 空字符串 env 值对 bool/int/float 字段直接崩溃（docker compose 惯用
  ``MEMORY_ENABLED=`` 空值形态）。
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agent_base.core.config import MemorySettings, Settings


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


# ── F1：llm_fast 节名劫持 ─────────────────────────────────────────────


def test_config_gap_llm_fast_section_kwarg_not_hijacked() -> None:
    """F1：按节名传 dict 必须落入 LlmFastSettings，不得被 llm_ 前缀吞掉。"""
    s = _settings(
        llm_fast={"base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4.5-flash"}
    )
    assert s.llm_fast.base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert s.llm_fast.model == "glm-4.5-flash"


# ── F2：契约键失配 ───────────────────────────────────────────────────


def test_config_gap_legacy_health_probe_contract_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """F2：.env.example 声明的 LLM_HEALTH_PROBE_MODEL 必须生效。"""
    monkeypatch.setenv("LLM_HEALTH_PROBE_MODEL", "true")
    s = _settings()
    assert s.observability.health_probe_model is True


def test_config_gap_env_example_contract_key_alignment() -> None:
    """F2（契约面）：.env.example 不再声明死键（注释提及旧键不算声明）。"""
    import re
    from pathlib import Path

    text = Path(".env.example").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^LLM_HEALTH_PROBE_MODEL\s*=", text)
    assert re.search(r"(?m)^HEALTH_PROBE_MODEL\s*=", text)


# ── F3：节实例被 env 整体替换 ────────────────────────────────────────


def test_config_gap_section_instance_wins_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """F3：init 传入节实例时，env 不得整体替换——init 显式字段必胜。"""
    monkeypatch.setenv("MEMORY_RECALL_TOP_K", "3")
    s = _settings(memory=MemorySettings(enabled=False, recall_top_k=1))
    assert s.memory.enabled is False
    assert s.memory.recall_top_k == 1


# ── F4：inf 时长 ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tool_timeout_seconds": float("inf")},
        {"search_timeout_seconds": float("inf")},
        {"redis_socket_timeout_seconds": float("inf")},
        {"memory_embedding_timeout_seconds": float("inf")},
    ],
)
def test_config_gap_infinite_durations_rejected(kwargs: dict[str, Any]) -> None:
    """F4：非有限时长必须拒绝（挂钟预算不得被配置成永不超时）。"""
    with pytest.raises(ValidationError):
        _settings(**kwargs)


# ── F5：sqlite 后端与路径（ADR-016 移除 sqlite 后端后改写） ──────────


def test_config_gap_sqlite_backend_rejected_with_migration_hint() -> None:
    """F5（改写）：sqlite 不再是合法 backend——报错必须带迁移指引（ADR-016）。

    原用例断言 ``CHECKPOINTER_SQLITE_PATH=""`` 被拒绝（账本 F5）；该字段
    随 sqlite 后端移除，"未知字段被 ignore" 会让旧断言静默失去意义，改为
    锁定新契约：``backend="sqlite"`` 抛 ValidationError 且文案带迁移指引。
    """
    with pytest.raises(ValidationError) as exc_info:
        _settings(checkpointer={"backend": "sqlite"})
    message = str(exc_info.value)
    assert "removed in ADR-016" in message
    assert "CHECKPOINTER_BACKEND=mysql" in message
    assert "not migrated" in message
    # 旧字段 CHECKPOINTER_SQLITE_PATH：字段已删除，传了也被 ignore（不再生效）。
    settings = _settings(checkpointer={"backend": "mysql", "sqlite_path": ""})
    assert not hasattr(settings.checkpointer, "sqlite_path")


# ── F6：空模块清单 ───────────────────────────────────────────────────


def test_config_gap_empty_agent_modules_rejected() -> None:
    """F6：显式空模块清单必须启动期报错（零模块服务必然每请求失败）。"""
    with pytest.raises(ValidationError):
        _settings(agent_modules=[])


# ── F7：点号键 ───────────────────────────────────────────────────────


def test_config_gap_dotted_section_kwargs_reach_sections() -> None:
    """F7：docstring 点名的点号形式必须生效，不得静默丢弃。"""
    s = Settings(_env_file=None, llm_api_key="k", **{"memory.enabled": False})
    assert s.memory.enabled is False


# ── F8：宿主 ENV 变量 ────────────────────────────────────────────────


def test_config_gap_host_env_variable_not_consumed(monkeypatch: pytest.MonkeyPatch) -> None:
    """F8：宿主继承的 ENV（登录 shell 惯例 ~/.bashrc）不得被当作契约字段。"""
    monkeypatch.setenv("ENV", "/root/.bashrc")
    s = _settings()
    assert s.env == "development"


# ── F9：provider 与 base_url 交叉 ────────────────────────────────────


def test_config_gap_provider_without_matching_base_url_rejected() -> None:
    """F9：provider 换了但 base_url 仍是 deepseek 默认 → 启动期报错。"""
    with pytest.raises(ValidationError):
        _settings(llm={"provider": "zhipu"})
    # 显式 base_url 正常通过。
    s = _settings(llm={"provider": "zhipu", "base_url": "https://open.bigmodel.cn/api/paas/v4"})
    assert s.llm.provider == "zhipu"


# ── F10：空字符串 env 值 ─────────────────────────────────────────────


def test_config_gap_empty_env_values_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """F10：空值 = 未设置（docker compose 惯例），不得让标量字段崩溃。"""
    monkeypatch.setenv("MEMORY_RECALL_TOP_K", "")
    monkeypatch.setenv("AGENT_MODULES", "")
    s = _settings()
    assert s.memory.recall_top_k == 6
    assert s.agent_modules == ["chat"]
