"""长任务路由（ADR-014 决策 9）的测试：规则判定 + invoke 路由集成。

UI 默认发 mode=auto：挖掘意图 → miner 图（thread 命名空间仍是请求模块，
决策 5）；普通问题 → chat；miner 缺席静默降级；mode=chat 显式绕过。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.task_routing import is_long_task
from agent_base.entrypoints.server import create_app
from agent_base.modules.chat.module import ChatModule
from agent_base.modules.miner.module import module as miner_module
from fakes import ScriptedChatModel

# ─────────────────────── 规则判定 ───────────────────────


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, llm_api_key="k", **overrides)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 正例：挖掘意图（原样本）
        ("挖掘我国的所有万人领军专家，姓名 单位 入选年份 研究领域 职务 导师等", True),
        ("整理第三批万人计划名单", True),
        ("把历届获奖者整理成表格", True),
        ("采集全国高新技术企业名录", True),
        # 正例：修订后的形态（实体名单 + 表格化 / 三字段共现）
        ("帮我抓取全国院士名单，输出成csv", True),
        ("挖出这些学者的姓名、单位、职务、导师", True),
        # 反例：2026-11 真实误伤样本（旧默认正则全部误判为挖掘）
        ("帮我整理一下这个文档的要点，列个清单", False),
        ("不要挖掘名单，就随便聊聊", False),
        ("把这篇小说的人物关系梳理成列表", False),
        ("深入挖掘一下这个角色台词背后的心理，列个数据表", False),
        ("我的姓名和单位是什么来着？帮我看看", False),
        ("无需挖掘，先随便聊聊名单的事", False),
        ("把这段代码里的错误整理出来", False),
        ("帮我生成一张请假条的模板", False),
        # 反例：原样本
        ("挖掘这篇文章的深层含义", False),
        ("你好，今天天气怎么样", False),
        ("帮我写一首关于春天的诗", False),
        ("总结一下今天的会议内容", False),
        ("", False),
    ],
)
def test_is_long_task_classification(text: str, expected: bool) -> None:
    assert is_long_task(text, _settings()) is expected


def test_is_long_task_disabled_switch() -> None:
    settings = _settings(task_routing_enabled=False)
    assert is_long_task("挖掘领军人才名单", settings) is False


def test_routing_patterns_must_be_valid_regex() -> None:
    with pytest.raises(ValidationError, match="TASK_ROUTING_PATTERNS"):
        _settings(task_routing_patterns="(未闭合[括号")


def test_custom_patterns_replace_defaults() -> None:
    settings = _settings(task_routing_patterns=r"挖矿|长时间任务")
    assert is_long_task("启动一个长时间任务", settings) is True
    assert is_long_task("挖掘领军人才名单", settings) is False  # 默认模式已被整体替换


# ─────────────────────── invoke 路由集成 ───────────────────────


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """假搜索工具。"""
    return "[1] 张三入选\n    URL: https://a.edu/x\n    摘要: 结果"


@tool
def web_fetch(url: str, max_length: int = 5000) -> str:
    """假抓取工具。"""
    return "正文：张三 2018 年入选，教授"


def _client(model: Any, tmp_path: Path, *, with_miner: bool = True) -> TestClient:
    modules: dict[str, Any] = {"chat": ChatModule()}
    if with_miner:
        modules["miner"] = miner_module
    runtime = AgentRuntime(
        settings=Settings(
            _env_file=None,
            llm_api_key="sk-test",
            memory_enabled=False,
            miner_artifact_dir=str(tmp_path / "artifacts"),
        ),
        llm=model,
        modules=modules,
        tools=[web_search, web_fetch],
        checkpointer=InMemorySaver(),
    )
    return TestClient(create_app(runtime=runtime))


def _frames(raw: str) -> list[dict[str, Any]]:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = block.split("\n")
        etype = lines[0].removeprefix("event: ")
        events.append({"event": etype, **json.loads(lines[1].removeprefix("data: "))})
    return events


def test_auto_mode_routes_mining_goal_to_miner(tmp_path: Path) -> None:
    """UI 默认（mode=auto）：挖掘目标自动走 miner 管线——plan 事件出现、
    完整跑完五阶段、产物落盘；用户无需切模块。"""
    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三", "year": "2018", "confidence": "高"}),
        ]
    )
    with _client(model, tmp_path) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "挖掘领军人才名单：姓名 单位 入选年份", "mode": "auto"},
        )
        assert resp.status_code == 200
        events = _frames(resp.text)
        assert events[-1]["event"] == "done"
        # plan 事件出现 = 走的是 miner 图（chat 图从不发 plan）
        assert any(e["event"] == "plan" for e in events)
        assert any(e["event"] == "delta" and "挖掘完成" in e.get("content", "") for e in events)
        assert (tmp_path / "artifacts").exists()  # 产物已落盘


def test_auto_mode_keeps_plain_chat_on_chat_graph(tmp_path: Path) -> None:
    """普通问题不误入 miner：直接 chat 回答，无 plan 事件。"""
    model = ScriptedChatModel([AIMessage(content="今天天气不错")])
    with _client(model, tmp_path) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "你好，今天天气怎么样？", "mode": "auto"},
        )
        assert resp.status_code == 200
        events = _frames(resp.text)
        assert events[-1]["event"] == "done"
        assert any(e["event"] == "delta" and "天气" in e.get("content", "") for e in events)
        assert not [e for e in events if e["event"] == "plan"]


def test_auto_mode_degrades_silently_without_miner(tmp_path: Path) -> None:
    """miner 模块缺席：挖掘目标回落 chat（与 planner 同款静默降级）。"""
    model = ScriptedChatModel([AIMessage(content="好的，我们来聊聊这个名单")])
    with _client(model, tmp_path, with_miner=False) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "挖掘领军人才名单", "mode": "auto"},
        )
        assert resp.status_code == 200
        events = _frames(resp.text)
        assert events[-1]["event"] == "done"
        assert not [e for e in events if e["event"] == "plan"]


def test_mode_chat_explicitly_bypasses_routing(tmp_path: Path) -> None:
    """mode=chat 显式绕过：挖掘目标也不进 miner（普通对话出口保留）。"""
    model = ScriptedChatModel([AIMessage(content="收到，我们先聊聊")])
    with _client(model, tmp_path) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "挖掘领军人才名单", "mode": "chat"},
        )
        assert resp.status_code == 200
        events = _frames(resp.text)
        assert not [e for e in events if e["event"] == "plan"]
