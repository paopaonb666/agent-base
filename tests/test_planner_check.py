"""check / replan / synthesize 节点（B4）的单元测试。"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_base.core.config import Settings
from agent_base.core.contracts import ModuleContext
from agent_base.modules.planner.nodes_check import (
    make_check_node,
    make_replan_node,
    make_synthesize_node,
    route_after_check,
)
from fakes import ScriptedChatModel


def _ctx(model: Any, **planner: Any) -> ModuleContext:
    kwargs: dict[str, Any] = {"llm_api_key": "k", "memory_enabled": False, **planner}
    return ModuleContext(settings=Settings(**kwargs), llm=model, checkpointer=None, tools=[])


def _task(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": 1,
        "goal": "g",
        "status": "done",
        "summary": "有产出",
        "attempts": 1,
    }
    base.update(overrides)
    return base


def _state(tasks: list[dict[str, Any]], cursor: int = 0, replans: int = 0) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content="总目标")],
        "tasks": tasks,
        "cursor": cursor,
        "replans": replans,
    }


async def test_empty_summary_done_fails_gate() -> None:
    # 目录 #47：重试预算（attempts=2）耗尽后仍空 → failed 进 replan 路径。
    node = make_check_node(_ctx(ScriptedChatModel([])))
    result = await node(_state([_task(summary="   ", attempts=2)]), {"configurable": {}})
    assert result["tasks"][0]["status"] == "failed"
    assert result["tasks"][0]["summary"] == "输出为空"


async def test_empty_summary_retries_in_place_first() -> None:
    """回归（目录 #47）：空输出先原地重试一次（revert 回 pending）——模型
    一次空产出不再直接触发整轮 replan（新计划 + 重执行剩余全量）。"""
    node = make_check_node(_ctx(ScriptedChatModel([])))
    result = await node(_state([_task(summary="   ")]), {"configurable": {}})
    assert result["tasks"][0]["status"] == "pending", "未原地重试（#47 复发）"
    assert result["cursor"] == 0, "重试应回到同一子任务"
    assert int(result["tasks"][0].get("attempts") or 0) == 1


async def test_min_summary_chars_gate() -> None:
    node = make_check_node(_ctx(ScriptedChatModel([]), planner_min_summary_chars=10))
    result = await node(_state([_task(summary="太短", attempts=2)]), {"configurable": {}})
    assert result["tasks"][0]["status"] == "failed"
    assert "不足" in result["tasks"][0]["summary"]


async def test_check_advances_cursor_to_next_pending() -> None:
    tasks = [_task(id=1, status="done"), _task(id=2, status="pending"), _task(id=3, status="done")]
    node = make_check_node(_ctx(ScriptedChatModel([])))
    result = await node(_state(tasks, cursor=0), {"configurable": {}})
    assert result["cursor"] == 1


async def test_route_priorities() -> None:
    route = route_after_check(_ctx(ScriptedChatModel([])))
    failed = _task(status="failed")
    pending = _task(id=2, status="pending")
    assert route(_state([failed])) == "replan"  # failed 且预算未耗尽
    assert route(_state([failed], replans=2)) == "synthesize"  # replan 预算耗尽
    assert route(_state([_task(), pending])) == "execute"  # 有 pending
    assert route(_state([_task()])) == "synthesize"  # 全部完成


async def test_replan_merges_done_and_new_pending() -> None:
    model = ScriptedChatModel([AIMessage(content='[{"id": 1, "goal": "重试 A"}]')])
    node = make_replan_node(_ctx(model))
    tasks = [
        _task(id=1, status="done", goal="已完成"),
        _task(id=2, status="failed", goal="失败项", summary="工具轮数耗尽"),
    ]
    result = await node(_state(tasks, cursor=1), {"configurable": {}})
    merged = result["tasks"]
    assert merged[0]["goal"] == "已完成" and merged[0]["status"] == "done"
    assert merged[1]["goal"] == "重试 A" and merged[1]["status"] == "pending"
    assert result["cursor"] == 1
    assert result["replans"] == 1


async def test_replan_parse_failure_falls_back_to_failed_goal() -> None:
    model = ScriptedChatModel([AIMessage(content="无法解析")])
    node = make_replan_node(_ctx(model))
    tasks = [_task(id=2, status="failed", goal="失败项")]
    result = await node(_state(tasks), {"configurable": {}})
    assert result["tasks"][0]["goal"] == "失败项"
    assert result["tasks"][0]["status"] == "pending"


async def test_synthesize_sends_only_plan_and_goal() -> None:
    """回归（目录 #4）：synthesize 只发 plan 摘要 + 原始 goal——执行历史
    （含全部工具全文）对综合是纯浪费；恒定段前置、变量段贴尾。"""
    model = ScriptedChatModel([AIMessage(content="综合答复")])
    node = make_synthesize_node(_ctx(model))
    state = {
        "messages": [
            HumanMessage(content="原始用户目标"),
            AIMessage(content="执行过程产生的大量中间文本" * 100),
        ],
        "tasks": [{**_task(), "summary": "子任务结论"}],
        "cursor": 1,
        "replans": 0,
    }
    result = await node(state, {"configurable": {}})
    assert "综合答复" in str(result["messages"][0].content)
    received = model.received[0]
    # 输入 = [恒定段, 变量贴尾]——不含执行历史。
    assert len(received) == 2
    assert not any("大量中间文本" in str(m.content) for m in received)
    assert "你是执行总结者" in str(received[0].content)
    tail = str(received[-1].content)
    assert "子任务结论" in tail and "原始用户目标" in tail


async def test_replan_keeps_pending_goals() -> None:
    """P03（终审-5）：pending 目标进 replan 输入且并入计划——不得双重丢弃。"""
    model = ScriptedChatModel([AIMessage(content='[{"id": 1, "goal": "重试失败项"}]')])
    node = make_replan_node(_ctx(model))
    tasks = [
        _task(id=1, status="done", goal="已完成"),
        _task(id=2, status="failed", goal="失败项", summary="工具轮数耗尽"),
        _task(id=3, status="pending", goal="尚未开始的目标"),
    ]
    result = await node(_state(tasks, cursor=1), {"configurable": {}})
    goals = [t["goal"] for t in result["tasks"]]
    assert "尚未开始的目标" in goals, f"pending 目标被双重丢弃（P03）：{goals}"
    # replan 输入（模型收到的 prompt）必须包含 pending 段。
    prompt_text = str(model.received[0][-1].content if model.received else "")
    assert "尚未开始的目标" in prompt_text, "pending 目标未进 replan 输入（P03）"


async def test_replan_quota_truncation_prefers_new_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """P11（终审-5）：done=4、max=5 时新任务只入 1 条——被截断的 pending/
    new 目标必须 warn 记录（不再静默消失）。"""
    import logging

    model = ScriptedChatModel(
        [AIMessage(content='[{"id": 1, "goal": "新任务A"}, {"id": 2, "goal": "新任务B"}]')]
    )
    node = make_replan_node(_ctx(model, planner_max_subtasks=5))
    tasks = [
        _task(id=1, status="done", goal="完成一"),
        _task(id=2, status="done", goal="完成二"),
        _task(id=3, status="done", goal="完成三"),
        _task(id=4, status="done", goal="完成四"),
        _task(id=5, status="pending", goal="待办一"),
    ]
    with caplog.at_level(logging.WARNING, logger="agent_base.modules.planner.nodes_check"):
        result = await node(_state(tasks, cursor=4), {"configurable": {}})
    goals = [t["goal"] for t in result["tasks"]]
    assert len(goals) <= 5
    assert "新任务A" in goals  # 新任务优先入列（终审-5 的配额方向）
    assert "新任务B" not in goals  # 超配额被截
    assert any("截断" in r.message for r in caplog.records), (
        "被截断目标未 warn 记录（P11）：静默消失回归"
    )
