"""execute 节点（B3）的单元测试：工具循环、轮数耗尽、越界防御。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agent_base.core.config import Settings
from agent_base.core.contracts import ModuleContext
from agent_base.modules.planner.nodes_execute import make_execute_node
from fakes import ChunkedChatModel, ScriptedChatModel


@tool
def echo(text: str) -> str:
    """回显输入。"""
    return text


def _tool_call_batch(args: str = '{"text": "hi"}') -> list[AIMessageChunk]:
    return [
        AIMessageChunk(
            content="",
            tool_call_chunks=[{"name": "echo", "args": args, "id": "call_1", "index": 0}],
        )
    ]


def _ctx(model: Any, *, tools: list[Any] | None = ..., rounds: int = 8) -> ModuleContext:
    kwargs: dict[str, Any] = {"llm_api_key": "k", "memory_enabled": False}
    if rounds != 8:
        kwargs["planner_subtask_tool_rounds"] = rounds
    return ModuleContext(
        settings=Settings(**kwargs),
        llm=model,
        checkpointer=None,
        tools=[echo] if tools is ... else (tools or []),
    )


def _state(tasks: list[dict[str, Any]], cursor: int = 0) -> dict[str, Any]:
    return {"messages": [HumanMessage(content="总目标")], "tasks": tasks, "cursor": cursor}


def _tasks(n: int = 1) -> list[dict[str, Any]]:
    return [
        {"id": i + 1, "goal": f"子任务{i + 1}", "status": "pending", "summary": "", "attempts": 0}
        for i in range(n)
    ]


async def test_tool_calls_then_text_completes_subtask() -> None:
    model = ChunkedChatModel(
        batches=[_tool_call_batch(), _tool_call_batch(), [AIMessageChunk(content="结果汇总")]]
    )
    node = make_execute_node(_ctx(model, tools=...))
    result = await node(_state(_tasks()), {"configurable": {}})
    produced = result["messages"]
    assert any(isinstance(m, ToolMessage) and m.content == "hi" for m in produced)
    task = result["tasks"][0]
    assert task["status"] == "done"
    assert task["summary"] == "结果汇总"
    assert task["attempts"] == 1


async def test_tool_rounds_exhaustion_fails_subtask() -> None:
    batches = [_tool_call_batch() for _ in range(3)]  # rounds=2：两轮后仍未产纯文本
    model = ChunkedChatModel(batches=batches)
    node = make_execute_node(_ctx(model, tools=..., rounds=2))
    result = await node(_state(_tasks()), {"configurable": {}})
    task = result["tasks"][0]
    assert task["status"] == "failed"
    assert task["summary"] == "工具轮数耗尽"


async def test_cursor_out_of_bounds_is_noop() -> None:
    model = ScriptedChatModel([AIMessageChunk(content="不应被消费")])
    node = make_execute_node(_ctx(model))
    result = await node(_state(_tasks(), cursor=5), {"configurable": {}})
    assert result == {}


async def test_no_tool_pool_plain_text_completes() -> None:
    model = ScriptedChatModel([AIMessageChunk(content="直接完成")])
    node = make_execute_node(_ctx(model))
    result = await node(_state(_tasks()), {"configurable": {}})
    assert result["tasks"][0]["status"] == "done"
    assert result["tasks"][0]["summary"] == "直接完成"


async def test_subtask_goal_uses_last_human_not_last_message() -> None:
    """回归（目录 #29）：子任务目标恒取最后一条 human 消息。

    取 ``messages[-1].content`` 时，第一个子任务执行完后 messages 尾部是
    ToolMessage/AI 消息——后续所有子任务的"总目标"变成上一轮的工具输出
    （目标错位的正确性缺陷 + 任意大的错误总目标随 system 每轮重发）。
    修复与 nodes_plan 的 ``_last_human_text`` 同源；目录 #54 拆分后 goal
    在贴尾的变量段（最后一条消息）里。
    """
    model = ScriptedChatModel([AIMessageChunk(content="子任务2结论")])
    node = make_execute_node(_ctx(model))
    messages = [
        HumanMessage(content="找出 X 的负责人"),
        AIMessage(content="子任务1的结论文本"),
        ToolMessage(content="TOOLTAIL", tool_call_id="c1", name="echo"),
    ]
    await node({"messages": messages, "tasks": _tasks(2), "cursor": 1}, {"configurable": {}})
    task_brief = str(model.received[0][-1].content)
    goal_line = next(line for line in task_brief.splitlines() if line.startswith("总目标："))
    # goal 必须来自 human 消息，而不是尾部工具输出（旧代码产出"总目标：TOOLTAIL"）。
    assert goal_line == "总目标：找出 X 的负责人"
    assert "TOOLTAIL" not in goal_line


async def test_execute_system_constant_prefix_with_variable_tail() -> None:
    """回归（目录 #54）：恒定纪律前缀 + 变量段贴尾。

    旧实现把 goal/done/current 三个逐子任务变化的插值 format 进首条
    SystemMessage——每个子任务的首 token 就不同，其后的 frozen + 全历史
    逐子任务全量重发无缓存。拆分后首条消息跨子任务逐字节稳定。
    """
    model = ScriptedChatModel([AIMessageChunk(content="结论一"), AIMessageChunk(content="结论二")])
    node = make_execute_node(_ctx(model))
    await node(_state(_tasks(2), cursor=0), {"configurable": {}})
    # 第二个子任务：携带第一个子任务的完成态。
    tasks = _tasks(2)
    tasks[0] = {**tasks[0], "status": "done", "summary": "结论一"}
    await node(
        {
            "messages": [HumanMessage(content="总目标"), AIMessage(content="结论一")],
            "tasks": tasks,
            "cursor": 1,
        },
        {"configurable": {}},
    )
    first_system = str(model.received[0][0].content)
    second_system = str(model.received[1][0].content)
    # 首条消息跨子任务逐字节稳定（前缀缓存地基），且不含任何子任务变量。
    assert first_system == second_system
    assert "子任务1" not in first_system and "总目标" not in first_system
    # 变量在贴尾消息：总目标/已完成/当前子任务都在最后一条 human 里。
    tail = str(model.received[1][-1].content)
    assert "总目标：总目标" in tail  # EXECUTE_TASK_TEMPLATE 的"总目标：{goal}"行
    assert "结论一" in tail and "当前子任务：子任务2" in tail
