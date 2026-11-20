"""execute 节点（B3）：子任务内联 ReAct 循环。

决策 1：循环内联在节点里而不是 LangGraph 子图——外层图每子任务恒定
2 个 super-step（execute+check），recursion_limit 不随子任务数和工具
轮数膨胀。复用基座件：``_stream_and_accumulate``（A1 修复后的 AIMessage
归一）、``handle_tool_error``（工具失败归一为模型可读反馈，模型自愈）、
``build_model_input``（注入去重 + 预算修剪）、共享工具池（超时 + 审计
包装器在直调路径上同样生效——本节点经 ``_execute_tool_calls`` 直接调
池工具，而非 ToolNode：langgraph 1.2 的 ToolNode 不支持在图外直接
ainvoke，直调反而少了这层不确定性）。

子任务级失败只有两种：工具轮数耗尽、空输出（check 的空输出门改判）。
循环局部累积 ``produced``，结束时整体进 messages 通道（checkpointer /
记忆形成 / 历史回放都能看到完整过程）。任何状态变更都拷贝重建 Task
（决策 7：不得原地修改）。
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from agent_base.core.context import build_model_input, content_text
from agent_base.core.contracts import ModuleContext
from agent_base.core.graphs import _stream_and_accumulate
from agent_base.core.tool_routing import recent_tool_names
from agent_base.core.tools import handle_tool_error
from agent_base.modules.planner.nodes_plan import _last_human_text
from agent_base.modules.planner.prompts import EXECUTE_SYSTEM, EXECUTE_TASK_TEMPLATE
from agent_base.modules.planner.state import PlanState, Task, _cursor, _messages, _tasks
from agent_base.modules.planner.streaming import emit_plan

# LangGraph 节点的统一签名：状态进、状态更新字典出。
NodeFn = Callable[[PlanState, RunnableConfig], Awaitable[dict[str, Any]]]

# 子任务结果摘要截断（写回 Task.summary 的长度上限）。
_SUMMARY_MAX_CHARS = 500


def _make_tool_runner(
    pool: list[BaseTool],
    error_handler: Callable[..., str] | None = None,
) -> Callable[[list[ToolCall], RunnableConfig], Awaitable[list[ToolMessage]]]:
    handler = error_handler or (lambda exc, tool="": handle_tool_error(exc))
    tool_map = {t.name: t for t in pool}

    async def _execute_tool_calls(
        tool_calls: list[ToolCall], config: RunnableConfig
    ) -> list[ToolMessage]:
        """执行一轮 tool_calls，每个结果/失败都归一为 ToolMessage。"""
        messages: list[ToolMessage] = []
        for call in tool_calls:
            name = call.get("name", "")
            instance = tool_map.get(name)
            if instance is None:
                content = f"tool execution failed: unknown tool {name!r}"
            else:
                try:
                    result = await instance.ainvoke(call.get("args") or {}, config=config)
                    content = (
                        result
                        if isinstance(result, str)
                        else json.dumps(result, ensure_ascii=False, default=str)
                    )
                except Exception as exc:
                    # ADR-009：收口与共享图同规（有状态 reporter 时带上
                    # 工具名，参数校验失败走结构化反馈 + 修复预算）。
                    content = handler(exc, name)
            messages.append(
                ToolMessage(content=content, tool_call_id=call.get("id") or "", name=name)
            )
        return messages

    return _execute_tool_calls


def make_execute_node(ctx: ModuleContext) -> NodeFn:
    pool = list(ctx.tools)
    model = ctx.llm.bind_tools(pool) if pool else ctx.llm
    reporter = ctx.tool_resilience.reporter if ctx.tool_resilience is not None else None
    run_tool_calls = (
        _make_tool_runner(pool, reporter.handle if reporter else None) if pool else None
    )
    router = ctx.tool_router
    p = ctx.settings.planner
    max_tokens = ctx.settings.memory.context_max_tokens
    recent_rounds = ctx.settings.toolkit.routing_recent_rounds

    def _subtask_input(state: PlanState, task: Task, tasks: list[Task], cursor: int) -> list[Any]:
        done = (
            "\n".join(
                f"#{t['id']} {t['goal']}：{t['summary'][:200]}"
                for t in tasks[:cursor]
                if t.get("status") == "done"
            )
            or "（无）"
        )
        messages = _messages(state)
        # 挖掘目标恒取最后一条 human 消息：取 messages[-1] 时第一个子任务
        # 执行完后尾部是 ToolMessage/AI 消息，后续所有子任务的 "总目标"
        # 就变成了上一轮的工具输出（目标错位）。
        goal = _last_human_text(messages) or "（未知）"
        # 恒定纪律前缀 + 原始目标 + 变量段贴尾（目录 #3/#31/#54）：旧子
        # 任务的完整 transcript 不再进模型输入——它们只以 done 摘要呈现
        # （REPLAN 样式），checkpointer 全量历史仍是 recall 语义载体不动。
        # 原始 human 消息对象保留（多模态图片不丢；goal 文本在贴尾段重复
        # 一次是可接受的小代价——总目标通常一两行）。SystemMessage 跨子
        # 任务逐字节稳定（前缀缓存地基）。
        system = SystemMessage(content=EXECUTE_SYSTEM)
        inputs: list[Any] = [system]
        last_human = next(
            (m for m in reversed(messages) if getattr(m, "type", "") == "human"), None
        )
        if last_human is not None:
            inputs.append(last_human)
        inputs.append(
            HumanMessage(
                content=EXECUTE_TASK_TEMPLATE.format(goal=goal, done=done, current=task["goal"])
            )
        )
        return inputs

    async def execute_node(state: PlanState, config: RunnableConfig) -> dict[str, Any]:
        tasks = _tasks(state)
        cursor = _cursor(state)
        if cursor >= len(tasks):
            return {}  # 防御：replan 可能清空剩余任务
        task: Task = {
            **tasks[cursor],
            "status": "running",
            "attempts": int(tasks[cursor].get("attempts") or 0) + 1,
        }
        tasks[cursor] = task
        emit_plan(tasks, "progress", detail=f"子任务 {cursor + 1}/{len(tasks)} 执行中")

        inputs = _subtask_input(state, task, tasks, cursor)
        # 向量路由（ADR-010）：按子任务目标语义选择绑定集——子任务内各轮
        # 共享同一目标，逐子任务路由一次即可；降级路径在 select 内收口。
        bound_model = model
        if router is not None and router.active and pool:
            recent = recent_tool_names(_messages(state), rounds=recent_rounds)
            selected = await router.select(str(task.get("goal") or ""), recent_tools=recent)
            bound_model = ctx.llm.bind_tools(selected) if selected else ctx.llm
        produced: list[Any] = []
        exhausted = True
        summary = ""
        for _ in range(p.subtask_tool_rounds):
            # produced 单独过上下文引擎（目录 #31）：预算修剪 + 旧工具
            # 结果折叠（#32 在 build_model_input 内）——inputs 是精选输
            # 入（恒定前缀 + 原始 human + 变量贴尾），不与 produced 混跑
            # 全量装配。
            final = await _stream_and_accumulate(
                bound_model, [*inputs, *build_model_input(produced, max_tokens=max_tokens)]
            )
            if final is None:
                exhausted = False  # 模型无产出：交给 check 的空输出门改判
                break
            produced.append(final)
            if not final.tool_calls:
                summary = content_text(final.content).strip()[:_SUMMARY_MAX_CHARS]
                exhausted = False
                break
            if run_tool_calls is None:
                break
            produced.extend(await run_tool_calls(final.tool_calls, config))
        status: Literal["done", "failed"] = "failed" if exhausted else "done"
        updated: Task = {
            **task,
            "status": status,
            "summary": "工具轮数耗尽" if exhausted else summary,
        }
        tasks[cursor] = updated
        emit_plan(tasks, "progress", detail=f"子任务 {cursor + 1} {status}")
        return {"messages": produced, "tasks": tasks}

    return execute_node
