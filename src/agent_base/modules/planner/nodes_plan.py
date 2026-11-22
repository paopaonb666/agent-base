"""plan 节点（B2）：把用户目标拆解为有界 JSON 子任务清单。

解析（``_parse_tasks``）容忍模型输出的常见噪声（```json 围栏、前后散
文），规范化为 ``Task`` 列表（重排 id 1..n、截断到 max_subtasks、全部
pending）；两次解析失败降级为单任务——规划失败不能让整轮对话失败。
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig

from agent_base.core.context import content_text
from agent_base.core.contracts import ModuleContext
from agent_base.modules.planner.persist import persist_plan
from agent_base.modules.planner.prompts import PLAN_PROMPT
from agent_base.modules.planner.state import PlanState, Task, _messages
from agent_base.modules.planner.streaming import emit_plan

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)

# LangGraph 节点的统一签名：状态进、状态更新字典出。
NodeFn = Callable[[PlanState, RunnableConfig], Awaitable[dict[str, Any]]]


def make_plan_node(ctx: ModuleContext) -> NodeFn:
    model = ctx.llm
    max_subtasks = ctx.settings.planner.max_subtasks

    async def plan_node(state: PlanState, config: RunnableConfig) -> dict[str, Any]:
        # 规划只需要意图（目录 #50）：超长 goal 截 2000 字符——上限 100k
        # 字符的消息全文直进 PLAN_PROMPT 是纯浪费。
        goal = _last_human_text(_messages(state))[:2000] or "（未提供目标）"
        raw = str(
            (
                await model.ainvoke(
                    PLAN_PROMPT.format(max_subtasks=max_subtasks, goal=goal), config
                )
            ).content
        )
        tasks = _parse_tasks(raw, max_subtasks=max_subtasks)
        if tasks is None:
            # 第一次解析失败：带错误反馈重试一次（账本 解析-09：此前
            # _parse_tasks 恒回退单任务，重试分支是死代码——docstring
            # 承诺的"两次解析失败降级"实为一次）。
            retry = str(
                (
                    await model.ainvoke(
                        PLAN_PROMPT.format(max_subtasks=max_subtasks, goal=goal)
                        + f"\n\n你上次的输出无法解析为 JSON 数组：{raw[:200]}",
                        config,
                    )
                ).content
            )
            tasks = _parse_tasks(retry, max_subtasks=max_subtasks, fallback_goal=goal)
            assert tasks is not None  # 带 fallback_goal 的解析失败恒降级单任务
        emit_plan(tasks, "created", detail=f"拆解出 {len(tasks)} 个子任务")
        await persist_plan(ctx, config, tasks=tasks, cursor=0, replans=0)
        return {"tasks": tasks, "cursor": 0, "replans": 0}

    return plan_node


def _last_human_text(messages: list[Any]) -> str:
    """最后一条 human 消息的文本（兼容多模态 content blocks）。"""
    for message in reversed(messages):
        if getattr(message, "type", "") == "human":
            return content_text(message.content).strip()
    return ""


def _parse_tasks(
    raw: str, *, max_subtasks: int, fallback_goal: str | None = None
) -> list[Task] | None:
    """模型输出 → 规范化 Task 列表；解析失败时：给了 fallback_goal 降级
    为单任务，否则返回 None（调用方借此激活反馈重试，账本 解析-09）。"""
    try:
        match = _JSON_ARRAY.search(raw)
        if match is None:
            raise ValueError("no JSON array found")
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("JSON array empty or not a list")
        goals = [str(item.get("goal", "")).strip() for item in parsed if isinstance(item, dict)]
        goals = [goal for goal in goals if goal]
        if not goals:
            raise ValueError("no usable goals")
        goals = goals[:max_subtasks]
        return [
            {"id": i + 1, "goal": goal, "status": "pending", "summary": "", "attempts": 0}
            for i, goal in enumerate(goals)
        ]
    except (ValueError, TypeError, json.JSONDecodeError, AttributeError):
        if fallback_goal is None:
            return None
        return [
            {
                "id": 1,
                "goal": fallback_goal,
                "status": "pending",
                "summary": "",
                "attempts": 0,
            }
        ]
