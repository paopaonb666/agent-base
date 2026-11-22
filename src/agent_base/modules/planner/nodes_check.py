"""check / replan / synthesize 节点与路由（B4）。

- check：空输出一致性门（评审修正 3——模型中途放弃不得静默放行）+
  cursor 推进到下一个 pending；
- replan：预算内（``PLANNER_MAX_REPLANS``）重规划剩余工作，保留 done
  结果，解析失败以 failed 任务目标兜底；
- synthesize：无工具的 best-effort 综合——replan 预算之外绝不再开第二条
  执行路径（决策 2），如实标注未完成项；
- 路由：有 failed 且预算未耗尽 → replan；有 pending → execute；
  否则 → synthesize。

所有节点与路由禁止对非 messages 键 ``state[...]`` 直读（决策 6）。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agent_base.core.contracts import ModuleContext
from agent_base.core.graphs import _stream_and_accumulate
from agent_base.modules.planner.persist import persist_plan
from agent_base.modules.planner.prompts import (
    REPLAN_PROMPT,
    SYNTH_SYSTEM,
    SYNTH_TASK_TEMPLATE,
)
from agent_base.modules.planner.state import PlanState, _cursor, _messages, _replans, _tasks
from agent_base.modules.planner.streaming import emit_plan

logger = logging.getLogger(__name__)

# LangGraph 节点的统一签名：状态进、状态更新字典出。
NodeFn = Callable[[PlanState, RunnableConfig], Awaitable[dict[str, Any]]]


def make_check_node(ctx: ModuleContext) -> NodeFn:
    min_chars = ctx.settings.planner.min_summary_chars

    async def check_node(state: PlanState, config: RunnableConfig) -> dict[str, Any]:
        tasks = _tasks(state)
        cur = _cursor(state)
        if cur < len(tasks):
            t = tasks[cur]
            attempts = int(t.get("attempts") or 0)
            empty = t["status"] == "done" and not t["summary"].strip()
            short = min_chars and t["status"] == "done" and len(t["summary"]) < min_chars
            if empty or short:
                if attempts < 2:
                    # 目录 #47：空输出/过短先**原地重试**一次（attempts 已
                    # 计数，revert 回 pending 让路由送回 execute）——模型
                    # 一次空产出不再直接触发整轮 replan（新计划 + 重执行
                    # 剩余全量）。评审修正 3 的"不得静默放行"保持：重试
                    # 仍空才判 failed。
                    tasks[cur] = {**t, "status": "pending", "summary": ""}
                elif empty:
                    # 评审修正 3：模型中途放弃（无产出就停止调工具）不得
                    # 静默放行。
                    tasks[cur] = {**t, "status": "failed", "summary": "输出为空"}
                else:
                    tasks[cur] = {
                        **t,
                        "status": "failed",
                        "summary": f"输出不足 {min_chars} 字",
                    }
        next_idx = next((i for i, t in enumerate(tasks) if t["status"] == "pending"), len(tasks))
        await persist_plan(ctx, config, tasks=tasks, cursor=next_idx, replans=_replans(state))
        return {"tasks": tasks, "cursor": next_idx}

    return check_node


def make_replan_node(ctx: ModuleContext) -> NodeFn:
    model = ctx.llm
    max_subtasks = ctx.settings.planner.max_subtasks
    from agent_base.modules.planner.nodes_plan import _parse_tasks

    async def replan_node(state: PlanState, config: RunnableConfig) -> dict[str, Any]:
        tasks = _tasks(state)
        done = [t for t in tasks if t["status"] == "done"]
        failed = [t for t in tasks if t["status"] == "failed"]
        pending = [t for t in tasks if t["status"] == "pending"]
        goal = _last_human_text(_messages(state)) or "（未提供目标）"
        raw = str(
            (
                await model.ainvoke(
                    REPLAN_PROMPT.format(
                        goal=goal,
                        done="\n".join(
                            f"#{t['id']} {t['goal']}：{t['summary'][:150]}" for t in done
                        )
                        or "（无）",
                        failed="\n".join(
                            f"#{t['id']} {t['goal']}：{t['summary'][:150]}" for t in failed
                        )
                        or "（无）",
                        pending="\n".join(f"#{t['id']} {t['goal']}" for t in pending) or "（无）",
                        max_subtasks=max_subtasks,
                    ),
                    config,
                )
            ).content
        )
        fallback_goal = failed[-1]["goal"] if failed else goal
        new_tasks = _parse_tasks(raw, max_subtasks=max_subtasks, fallback_goal=fallback_goal)
        assert new_tasks is not None  # replan 恒给 fallback_goal，解析失败降级单任务
        # 合并配额（账本 解析-03/11，2026-11-23）：pending 目标进 replan
        # 输入且并入计划——此前双重丢弃（输入没有、合并 [*done, *new] 也
        # 没有），任务 2/3 的目标无声消失；截断按新任务优先的配额执行，
        # 被丢弃的目标 warn 记录（不再是静默消失）。
        merged = [*done]
        new_cut = new_tasks[: max(0, max_subtasks - len(merged))]
        merged.extend(new_cut)
        kept_pending = pending[: max(0, max_subtasks - len(merged))]
        merged.extend(kept_pending)
        dropped = [t["goal"] for t in pending[len(kept_pending) :]] + [
            t["goal"] for t in new_tasks[len(new_cut) :]
        ]
        if dropped:
            logger.warning(
                "planner: 重规划容量截断，%d 个未执行目标未入列：%s", len(dropped), dropped
            )
        emit_plan(merged, "replanned", detail=f"重规划为 {len(merged)} 个子任务")
        await persist_plan(ctx, config, tasks=merged, cursor=len(done), replans=_replans(state) + 1)
        return {"tasks": merged, "cursor": len(done), "replans": _replans(state) + 1}

    return replan_node


def make_synthesize_node(ctx: ModuleContext) -> NodeFn:
    model = ctx.llm

    async def synthesize_node(state: PlanState, config: RunnableConfig) -> dict[str, Any]:
        # 只发 plan 摘要 + 原始 goal（目录 #4/#55）：synthesize 无工具、
        # 无工具往返——执行历史（含全部工具全文，≤12k token）对综合是
        # 纯浪费；REPLAN 的摘要写法是好样本。恒定段前置、变量段贴尾
        # （缓存对齐同规）。
        plan = "\n".join(
            f"#{t['id']} [{t['status']}] {t['goal']}：{t['summary'][:300]}" for t in _tasks(state)
        )
        goal = _last_human_text(_messages(state)) or "（未提供目标）"
        final = await _stream_and_accumulate(
            model,
            [
                SystemMessage(content=SYNTH_SYSTEM),
                HumanMessage(content=SYNTH_TASK_TEMPLATE.format(plan=plan, goal=goal)),
            ],
        )
        emit_plan(_tasks(state), "done")
        await persist_plan(
            ctx,
            config,
            tasks=_tasks(state),
            cursor=_cursor(state),
            replans=_replans(state),
        )
        return {"messages": [final] if final is not None else []}

    return synthesize_node


def route_after_check(ctx: ModuleContext) -> Callable[[PlanState], str]:
    max_replans = ctx.settings.planner.max_replans

    def route(state: PlanState) -> str:
        tasks = _tasks(state)
        if any(t["status"] == "failed" for t in tasks) and _replans(state) < max_replans:
            return "replan"
        if any(t["status"] == "pending" for t in tasks):
            return "execute"
        return "synthesize"

    return route


def _last_human_text(messages: list[Any]) -> str:
    from agent_base.core.context import content_text

    for message in reversed(messages):
        if isinstance(message, HumanMessage) or getattr(message, "type", "") == "human":
            return content_text(message.content).strip()
    return ""
