"""scope 节点（ADR-014 阶段 1）：挖掘目标 → 种子查询规划。

结构化调用经 ``structured.make_structured_invoke``（原生 tool-calling
优先，协议级 400 降级为 JSON 提示解析）；解析仍失败时降级为"目标原文
即查询"——规划失败不能让整轮失败。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from agent_base.core.contracts import ModuleContext
from agent_base.modules.miner.persist import persist_mining
from agent_base.modules.miner.prompts import SCOPE_PROMPT
from agent_base.modules.miner.state import MinerState, SeedPlan, _last_human_text, _messages
from agent_base.modules.miner.streaming import display_tasks, emit_plan
from agent_base.modules.miner.structured import make_structured_invoke

# LangGraph 节点的统一签名：状态进、状态更新字典出。
NodeFn = Callable[[MinerState, RunnableConfig], Awaitable[dict[str, Any]]]


def make_scope_node(ctx: ModuleContext) -> NodeFn:
    invoke_structured = make_structured_invoke(ctx.llm, SeedPlan)
    max_queries = ctx.settings.miner.seed_query_count

    async def scope_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        goal = _last_human_text(_messages(state)) or "（未提供目标）"
        queries: list[str] = []
        try:
            prompt = SCOPE_PROMPT.format(goal=goal, max_queries=max_queries)
            plan = cast(SeedPlan, await invoke_structured(prompt, config))
            queries = [q.strip() for q in plan.queries if q and q.strip()]
        except Exception:
            queries = []
        if not queries:
            # 降级：目标原文本身就是一条查询。
            queries = [goal]
        queries = queries[:max_queries]
        tasks = display_tasks([], discovered=False, merged=False, reported=False)
        emit_plan(tasks, "created", detail=f"规划出 {len(queries)} 条种子查询")
        await persist_mining(ctx, config, tasks=tasks, cursor=0)
        # 每次进入 scope 都重置数据面通道（TypedDict last-value-wins）：
        # 同线程的第二次挖掘（重发/重新生成/新目标）从干净状态起跑，
        # records 不再与上一轮的记录合流——合流曾让两次挖掘的数据混进
        # 同一份产物。
        return {
            "goal": goal,
            "seed_queries": queries,
            "candidates": [],
            "records": [],
            "errors": [],
        }

    return scope_node
