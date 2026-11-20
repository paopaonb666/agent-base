"""挖掘进度的旁路持久化（ADR-014）。

miner 图在每个状态变更点把展示任务表 upsert 进 ``plan_snapshots`` 表，
plan 检查端点读表而非图状态——跨轮/跨进程的进度查看不再依赖图上下文。
旁路语义：写失败只记日志，绝不影响图执行；``plan_store`` 缺席时退化为
只写图状态（照 planner.persist 约定）。``replans`` 字段 miner 不用，
恒 0；``cursor`` 存已完成抽取的候选数。

修订（候选级续跑）：extract 节点逐候选落表时，候选任务行带两个非契约
字段——``candidate_id``（streaming.display_tasks 写入的关联键）与
``record``（完成时嵌入的完整记录 dict）。二者只活在旁路表里：SSE 侧
``emit_plan`` 按契约剥离，前端不可见；extract 节点入口按它们收割，
``/continue`` 重放跳过已完成候选（进程崩溃/断流后不再整批重付）。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig

from agent_base.core.threads import ThreadId

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.contracts import ModuleContext

logger = logging.getLogger(__name__)


async def persist_mining(
    ctx: ModuleContext,
    config: RunnableConfig,
    *,
    tasks: list[dict[str, Any]],
    cursor: int,
) -> None:
    """把当前进度快照落表（旁路；失败只记日志）。"""
    store = ctx.plan_store
    if store is None:
        return
    thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
    parsed = ThreadId.try_parse(thread_id)
    if parsed is None:
        return
    try:
        await store.save_plan(
            thread_id=thread_id,
            module=parsed.module,
            tasks=[dict(task) for task in tasks],
            cursor=cursor,
            replans=0,
        )
    except Exception:
        logger.warning("miner: 进度快照写入失败（不影响图执行）", exc_info=True)
