"""miner 的进度事件与展示任务表（ADR-014）。

载荷与 ``extensions.events.PlanEvent`` 一一对应，服务器侧校验后透传；
不在图执行上下文时静默放弃（与 planner.streaming 同款旁路语义）。

展示任务表 = 阶段行（发现候选/合并去重/生成报告）+ 每个候选一行——
前端拿到的是**全量**清单做整表替换，候选在发现完成后逐行出现，抽取
进度逐行翻状态。
"""

from __future__ import annotations

import contextlib
from typing import Any

from langgraph.config import get_stream_writer

from agent_base.modules.miner.state import Candidate


def display_tasks(
    candidates: list[Candidate],
    *,
    discovered: bool,
    merged: bool,
    reported: bool,
) -> list[dict[str, Any]]:
    """构造全量展示任务表（plan 契约的最小字段：id/goal/status）。"""

    def _status(done: bool, running: bool = False) -> str:
        if done:
            return "done"
        return "running" if running else "pending"

    tasks: list[dict[str, Any]] = [
        {"id": 1, "goal": "发现候选实体", "status": _status(discovered, running=True)}
    ]
    next_id = 2
    for c in candidates:
        name = c.get("name") or "（未名）"
        unit = f" @ {c['unit']}" if c.get("unit") else ""
        note = f"（{c['note']}）" if c.get("note") else ""
        tasks.append(
            {
                "id": next_id,
                "goal": f"抽取：{name}{unit}{note}",
                "status": c.get("status", "pending"),
                # 候选行与候选实体的关联键：extract 节点把 record 嵌进
                # 旁路任务行时按它定位（候选级续跑的收割键）。emit_plan
                # 只透传 id/goal/status，SSE 契约不含此字段。
                "candidate_id": c.get("id"),
            }
        )
        next_id += 1
    tasks.append({"id": next_id, "goal": "合并去重", "status": _status(merged)})
    tasks.append({"id": next_id + 1, "goal": "生成报告产物", "status": _status(reported)})
    return tasks


def emit_plan(tasks: list[dict[str, Any]], status: str, *, detail: str | None = None) -> None:
    """发送全量任务清单（前端整表替换）。status 见 PlanEvent 契约。"""
    payload: dict[str, Any] = {
        "type": "plan",
        "status": status,
        "plan": [
            {"id": int(t["id"]), "goal": str(t["goal"]), "status": str(t["status"])} for t in tasks
        ],
    }
    if detail:
        payload["detail"] = detail
    _emit(payload)


def emit_sources(sources: list[dict[str, Any]]) -> None:
    """发送来源卡片（复用 SourcesEvent 契约）。"""
    _emit({"type": "sources", "sources": sources})


def _emit(payload: dict[str, Any]) -> None:
    """尽力而为的旁路信号：上下文缺失 / 写入失败都静默放弃。"""
    with contextlib.suppress(Exception):
        writer = get_stream_writer()
        if callable(writer):
            writer(payload)
