"""merge 节点（ADR-014 阶段 4）：记录去重与冲突标记（纯函数，无 LLM）。

去重键 = 规范化（姓名, 单位）；同键记录按置信度排序取最优为基底，
其余记录中**非空且不同**的字段并入备注（冲突披露，不静默取舍）。
规范化只去空白与全角差异，不做同音字合并——宁可多留一行人工复核，
不可静默错并两个人。
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig

from agent_base.modules.miner.nodes_scope import NodeFn
from agent_base.modules.miner.persist import persist_mining
from agent_base.modules.miner.state import MinerState, _candidates, _records
from agent_base.modules.miner.streaming import display_tasks, emit_plan

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.contracts import ModuleContext

# 参与去重与冲突比较的字段（不含 source_url/notes——来源与备注必然不同）。
_COMPARE_FIELDS = ("name", "unit", "year", "category", "research_field", "position", "advisor")
_CONFIDENCE_ORDER = {"高": 0, "中": 1, "低": 2}

_PUNCT = re.compile(r"[\s·・．.，,、'-]+")


def normalize_key(name: str, unit: str) -> str:
    """去重键：全角→半角、去空白与常见间隔符、小写。"""

    def norm(value: str) -> str:
        value = unicodedata.normalize("NFKC", value or "")
        return _PUNCT.sub("", value).lower()

    return f"{norm(name)}|{norm(unit)}"


def merge_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """去重合并：返回 (合并后的记录, 冲突记录数)。

    冲突披露写入基底记录 notes（``[冲突] 字段: A / B``）——绝不静默
    丢弃少数派字段。
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        key = normalize_key(str(record.get("name") or ""), str(record.get("unit") or ""))
        groups.setdefault(key, []).append(record)
    merged: list[dict[str, Any]] = []
    conflicts = 0
    for group in groups.values():
        group.sort(key=lambda r: _CONFIDENCE_ORDER.get(str(r.get("confidence")), 2))
        base = dict(group[0])
        if len(group) > 1:
            notes = [str(base.get("notes") or "").strip()]
            has_conflict = False
            for other in group[1:]:
                diffs = [
                    f"{field}: {base.get(field, '')!s} / {other.get(field, '')!s}"
                    for field in _COMPARE_FIELDS
                    if str(other.get(field) or "").strip()
                    and str(other.get(field)) != str(base.get(field))
                ]
                if diffs:
                    has_conflict = True
                    notes.append(f"[冲突] {'; '.join(diffs)}")
                if not str(base.get("source_url") or "").strip() and other.get("source_url"):
                    base["source_url"] = other["source_url"]
            base["notes"] = "；".join(part for part in notes if part)
            if has_conflict:
                # 有真冲突才计数并整体降级为组内最低置信度（保守标记，
                # 提示人工复核）；纯冗余重复（无差异字段）不算冲突。
                conflicts += 1
                base["confidence"] = group[-1].get("confidence") or base.get("confidence")
        merged.append(base)
    return merged, conflicts


def make_merge_node(ctx: ModuleContext) -> NodeFn:
    async def merge_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        records = _records(state)
        candidates = _candidates(state)
        merged, conflicts = merge_records(records)
        detail = f"合并去重 {len(records)} → {len(merged)}（{conflicts} 组冲突）"
        emit_plan(
            display_tasks(candidates, discovered=True, merged=True, reported=False),
            "progress",
            detail=detail,
        )
        await persist_mining(
            ctx,
            config,
            tasks=display_tasks(candidates, discovered=True, merged=True, reported=False),
            cursor=len(merged),
        )
        return {"records": merged}

    return merge_node
