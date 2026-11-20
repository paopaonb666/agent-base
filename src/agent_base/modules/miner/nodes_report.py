"""report 节点（ADR-014 阶段 5）：结构化记录 → 产物文件 + 最终答复。

确定性渲染（无 LLM）：Markdown 表格（对话内直接可读）+ CSV（utf-8-sig，
Excel 直开）+ JSON（下游程序消费），写入 ``miner.artifact_dir``。最终
AI 消息只含产物路径、数量摘要与冲突提示——正文从不进对话上下文。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agent_base.modules.miner.nodes_scope import NodeFn
from agent_base.modules.miner.persist import persist_mining
from agent_base.modules.miner.state import (
    MinerState,
    _candidates,
    _errors,
    _records,
)
from agent_base.modules.miner.streaming import display_tasks, emit_plan, emit_sources

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.contracts import ModuleContext

# CSV/Markdown 表头（中文）；键与 RecordDraft 字段一一对应。
_HEADERS: tuple[tuple[str, str], ...] = (
    ("name", "姓名"),
    ("unit", "单位"),
    ("year", "入选年份/批次"),
    ("category", "入选类别"),
    ("research_field", "研究领域"),
    ("position", "职务"),
    ("advisor", "导师"),
    ("confidence", "置信度"),
    ("source_url", "来源"),
    ("notes", "备注"),
)


def render_markdown(records: list[dict[str, Any]]) -> str:
    """记录 → Markdown 表格（对话与 .md 产物同款渲染）。"""
    if not records:
        return "| 姓名 | 备注 |\n| --- | --- |\n| — | 无有效记录 |\n"
    lines = [
        "| " + " | ".join(header for _, header in _HEADERS) + " |",
        "| " + " | ".join("---" for _ in _HEADERS) + " |",
    ]
    for record in records:
        cells = [
            str(record.get(key) or "").replace("|", "\\|").replace("\n", " ")
            for key, _ in _HEADERS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_csv(records: list[dict[str, Any]]) -> str:
    """记录 → CSV 文本（utf-8-sig 由写盘层负责，此处纯文本）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([header for _, header in _HEADERS])
    for record in records:
        writer.writerow([str(record.get(key) or "") for key, _ in _HEADERS])
    return buffer.getvalue()


def _thread_raw(thread_id: str) -> str:
    """``miner:abcd1234`` → ``abcd1234``（缺分隔符时原样返回）。"""
    if ":" in thread_id:
        return thread_id.rsplit(":", 1)[1]
    return thread_id or "run"


def make_report_node(ctx: ModuleContext) -> NodeFn:
    artifact_dir = Path(ctx.settings.miner.artifact_dir)

    async def report_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        records = _records(state)
        candidates = _candidates(state)
        errors = _errors(state)
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        if not records:
            # 空产出不再出货（修订）：不写产物文件、不标 finished——
            # 失败的挖掘保持"未完成"语义（continue 可重试、batch 不
            # 误跳过），用户拿到明确的失败摘要而不是"挖掘完成：0 条"
            # 的空三件套。
            tasks = display_tasks(candidates, discovered=True, merged=True, reported=True)
            detail = "未获得有效记录" + (f"（{len(errors)} 条过程告警）" if errors else "")
            emit_plan(tasks, "done", detail=detail)
            await persist_mining(ctx, config, tasks=tasks, cursor=0)
            lines = [
                f"挖掘失败：没有产出任何结构化记录"
                f"（{len(candidates)} 个候选，{len(errors)} 条过程告警）。",
            ]
            if errors:
                lines.append(f"首要原因：{errors[0][:200]}")
            lines.append("可调整挖掘目标（或检查网络/工具配置）后重试。")
            return {"messages": [AIMessage(content="\n".join(lines))]}
        stem = _thread_raw(thread_id)
        out_dir = artifact_dir / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{stem}.csv"
        json_path = out_dir / f"{stem}.json"
        md_path = out_dir / f"{stem}.md"
        csv_path.write_text("\ufeff" + render_csv(records), encoding="utf-8")
        json_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_path.write_text(render_markdown(records), encoding="utf-8")

        failed = sum(1 for c in candidates if c.get("status") == "failed")
        conflict_rows = sum(1 for r in records if "[冲突]" in str(r.get("notes") or ""))
        sources = []
        seen_urls: set[str] = set()
        for record in records:
            url = str(record.get("source_url") or "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append({"title": str(record.get("name") or ""), "url": url})
        emit_sources(sources[:10])

        lines = [
            f"挖掘完成：{len(records)} 条结构化记录"
            + (f"（{failed} 个候选抽取失败）" if failed else "")
            + (f"，{conflict_rows} 条含来源冲突（见备注列）" if conflict_rows else ""),
            f"- CSV：{csv_path}",
            f"- JSON：{json_path}",
            f"- Markdown：{md_path}",
        ]
        if errors:
            lines.append(f"过程告警 {len(errors)} 条（首条）：{errors[0][:200]}")
        emit_plan(
            display_tasks(candidates, discovered=True, merged=True, reported=True),
            "done",
            detail=f"产物已写入 {out_dir}",
        )
        await persist_mining(
            ctx,
            config,
            tasks=display_tasks(candidates, discovered=True, merged=True, reported=True),
            cursor=len(records),
        )
        return {
            "messages": [AIMessage(content="\n".join(lines))],
            "finished": True,
        }

    return report_node
