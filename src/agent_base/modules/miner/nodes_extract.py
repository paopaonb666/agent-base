"""extract 节点（ADR-014 阶段 3）：候选实体 → 结构化记录。

扇出策略（决策：节点内有界并发，不引入 Send）：``asyncio.gather`` +
``asyncio.Semaphore(extract_concurrency)``，外层图恒定 1 个节点步，
recursion_limit 不随候选数膨胀。每个候选独立成功/失败：抓正文（池内
``fetch_tool_name`` 工具，默认 MCP ``web_fetch``）→ 截断 → 结构化抽取
（经 structured.py 的降级调用器）；失败只记 candidates.note +
errors，绝不打断整轮。

幂等续跑：``status == "done"`` 的候选直接跳过——进程崩溃后 continue
从最后 checkpoint 重放本节点时，已抽取的候选不重复花钱。
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from agent_base.core.contracts import ModuleContext
from agent_base.modules.miner.nodes_discover import _find_tool
from agent_base.modules.miner.nodes_scope import NodeFn
from agent_base.modules.miner.persist import persist_mining
from agent_base.modules.miner.prompts import EXTRACT_SYSTEM
from agent_base.modules.miner.state import (
    Candidate,
    MinerState,
    RecordDraft,
    _candidates,
    _errors,
    _records,
)
from agent_base.modules.miner.streaming import display_tasks, emit_plan
from agent_base.modules.miner.structured import make_structured_invoke


def _copy(candidate: Candidate, **overrides: Any) -> Candidate:
    """状态更新纪律（决策 7 同源）：不得原地修改，拷贝重建。"""
    out = dict(candidate)
    out.update(overrides)
    return cast(Candidate, out)


def make_extract_node(ctx: ModuleContext) -> NodeFn:
    model = make_structured_invoke(ctx.llm, RecordDraft)
    pool = list(ctx.tools)
    fetch = _find_tool(pool, ctx.settings.miner.fetch_tool_name)
    search = _find_tool(pool, "web_search")
    fetch_max_chars = ctx.settings.miner.fetch_max_chars
    concurrency = ctx.settings.miner.extract_concurrency

    async def _extract_one(
        candidate: Candidate, config: RunnableConfig
    ) -> tuple[Candidate, dict[str, Any] | None, str | None]:
        """抽取单个候选：(更新后的候选, 记录或 None, 错误或 None)。

        正文获取两级降级：fetch（MCP web_fetch）→ 搜索摘要（web_search
        以"姓名 单位"回查）——前者给全文、后者只有摘要，都拿不到才判
        failed。降级本身不是失败（记录照样产出），原因写入 errors 供
        最终答复披露。
        """
        url = candidate.get("source_url") or ""
        if not url:
            return (
                _copy(candidate, status="failed", note="无来源链接"),
                None,
                None,
            )
        content = ""
        degrade_note: str | None = None
        if fetch is not None:
            try:
                raw = await fetch.ainvoke(
                    {"url": url, "max_length": fetch_max_chars}, config=config
                )
                content = str(raw)
            except Exception as exc:
                degrade_note = f"正文抓取失败，降级为搜索摘要抽取: {str(exc)[:120]}"
        else:
            degrade_note = "池中无抓取工具，降级为搜索摘要抽取"
        if not content.strip() and search is not None:
            try:
                query = f"{candidate.get('name') or ''} {candidate.get('unit') or ''}".strip()
                raw = await search.ainvoke({"query": query, "max_results": 3}, config=config)
                content = str(raw)
            except Exception as exc:
                if degrade_note:
                    degrade_note += f"；摘要回查也失败: {str(exc)[:80]}"
        if len(content) > fetch_max_chars:
            content = content[:fetch_max_chars]
        if not content.strip():
            return (
                _copy(candidate, status="failed", note="正文与摘要均不可得"),
                None,
                degrade_note,
            )
        prompt = EXTRACT_SYSTEM.format(
            name=candidate.get("name") or "",
            unit=candidate.get("unit") or "（无）",
            content=content,
        )
        record = cast(RecordDraft, await model(prompt, config))
        data = record.model_dump()
        data["source_url"] = url  # 抽取模型可能漏填——以抓取链接为准
        if degrade_note:
            data["notes"] = (
                f"{degrade_note}；{data['notes']}" if data.get("notes") else degrade_note
            )
        return _copy(candidate, status="done"), data, degrade_note

    async def extract_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        candidates = _candidates(state)
        existing = _records(state)
        errors = _errors(state)
        if not candidates:
            return {}
        done_names = {(r.get("name") or "", r.get("source_url") or "") for r in existing}
        semaphore = asyncio.Semaphore(concurrency)

        async def _guarded(
            candidate: Candidate,
        ) -> tuple[Candidate, dict[str, Any] | None, str | None]:
            key = (candidate.get("name") or "", candidate.get("source_url") or "")
            if candidate.get("status") == "done" or key in done_names:
                return candidate, None, None  # 幂等：已完成的不重跑
            async with semaphore:
                try:
                    return await _extract_one(candidate, config)
                except Exception as exc:
                    return (
                        _copy(candidate, status="failed", note=f"抽取失败: {str(exc)[:120]}"),
                        None,
                        str(exc)[:200],
                    )

        results = await asyncio.gather(*(_guarded(c) for c in candidates))
        updated: list[Candidate] = []
        new_records: list[dict[str, Any]] = []
        for _orig, (updated_candidate, record, error) in zip(candidates, results, strict=True):
            updated.append(updated_candidate)
            if record is not None:
                new_records.append(record)
            if error:
                errors.append(f"{updated_candidate.get('name')}: {error}")
        records = [*existing, *new_records]
        done_count = sum(1 for c in updated if c["status"] == "done")
        emit_plan(
            display_tasks(updated, discovered=True, merged=False, reported=False),
            "progress",
            detail=f"抽取完成 {done_count}/{len(updated)}",
        )
        await persist_mining(
            ctx,
            config,
            tasks=display_tasks(updated, discovered=True, merged=False, reported=False),
            cursor=done_count,
        )
        return {"candidates": updated, "records": records, "errors": errors}

    return extract_node
