"""extract 节点（ADR-014 阶段 3）：候选实体 → 结构化记录。

扇出策略（决策：节点内有界并发，不引入 Send）：``asyncio.Semaphore``
约束抓取/抽取并发，``asyncio.as_completed`` 逐个消费完成——每个候选
完成的瞬间就发进度事件 + 把 record 嵌入旁路任务行落表
（``persist_mining``）。外层图恒定 1 个节点步，recursion_limit 不随
候选数膨胀。

候选级续跑（修订）：extract 的状态更新只在节点返回时提交——进程崩溃/
断流后 checkpoint 落在 discover，直接重放会整批重付。旁路表在候选
完成时就持有 record（含 ``candidate_id`` 血缘键），节点入口收割并跳过
已完成候选：``/continue`` 重放只重付在途的 ≤ concurrency 个。

每个候选独立成功/失败：抓正文（池内 ``fetch_tool_name`` 工具，默认
MCP ``web_fetch``）→ 截断 → 结构化抽取（经 structured.py 的降级调用
器）；失败只记 candidates.note + errors，绝不打断整轮。防护与降级：

- **垃圾文本防护**：池的空结果指引/黑名单短路文案是正常字符串返回
  （不是异常），按特征识别为无正文，不再抽出基于提示文本的假记录；
- **薄记录补源**（``MINER_THIN_EXTRACT_RETRY``，默认开）：首源只抽出
  骨架行（非空字段 ≤1）时定向补搜一次，字段级择优合并——真实产物中
  "姓名+年度"骨架行的主因就是首源是栏目页而管线没有补源回路。
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from agent_base.core.contracts import ModuleContext
from agent_base.core.threads import ThreadId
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

# 参与骨架行判定与补源合并的字段（不含 name/source_url——它们必有）。
_THIN_FIELDS = ("unit", "year", "category", "research_field", "position", "advisor")
# 非空字段数 ≤ 该值视为薄记录（只有 name + 至多 1 个字段）。
_THIN_FIELD_COUNT = 1

# 垃圾文本特征：池的空结果指引与韧性黑名单短路文案都以**正常字符串**
# 返回（不是异常），直接当成正文会抽出基于提示文本的假记录。命中任一
# 特征（前 300 字符内）即视为无正文。
_JUNK_MARKERS = (
    "未找到相关搜索结果",
    "is temporarily blocked after",
    "tool execution failed",
    "argument validation failed",
)


def _is_junk_content(content: str) -> bool:
    """工具提示文本冒充正文的识别（只看头部，真实详情页不会命中）。"""
    if not content:
        return False
    head = content.strip()[:300]
    return any(marker in head for marker in _JUNK_MARKERS)


def _thin_field_count(data: dict[str, Any]) -> int:
    """记录的非空实质字段数（骨架行判定）。"""
    return sum(1 for key in _THIN_FIELDS if str(data.get(key) or "").strip())


def _copy(candidate: Candidate, **overrides: Any) -> Candidate:
    """状态更新纪律（决策 7 同源）：不得原地修改，拷贝重建。"""
    out = dict(candidate)
    out.update(overrides)
    return cast(Candidate, out)


async def _harvest_progress(
    ctx: ModuleContext, config: RunnableConfig, candidates: list[Candidate]
) -> tuple[list[dict[str, Any]], set[int]]:
    """从旁路快照收割上一轮未提交的候选级抽取结果。

    persist_mining 在每个候选完成时把 record 嵌入任务行落表；节点入口
    在这里收割，让 ``/continue`` 重放跳过已完成候选。匹配键
    ``record["candidate_id"]``（本次运行内稳定；scope 重置后 discover
    的全表覆盖会清掉上一轮的行，不会跨轮错配）。plan_store 缺席/读
    失败一律静默降级为空——行为退回无旁路的原语义。
    """
    store = ctx.plan_store
    if store is None or not candidates:
        return [], set()
    thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
    if ThreadId.try_parse(thread_id) is None:
        return [], set()
    try:
        stored = await store.get_plan(thread_id)
    except Exception:
        return [], set()
    valid_ids = {c.get("id") for c in candidates}
    harvested: list[dict[str, Any]] = []
    ids: set[int] = set()
    for row in (stored or {}).get("tasks") or []:
        if not isinstance(row, dict):
            continue
        record = row.get("record")
        if not isinstance(record, dict):
            continue
        cid = record.get("candidate_id")
        if isinstance(cid, int) and cid in valid_ids and cid not in ids:
            harvested.append(record)
            ids.add(cid)
    return harvested, ids


def make_extract_node(ctx: ModuleContext) -> NodeFn:
    model = make_structured_invoke(ctx.llm, RecordDraft)
    pool = list(ctx.tools)
    fetch = _find_tool(pool, ctx.settings.miner.fetch_tool_name)
    search = _find_tool(pool, "web_search")
    fetch_max_chars = ctx.settings.miner.fetch_max_chars
    concurrency = ctx.settings.miner.extract_concurrency
    thin_retry = ctx.settings.miner.thin_extract_retry

    async def _extract_content(
        url: str, fallback_query: str, config: RunnableConfig
    ) -> tuple[str, str | None]:
        """正文获取两级降级：fetch（MCP web_fetch）→ 搜索摘要。

        垃圾文本防护贯穿两级：池的空结果指引/黑名单短路文案是正常
        字符串返回，命中特征即视为该级无正文、转入下一级。返回
        (正文, 降级说明或 None)。
        """
        content = ""
        degrade_note: str | None = None
        if fetch is not None:
            try:
                raw = await fetch.ainvoke(
                    {"url": url, "max_length": fetch_max_chars}, config=config
                )
                content = str(raw)
                if _is_junk_content(content):
                    degrade_note = "抓取内容为工具提示文本，降级为搜索摘要抽取"
                    content = ""
            except Exception as exc:
                degrade_note = f"正文抓取失败，降级为搜索摘要抽取: {str(exc)[:120]}"
        else:
            degrade_note = "池中无抓取工具，降级为搜索摘要抽取"
        if not content.strip() and search is not None:
            try:
                raw = await search.ainvoke(
                    {"query": fallback_query, "max_results": 3}, config=config
                )
                content = str(raw)
                if _is_junk_content(content):
                    content = ""
            except Exception as exc:
                if degrade_note:
                    degrade_note += f"；摘要回查也失败: {str(exc)[:80]}"
        if len(content) > fetch_max_chars:
            content = content[:fetch_max_chars]
        return content, degrade_note

    async def _remediate_thin_record(
        candidate: Candidate, first_data: dict[str, Any], config: RunnableConfig
    ) -> dict[str, Any] | None:
        """薄记录补源：定向补搜一次 → 重抽取 → 字段级择优合并。

        以首源记录为基底（来源权威性不变），只把空字段用补源结果填充；
        任何一步失败返回 None（保持首源记录，宁缺勿造）。
        """
        if search is None:
            return None
        name = str(candidate.get("name") or "")
        hint = first_data.get("category") or first_data.get("unit") or ""
        query = f"{name} {hint} 简介".strip()
        try:
            raw = await search.ainvoke({"query": query, "max_results": 3}, config=config)
        except Exception:
            return None
        content = str(raw)
        if not content.strip() or _is_junk_content(content):
            return None
        if len(content) > fetch_max_chars:
            content = content[:fetch_max_chars]
        prompt = EXTRACT_SYSTEM.format(
            name=candidate.get("name") or "",
            unit=first_data.get("unit") or candidate.get("unit") or "（无）",
            content=content,
        )
        try:
            record = cast(RecordDraft, await model(prompt, config))
        except Exception:
            return None
        data = record.model_dump()
        for key in _THIN_FIELDS:
            if not str(first_data.get(key) or "").strip() and str(data.get(key) or "").strip():
                first_data[key] = data[key]
        return first_data

    async def _extract_one(
        candidate: Candidate, config: RunnableConfig
    ) -> tuple[Candidate, dict[str, Any] | None, str | None]:
        """抽取单个候选：(更新后的候选, 记录或 None, 错误或 None)。

        降级本身不是失败（记录照样产出），原因写入 errors 供最终答复
        披露；薄记录补源成功也不是失败，原因写入 notes。
        """
        url = candidate.get("source_url") or ""
        if not url:
            return (
                _copy(candidate, status="failed", note="无来源链接"),
                None,
                None,
            )
        fallback_query = f"{candidate.get('name') or ''} {candidate.get('unit') or ''}".strip()
        content, degrade_note = await _extract_content(url, fallback_query, config)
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
        data["candidate_id"] = candidate.get("id")  # 血缘键：旁路收割的匹配键
        remedy_note: str | None = None
        if thin_retry and _thin_field_count(data) <= _THIN_FIELD_COUNT:
            remediated = await _remediate_thin_record(candidate, data, config)
            if remediated is not None:
                data = remediated
                data["source_url"] = url
                data["candidate_id"] = candidate.get("id")
                remedy_note = "首源信息不足，已补搜一次"
        notes = [part for part in (degrade_note, remedy_note) if part]
        model_notes = str(data.get("notes") or "").strip()
        if model_notes:
            notes.append(model_notes)
        if notes:
            data["notes"] = "；".join(notes)
        return _copy(candidate, status="done"), data, degrade_note

    async def extract_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        candidates = _candidates(state)
        existing = _records(state)
        errors = _errors(state)
        if not candidates:
            return {}
        # 旁路收割：上一轮已抽取的候选零重复消耗（state 已提交的记录
        # 去重后仍以 state 为准——extract 完成后的窗口两者可能并存）。
        harvested, harvested_ids = await _harvest_progress(ctx, config, candidates)
        seen = {(r.get("name") or "", r.get("source_url") or "") for r in existing}
        for harvested_record in harvested:
            if (
                harvested_record.get("name") or "",
                harvested_record.get("source_url") or "",
            ) not in seen:
                existing = [*existing, harvested_record]
        records = existing
        done_names = {(r.get("name") or "", r.get("source_url") or "") for r in existing}
        semaphore = asyncio.Semaphore(concurrency)

        async def _guarded(
            candidate: Candidate,
        ) -> tuple[Candidate, dict[str, Any] | None, str | None]:
            key = (candidate.get("name") or "", candidate.get("source_url") or "")
            cid = candidate.get("id")
            if (
                candidate.get("status") == "done"
                or key in done_names
                or (isinstance(cid, int) and cid in harvested_ids)
            ):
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

        working = list(candidates)
        # 已完成记录按 candidate_id 归档：每次落表都把**全部**已完成记录
        # 嵌入任务行——最终快照必须完整，中止收割也依赖它。
        records_by_cid: dict[Any, dict[str, Any]] = {}
        for harvested_record in harvested:
            records_by_cid[harvested_record.get("candidate_id")] = harvested_record
        # future → 候选位置：as_completed 丢掉顺序，按 id 找位会被重复 id
        # 弄串行；future 本身就是稳定键。
        futures = [asyncio.ensure_future(_guarded(c)) for c in candidates]
        pos_by_future = {f: i for i, f in enumerate(futures)}
        absorbed: set[int] = set()

        def _absorb(
            pos: int,
            updated_candidate: Candidate,
            record: dict[str, Any] | None,
            error: str | None,
        ) -> tuple[list[dict[str, Any]], int]:
            """吸收一个候选结果（幂等：同位置重复吸收只重建任务行）。"""
            nonlocal records
            if pos not in absorbed:
                absorbed.add(pos)
                working[pos] = updated_candidate
                if record is not None:
                    records = [*records, record]
                    records_by_cid[record.get("candidate_id")] = record
                if error:
                    errors.append(f"{updated_candidate.get('name')}: {error}")
            done_count = sum(1 for c in working if c.get("status") == "done")
            rows = display_tasks(working, discovered=True, merged=False, reported=False)
            for row in rows:
                completed = records_by_cid.get(row.get("candidate_id"))
                if completed is not None:
                    row["record"] = completed
            return rows, done_count

        last_rows: list[dict[str, Any]] | None = None
        aborted: BaseException | None = None
        pending = set(futures)
        while pending and aborted is None:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for future in done:
                try:
                    updated_candidate, record, error = future.result()
                except BaseException as exc:
                    # 节点中止（断流取消 / 工具抛 BaseException）：跳出后
                    # 由下方中止收割把已完成结果落旁路表，再原样上抛——
                    # 已抽取的候选不丢，/continue 重放免重付。
                    aborted = exc
                    break
                rows, done_count = _absorb(pos_by_future[future], updated_candidate, record, error)
                # 逐候选进度：完成即全表 emit + 旁路落表（record 嵌入任务
                # 行，emit_plan 只透传 id/goal/status，SSE 契约不受影响）。
                emit_plan(rows, "progress", detail=f"抽取进度 {done_count}/{len(working)}")
                await persist_mining(ctx, config, tasks=rows, cursor=done_count)
                last_rows = rows
        if aborted is not None:
            # 中止收割：取消在途任务（不随节点任务泄漏），已完成的结果
            # 照常落表，然后上抛中止异常。
            for future in futures:
                if not future.done():
                    future.cancel()
            for future in futures:
                if future.done() and not future.cancelled() and future.exception() is None:
                    updated_candidate, record, error = future.result()
                    last_rows, _ = _absorb(pos_by_future[future], updated_candidate, record, error)
            if last_rows is not None:
                done_count = sum(1 for c in working if c.get("status") == "done")
                emit_plan(last_rows, "progress", detail=f"抽取中止（已落表 {done_count}）")
                await persist_mining(ctx, config, tasks=last_rows, cursor=done_count)
            raise aborted
        if last_rows is not None:
            # 完成态复用最后一次带 record 的任务行：最终落表保留血缘，
            # 覆盖"落表后、checkpoint 提交前崩溃"的极端窗口。
            done_count = sum(1 for c in working if c.get("status") == "done")
            emit_plan(last_rows, "progress", detail=f"抽取完成 {done_count}/{len(working)}")
            await persist_mining(ctx, config, tasks=last_rows, cursor=done_count)
        return {"candidates": working, "records": records, "errors": errors}

    return extract_node
