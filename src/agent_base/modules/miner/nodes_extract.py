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
from agent_base.modules.miner.nodes_discover import (
    _find_tool,
    _normalize_url,
    _shrink_search_snippets,
)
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

# 锚定窗口参数（目录 #63）：正文超过触发长度才做锚定（短文全量送抽取）；
# 命中点前后各取窗口字符数，多处命中合并。抽取只需姓名周边的局部字段，
# 20k 全文直送是 miner 单项最大的输入浪费。
_ANCHOR_TRIGGER_CHARS = 8_000
_ANCHOR_WINDOW_CHARS = 3_000
# 单个 needle 的最大命中数（公示页的导航/版权区可能重复出现姓名）。
_ANCHOR_MAX_HITS = 8
# 窗口拼接的省略标记（模型可见：告诉它正文被裁剪过）。
_ANCHOR_ELLIPSIS = "\n\n……（中略）……\n\n"


def _anchor_window(content: str, name: str, unit: str, *, max_chars: int) -> str:
    """实体抽取的锚定窗口（目录 #63）：超长正文按姓名/单位命中点取局部。

    命中点前后各取 ``_ANCHOR_WINDOW_CHARS`` 字符，多处命中取并集（相邻
    合并、以省略标记衔接），窗口总量受 ``_ANCHOR_TRIGGER_CHARS`` 约束
    （并集超限时保留靠前的窗口）；锚定 miss 回退现状语义（头部截断）
    ——保底：宁可全文，不可丢实体。短正文原样直过。
    """
    if len(content) <= _ANCHOR_TRIGGER_CHARS:
        return content[:max_chars]
    anchors: list[int] = []
    for needle in (name, unit):
        needle = needle.strip()
        if len(needle) < 2:
            continue
        start = 0
        for _ in range(_ANCHOR_MAX_HITS):
            index = content.find(needle, start)
            if index < 0:
                break
            anchors.append(index)
            start = index + len(needle)
    if not anchors:
        return content[:max_chars]
    spans: list[list[int]] = []
    for index in sorted(anchors):
        low = max(0, index - _ANCHOR_WINDOW_CHARS)
        high = min(len(content), index + _ANCHOR_WINDOW_CHARS)
        if spans and low <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], high)
        else:
            spans.append([low, high])
    merged = _ANCHOR_ELLIPSIS.join(content[low:high] for low, high in spans)
    return merged[:_ANCHOR_TRIGGER_CHARS]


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

    async def _fetch_shared(
        url: str, config: RunnableConfig, fetch_cache: dict[str, asyncio.Task[str]]
    ) -> str:
        """同 URL 抓取共享（目录 #62）：并发候选共享同一 asyncio task。

        名单页场景 40 个候选共享 1 个公示页 URL——逐候选独立抓取时同一
        20k 页面被抓 40 次、作为 40 份独立 prompt 内容发送 40 次。共享
        task 让同一页只抓一次；task 的异常对所有等待者重放（各自走自己
        的降级搜索）。共享 task 不占抽取信号量（它由首个请求者启动），
        抓取是轻 I/O，不改变抽取本身的并发上限语义。
        """
        assert fetch is not None  # 调用契约：仅 fetch 在位时进入（_extract_content 守卫）
        key = _normalize_url(url)
        task = fetch_cache.get(key)
        if task is None:
            task = asyncio.ensure_future(
                fetch.ainvoke({"url": url, "max_length": fetch_max_chars}, config=config)
            )
            fetch_cache[key] = task
        raw = await task
        return str(raw)

    async def _extract_content(
        url: str,
        fallback_query: str,
        config: RunnableConfig,
        fetch_cache: dict[str, asyncio.Task[str]] | None = None,
    ) -> tuple[str, str | None]:
        """正文获取两级降级：fetch（MCP web_fetch）→ 搜索摘要。

        垃圾文本防护贯穿两级：池的空结果指引/黑名单短路文案是正常
        字符串返回，命中特征即视为该级无正文、转入下一级。返回
        (正文, 降级说明或 None)。

        ``fetch_cache``（目录 #62）：节点调用内的 URL→抓取 task 共享表
        ——名单页场景 N 个候选共用同一公示页，并发共享同一 asyncio
        task（同一页只抓一次）；task 的异常对所有等待者重放（各自走
        自己的降级搜索，互不重抓）。
        """
        content = ""
        degrade_note: str | None = None
        if fetch is not None:
            try:
                if fetch_cache is not None:
                    content = await _fetch_shared(url, config, fetch_cache)
                else:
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
                # 剥格式只留条目行（目录 #60）：降级内容是 format_web_context
                # 的渲染（头部/URL/摘要行），此前整段当"正文"送抽取。
                content = _shrink_search_snippets([str(raw)], snippet_chars=200)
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
        data = record.model_dump(exclude_none=True)
        for key in _THIN_FIELDS:
            if not str(first_data.get(key) or "").strip() and str(data.get(key) or "").strip():
                first_data[key] = data[key]
        return first_data

    async def _extract_one(
        candidate: Candidate,
        config: RunnableConfig,
        fetch_cache: dict[str, asyncio.Task[str]] | None = None,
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
        content, degrade_note = await _extract_content(url, fallback_query, config, fetch_cache)
        if not content.strip():
            return (
                _copy(candidate, status="failed", note="正文与摘要均不可得"),
                None,
                degrade_note,
            )
        # 锚定窗口（目录 #63）：超长正文按姓名/单位命中点取局部窗口——
        # 抽取只需姓名周边字段；锚定 miss 由 _anchor_window 回退全文头部
        # （保底语义不变）。
        content = _anchor_window(
            content,
            str(candidate.get("name") or ""),
            str(candidate.get("unit") or ""),
            max_chars=fetch_max_chars,
        )
        prompt = EXTRACT_SYSTEM.format(
            name=candidate.get("name") or "",
            unit=candidate.get("unit") or "（无）",
            content=content,
        )
        record = cast(RecordDraft, await model(prompt, config))
        # exclude_none（目录 #65）：Optional 字段缺失时省键——旁路落表与
        # JSON 产物不再携带空键。
        data = record.model_dump(exclude_none=True)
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
            # 批内幂等占位（账本 解析-06，2026-11-23）：done_names 快照只含
            # 批前记录——同 (name, source_url) 不同 unit 拼写的候选会各自
            # 跑一次模型、落两条同键记录。先占位再抽取，批内后续同名键
            # 直接跳过（失败不回滚：批内不重试同键）。
            done_names.add(key)
            async with semaphore:
                try:
                    return await _extract_one(candidate, config, fetch_cache)
                except Exception as exc:
                    return (
                        _copy(candidate, status="failed", note=f"抽取失败: {str(exc)[:120]}"),
                        None,
                        str(exc)[:200],
                    )

        # 同 URL 抓取共享表（目录 #62）：节点调用内的 URL→task 映射，
        # 生命周期与本次抽取一致（continue 重放是新调用、新缓存——已完成
        # 候选本就被旁路收割跳过，缓存丢失无重复代价）。
        fetch_cache: dict[str, asyncio.Task[str]] = {}
        try:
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
                    rows, done_count = _absorb(
                        pos_by_future[future], updated_candidate, record, error
                    )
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
                        last_rows, _ = _absorb(
                            pos_by_future[future], updated_candidate, record, error
                        )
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
        finally:
            # 共享抓取任务清理（目录 #62）：正常完成时全部已 done（每个请
            # 求者都 await 过，cancel 是无害 no-op）；中止路径可能有共享
            # task 仍在途——取消，不让抓取任务泄漏出节点生命周期。
            for task in fetch_cache.values():
                if not task.done():
                    task.cancel()
            # 抽取任务一并取消（R3-6）：节点被取消（客户端断流）时只清
            # fetch_cache 的话，停在模型调用/信号量上的 _guarded 任务照常
            # 跑完、排队的候选抢占信号量**发起新的模型调用**——断开后
            # token 消耗不停，与 sse 取消契约矛盾。
            for future in futures:
                if not future.done():
                    future.cancel()
            leftover = [task for task in fetch_cache.values() if not task.done()]
            await asyncio.gather(*futures, *leftover, return_exceptions=True)
        return {"candidates": working, "records": records, "errors": errors}

    return extract_node
