"""discover 节点（ADR-014 阶段 2）：种子查询 → 候选实体清单。

直接调用共享池的 ``web_search``（planner execute 的直调先例：池的
超时/审计包装器在直调路径上同样生效），聚合各查询的结果摘要后交给
结构化输出生成候选清单。规范化：去重（姓名+单位）、去无来源链接项、
截断到 ``miner.max_candidates``。
"""

from __future__ import annotations

import re
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from agent_base.core.contracts import ModuleContext
from agent_base.modules.miner.nodes_scope import NodeFn
from agent_base.modules.miner.persist import persist_mining
from agent_base.modules.miner.prompts import DISCOVER_PROMPT
from agent_base.modules.miner.state import (
    Candidate,
    CandidateList,
    MinerState,
    _errors,
    _goal,
    _last_human_text,
    _messages,
    _seed_queries,
)
from agent_base.modules.miner.streaming import display_tasks, emit_plan
from agent_base.modules.miner.structured import make_structured_invoke

# 聚合摘要的总量上限（超出截断——发现只看标题/URL/摘要，无需全文）。
_SNIPPETS_MAX_CHARS = 60_000
# 摘要里疑似非人物实体的粗滤词（标题命中则丢弃该候选线索）。
_NON_PERSON_HINTS = re.compile(r"关于印发|管理办法|实施细则|申报工作的通知")


def _find_tool(pool: list[BaseTool], name: str) -> BaseTool | None:
    for tool in pool:
        if tool.name == name:
            return tool
    return None


def _normalize_candidates(raw: CandidateList, *, max_candidates: int) -> list[Candidate]:
    """模型输出 → 规范化 Candidate 列表：去空、去重、截断。"""
    seen: set[str] = set()
    out: list[Candidate] = []
    for draft in raw.candidates:
        name = (draft.name or "").strip()
        url = (draft.source_url or "").strip()
        if not name or not url.lower().startswith(("http://", "https://")):
            continue
        if _NON_PERSON_HINTS.search(name):
            continue
        unit = (draft.unit or "").strip()
        key = f"{name}|{unit}"
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "id": len(out) + 1,
                "name": name,
                "unit": unit,
                "source_url": url,
                "status": "pending",
                "note": "",
            }
        )
        if len(out) >= max_candidates:
            break
    return out


def make_discover_node(ctx: ModuleContext) -> NodeFn:
    invoke_structured = make_structured_invoke(ctx.llm, CandidateList)
    pool = list(ctx.tools)
    search = _find_tool(pool, "web_search")
    max_candidates = ctx.settings.miner.max_candidates

    async def discover_node(state: MinerState, config: RunnableConfig) -> dict[str, Any]:
        goal = _goal(state) or _last_human_text(_messages(state)) or "（未提供目标）"
        queries = _seed_queries(state)
        errors = _errors(state)
        if search is None:
            note = "共享池中没有 web_search（TOOLKIT_ENABLED 未开启），发现阶段跳过"
            errors.append(note)
            emit_plan(
                display_tasks([], discovered=True, merged=False, reported=False),
                "progress",
                detail=note,
            )
            return {"candidates": [], "errors": errors}
        snippets: list[str] = []
        for query in queries:
            try:
                result = await search.ainvoke({"query": query, "max_results": 10}, config=config)
                snippets.append(str(result))
            except Exception as exc:
                errors.append(f"搜索失败 {query!r}: {exc}")
        aggregated = "\n\n".join(snippets)[:_SNIPPETS_MAX_CHARS]
        try:
            prompt = DISCOVER_PROMPT.format(
                goal=goal, snippets=aggregated, max_candidates=max_candidates
            )
            raw = cast(CandidateList, await invoke_structured(prompt, config))
            candidates = _normalize_candidates(raw, max_candidates=max_candidates)
        except Exception as exc:
            errors.append(f"候选解析失败: {exc}")
            candidates = []
        emit_plan(
            display_tasks(candidates, discovered=True, merged=False, reported=False),
            "progress",
            detail=f"发现 {len(candidates)} 个候选实体",
        )
        await persist_mining(
            ctx,
            config,
            tasks=display_tasks(candidates, discovered=True, merged=False, reported=False),
            cursor=0,
        )
        return {"candidates": candidates, "errors": errors}

    return discover_node
