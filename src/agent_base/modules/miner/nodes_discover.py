"""discover 节点（ADR-014 阶段 2）：种子查询 → 候选实体清单。

直接调用共享池的 ``web_search``（planner execute 的直调先例：池的
超时/审计包装器在直调路径上同样生效），聚合各查询的结果摘要后交给
结构化输出生成候选清单。规范化：去重（姓名+单位）、去无来源链接项、
截断到 ``miner.max_candidates``。

聚合前预缩（目录 #57）：URL 去重、snippet 截断、标题粗滤全部前置到
LLM 之前——旧实现把 6 查询 × 10 条的原始渲染（含 6 份重复头部与
engine 标签）整体截 60k 直送，非人物线索与重复 URL 占据大量输入。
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

# 聚合摘要的总量上限（预缩后的最终护栏——正常情况远达不到）。
_SNIPPETS_MAX_CHARS = 60_000
# 预缩后单条 snippet 的长度上限（发现只需标题+链接+少量摘要）。
_DISCOVER_SNIPPET_CHARS = 200
# 摘要里疑似非人物实体的粗滤词（标题命中则丢弃该候选线索）。
_NON_PERSON_HINTS = re.compile(r"关于印发|管理办法|实施细则|申报工作的通知")
# format_web_context 的头部行（剥重复：聚合 6 查询会有 6 份）。
_SEARCH_RESULT_HEADER = "以下是从互联网搜索到的相关信息"
_ENTRY_RE = re.compile(r"^\[(\d+)\]\s*(.+)$")


def _find_tool(pool: list[BaseTool], name: str) -> BaseTool | None:
    for tool in pool:
        if tool.name == name:
            return tool
    return None


def _normalize_url(url: str) -> str:
    """URL 归一（#62 抓取缓存键与 #57 聚合去重共用）：去 fragment 与尾斜杠。

    保守归一：query 保留（分页/参数可能改变内容），只去掉确定不影响
    正文的 fragment 与尾斜杠——宁可多抓一次，不可错配内容。
    """
    # scheme+host 小写（R5 探针，2026-11-23）：URL 主机大小写不敏感——
    # 两种书写归成同键，抓取缓存与聚合去重不再重复；路径大小写保留
    # （可能敏感）。
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    head, sep, tail = rest.partition("/")
    url = (scheme.lower() + "://" + head.lower() + sep + tail) if scheme else url
    base, _, fragment = url.partition("#")
    if fragment.startswith("/"):
        # hash 路由的 fragment 是页面路径（账本 解析-07，2026-11-23）：
        # #/list/2018 与 #/list/2019 是不同页面——去掉会把聚合去重折叠
        # 成一条、抓取缓存跨候选串页（A 的正文喂给 B 的抽取）。
        return (base.rstrip("/") + "#" + fragment) if base else url
    return base.rstrip("/")


def _shrink_search_snippets(raws: list[str], *, snippet_chars: int) -> str:
    """聚合前预缩（目录 #57）：解析搜索渲染 → 紧凑条目。

    逐条目处理：剥重复头部与 ``(来源: engine)`` 尾缀；URL 归一去重
    （跨查询聚合的重复结果只保留首条）；非 http/https 的条目丢弃（与
    ``_normalize_candidates`` 的同一条纪律前置）；标题命中
    ``_NON_PERSON_HINTS`` 的条目丢弃（非人物线索不进 prompt）；snippet
    截断。

    解析容错：某路结果完全解析不出条目（无 URL 行）时整段原样保留
    （截断到 snippet_chars×4）——搜索工具输出格式演进时不丢内容，只
    放弃预缩收益。
    """
    compact: list[str] = []
    seen_urls: set[str] = set()
    unparsed: list[str] = []
    for raw in raws:
        found_in_this_raw = False
        current_title = ""
        current_url = ""
        current_snippet = ""
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(_SEARCH_RESULT_HEADER):
                continue
            entry_match = _ENTRY_RE.match(stripped)
            if entry_match:
                if current_url:
                    found_in_this_raw = True
                    compact.extend(
                        _compact_entry(
                            current_title,
                            current_url,
                            current_snippet,
                            snippet_chars=snippet_chars,
                            seen_urls=seen_urls,
                        )
                    )
                current_title, current_url, current_snippet = entry_match.group(2).strip(), "", ""
                continue
            if stripped.startswith("URL:") and current_title:
                current_url = stripped[4:].strip()
                continue
            if stripped.startswith("摘要:") and current_title:
                snippet = re.sub(r"\s*\(来源:\s*[^)]*\)\s*$", "", stripped[3:].strip())
                current_snippet = snippet
                continue
            current_snippet += (" " if current_snippet else "") + stripped
        if current_url:
            found_in_this_raw = True
            compact.extend(
                _compact_entry(
                    current_title,
                    current_url,
                    current_snippet,
                    snippet_chars=snippet_chars,
                    seen_urls=seen_urls,
                )
            )
        elif not found_in_this_raw and raw.strip():
            # 整路解析失败：原样保留（容错，不丢内容）。
            unparsed.append(raw.strip()[: snippet_chars * 4])
    return "\n".join([*compact, *unparsed])[:_SNIPPETS_MAX_CHARS]


def _compact_entry(
    title: str, url: str, snippet: str, *, snippet_chars: int, seen_urls: set[str]
) -> list[str]:
    """单条目预缩：URL 过滤/去重 + 标题粗滤 + snippet 截断。"""
    if not url.lower().startswith(("http://", "https://")):
        return []
    key = _normalize_url(url)
    if key in seen_urls:
        return []
    seen_urls.add(key)
    if _NON_PERSON_HINTS.search(title):
        return []
    snippet = snippet.strip()[:snippet_chars]
    return [f"{title} | {url} | {snippet}"]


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
                result = await search.ainvoke({"query": query, "max_results": 6}, config=config)
                snippets.append(str(result))
            except Exception as exc:
                errors.append(f"搜索失败 {query!r}: {exc}")
        # 聚合前预缩（目录 #57）：去重/粗滤/截断前置到 LLM 之前——发现
        # 只需标题+链接+少量摘要，聚合体从原始渲染的 ~60k 缩到 1/4 以下。
        aggregated = _shrink_search_snippets(snippets, snippet_chars=_DISCOVER_SNIPPET_CHARS)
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
