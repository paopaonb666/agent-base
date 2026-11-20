"""miner 节点级测试（ADR-014）：scope / discover / extract 的结构化输出、
降级路径、失败隔离与幂等跳过。"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.config import Settings
from agent_base.core.contracts import ModuleContext
from agent_base.modules.miner.nodes_discover import make_discover_node
from agent_base.modules.miner.nodes_extract import make_extract_node
from agent_base.modules.miner.nodes_scope import make_scope_node
from agent_base.modules.miner.state import Candidate, MinerState
from fakes import FakePlanStore, ScriptedChatModel

# ─────────────────────── 脚本与夹具 ───────────────────────


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}]
    )


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """假搜索工具：返回固定摘要文本。"""
    return f"[1] 张三入选名单\n    URL: https://a.edu/x\n    摘要: {query} 相关结果"


@tool
def web_fetch(url: str, max_length: int = 5000) -> str:
    """假抓取工具：返回固定"正文"。"""
    return f"正文内容 about {url}（截断至 {max_length} 字符）:张三，2018年入选，教授"


def _ctx(
    model: Any, tools: list[Any], *, plan_store: Any = None, **settings: Any
) -> ModuleContext:
    kwargs: dict[str, Any] = {"llm_api_key": "k", "memory_enabled": False, **settings}
    return ModuleContext(
        settings=Settings(**kwargs),
        llm=model,
        checkpointer=InMemorySaver(),
        tools=tools,
        plan_store=plan_store,
    )


def _candidate(name: str = "张三", url: str = "https://a.edu/x", **overrides: Any) -> Candidate:
    base: Candidate = {
        "id": 1,
        "name": name,
        "unit": "清华大学",
        "source_url": url,
        "status": "pending",
        "note": "",
    }
    base.update(overrides)
    return base


_CONFIG = {"configurable": {"thread_id": "miner:t1"}}


# ─────────────────────── scope ───────────────────────


async def test_scope_plans_seed_queries() -> None:
    model = ScriptedChatModel(
        [_structured("SeedPlan", {"queries": ["第一批 名单", "第二批 名单"], "focus": "批次"})]
    )
    node = make_scope_node(_ctx(model, []))
    out = await node({"messages": [HumanMessage("挖掘领军人才")]}, _CONFIG)
    assert out["goal"] == "挖掘领军人才"
    assert out["seed_queries"] == ["第一批 名单", "第二批 名单"]


async def test_scope_resets_data_channels() -> None:
    """同线程二次挖掘：scope 重置数据面通道——records 不与上一轮合流。"""
    model = ScriptedChatModel(
        [_structured("SeedPlan", {"queries": ["第二批 名单"], "focus": ""})]
    )
    node = make_scope_node(_ctx(model, []))
    state: MinerState = {
        "messages": [HumanMessage("换个目标再挖一次")],
        "goal": "上一轮目标",
        "seed_queries": ["上一轮查询"],
        "candidates": [_candidate()],
        "records": [{"name": "张三", "source_url": "https://a.edu/x"}],
        "errors": ["上一轮告警"],
    }
    out = await node(state, _CONFIG)
    assert out["candidates"] == []
    assert out["records"] == []
    assert out["errors"] == []


async def test_scope_falls_back_to_goal_on_bad_output() -> None:
    # 结构化解析失败（脚本给纯文本，无 tool_calls）→ 降级为目标原文。
    model = ScriptedChatModel([AIMessage(content="我不会结构化输出")])
    node = make_scope_node(_ctx(model, []))
    out = await node({"messages": [HumanMessage("挖掘领军人才")]}, _CONFIG)
    assert out["seed_queries"] == ["挖掘领军人才"]


# ─────────────────────── discover ───────────────────────


async def test_discovers_and_normalizes_candidates() -> None:
    model = ScriptedChatModel(
        [
            _structured(
                "CandidateList",
                {
                    "candidates": [
                        {"name": "张三", "unit": "清华大学", "source_url": "https://a.edu/x"},
                        # 同人同单位 → 去重
                        {"name": "张三", "unit": "清华大学", "source_url": "https://b.com/y"},
                        # 无链接 → 丢弃
                        {"name": "李四", "unit": "", "source_url": ""},
                        # 疑似非人物标题 → 丢弃
                        {"name": "关于印发办法", "unit": "", "source_url": "https://c.gov/z"},
                        {"name": "王五", "unit": "北大", "source_url": "https://d.edu/w"},
                    ]
                },
            )
        ]
    )
    node = make_discover_node(_ctx(model, [web_search]))
    state: MinerState = {
        "messages": [],
        "goal": "挖掘领军人才",
        "seed_queries": ["万人计划 名单", "领军人才 名单"],
    }
    out = await node(state, _CONFIG)
    names = [c["name"] for c in out["candidates"]]
    assert names == ["张三", "王五"]
    assert all(c["status"] == "pending" for c in out["candidates"])
    assert out["candidates"][0]["id"] == 1


async def test_discover_without_search_tool_degrades() -> None:
    model = ScriptedChatModel([])
    node = make_discover_node(_ctx(model, []))
    state: MinerState = {"messages": [], "goal": "g", "seed_queries": ["q"]}
    out = await node(state, _CONFIG)
    assert out["candidates"] == []
    assert "web_search" in out["errors"][0]


# ─────────────────────── extract ───────────────────────


async def test_extract_fetches_and_records() -> None:
    model = ScriptedChatModel(
        [
            _structured(
                "RecordDraft",
                {"name": "张三", "unit": "清华大学", "year": "2018", "confidence": "高"},
            )
        ]
    )
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    state: MinerState = {"messages": [], "candidates": [_candidate()]}
    out = await node(state, _CONFIG)
    assert out["candidates"][0]["status"] == "done"
    assert out["records"][0]["name"] == "张三"
    assert out["records"][0]["source_url"] == "https://a.edu/x"  # 以抓取链接为准


async def test_extract_degrades_to_snippets_without_fetch_tool() -> None:
    model = ScriptedChatModel(
        [_structured("RecordDraft", {"name": "张三", "confidence": "低"})]
    )
    node = make_extract_node(_ctx(model, [web_search]))
    state: MinerState = {"messages": [], "candidates": [_candidate()]}
    out = await node(state, _CONFIG)
    assert out["candidates"][0]["status"] == "done"  # 降级不是失败
    assert any("降级" in e for e in out["errors"])
    assert "降级为搜索摘要抽取" in out["records"][0]["notes"]


async def test_extract_single_failure_does_not_break_batch() -> None:
    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """对特定 URL 抛错，其余正常（池内真名 web_fetch）。"""
        if "bad" in url:
            raise RuntimeError("网络炸了")
        return "正文：张三 2018 年入选"

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """对特定查询抛错（模拟李四的摘要回查也失败）。"""
        if "李四" in query:
            raise RuntimeError("搜索也炸了")
        return "摘要：张三"

    model = ScriptedChatModel(
        [
            _structured("RecordDraft", {"name": "张三", "year": "2018"}),
            _structured("RecordDraft", {"name": "李四", "year": "2019"}),
        ]
    )
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    state: MinerState = {
        "messages": [],
        "candidates": [
            _candidate("张三", "https://bad.edu/a"),
            _candidate("李四", "https://bad.edu/b"),
        ],
    }
    out = await node(state, _CONFIG)
    statuses = {c["name"]: c["status"] for c in out["candidates"]}
    assert statuses == {"张三": "done", "李四": "failed"}  # 失败隔离
    assert len(out["records"]) == 1
    assert out["records"][0]["name"] == "张三"
    assert any("李四" in e for e in out["errors"])


async def test_extract_skips_done_candidates_idempotently() -> None:
    model = ScriptedChatModel(
        [_structured("RecordDraft", {"name": "李四", "year": "2019"})]
    )
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    done_candidate = _candidate("张三", "https://a.edu/x", status="done")
    state: MinerState = {
        "messages": [],
        "candidates": [
            done_candidate,
            _candidate("李四", "https://b.edu/y"),
        ],
        "records": [{"name": "张三", "source_url": "https://a.edu/x"}],
    }
    out = await node(state, _CONFIG)
    assert len(out["records"]) == 2  # 旧记录保留 + 仅李四新增
    assert out["records"][1]["name"] == "李四"
    # 张三未被重新抽取（脚本只有一条响应；若重抽会 RuntimeError 崩批次）


async def test_extract_candidate_without_url_fails_cleanly() -> None:
    model = ScriptedChatModel([])
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    state: MinerState = {"messages": [], "candidates": [_candidate("张三", "")]}
    out = await node(state, _CONFIG)
    assert out["candidates"][0]["status"] == "failed"
    assert "无来源链接" in out["candidates"][0]["note"]
    assert out["records"] == []


def test_settings_validator_rejects_bad_fetch_chars() -> None:
    with pytest.raises(ValueError, match="MINER_FETCH_MAX_CHARS"):
        Settings(_env_file=None, llm_api_key="k", miner_fetch_max_chars=10)


# ─────────────────────── 候选级续跑（旁路收割） ───────────────────────


async def test_extract_harvests_records_from_plan_store() -> None:
    """旁路快照里已有候选 1 的 record → 收割跳过，不再消耗模型调用。"""
    store = FakePlanStore()
    await store.save_plan(
        thread_id="miner:t1",
        module="miner",
        tasks=[
            {"id": 1, "goal": "发现候选实体", "status": "done"},
            {
                "id": 2,
                "goal": "抽取：张三",
                "status": "done",
                "candidate_id": 1,
                "record": {
                    "name": "张三",
                    "source_url": "https://a.edu/x",
                    "candidate_id": 1,
                    "year": "2018",
                },
            },
        ],
        cursor=1,
        replans=0,
    )
    model = ScriptedChatModel(
        [_structured("RecordDraft", {"name": "李四", "year": "2019"})]
    )
    node = make_extract_node(
        _ctx(
            model,
            [web_search, web_fetch],
            plan_store=store,
            miner_thin_extract_retry=False,  # 本测试只关心收割，关掉补搜
        )
    )
    state: MinerState = {
        "messages": [],
        "candidates": [
            _candidate("张三", "https://a.edu/x"),
            _candidate("李四", "https://b.edu/y", id=2),
        ],
    }
    out = await node(state, _CONFIG)
    assert len(model.received) == 1  # 只有李四消耗了模型调用
    names = [r["name"] for r in out["records"]]
    assert names == ["张三", "李四"]  # 收割记录在前，新记录在后


async def test_extract_persists_record_per_candidate() -> None:
    """逐候选落表：每个候选完成即 save_plan，任务行带 record/candidate_id。"""
    store = FakePlanStore()
    model = ScriptedChatModel(
        [
            _structured("RecordDraft", {"name": "张三", "year": "2018"}),
            _structured("RecordDraft", {"name": "李四", "year": "2019"}),
        ]
    )
    node = make_extract_node(_ctx(model, [web_search, web_fetch], plan_store=store))
    state: MinerState = {
        "messages": [],
        "candidates": [
            _candidate("张三", "https://a.edu/x"),
            _candidate("李四", "https://b.edu/y", id=2),
        ],
    }
    await node(state, _CONFIG)
    assert store.save_count >= 2  # 每个候选完成至少落表一次
    snapshot = await store.get_plan("miner:t1")
    records = [
        row["record"] for row in snapshot["tasks"] if isinstance(row.get("record"), dict)
    ]
    assert {r["name"] for r in records} == {"张三", "李四"}
    assert all(r.get("candidate_id") for r in records)  # 血缘键在表


async def test_extract_junk_content_fails_cleanly() -> None:
    """抓取与摘要都返回工具提示文本（空结果指引/黑名单文案）→ 判失败，
    不产出基于垃圾文本的假记录。"""

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """返回池的空结果指引文案（正常字符串，非异常）。"""
        return "未找到相关搜索结果。请检查搜索关键词。"

    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """返回韧性黑名单的短路文案。"""
        return (
            "tool 'web_fetch' is temporarily blocked after 3 consecutive failures; "
            "cooldown 55s remaining — use another tool or answer directly"
        )

    model = ScriptedChatModel([])
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    state: MinerState = {"messages": [], "candidates": [_candidate()]}
    out = await node(state, _CONFIG)
    assert out["candidates"][0]["status"] == "failed"
    assert "正文与摘要均不可得" in out["candidates"][0]["note"]
    assert out["records"] == []
    assert len(model.received) == 0  # 垃圾文本不进抽取模型


# ─────────────────────── 薄记录补源 ───────────────────────


async def test_extract_thin_record_remediates_via_search() -> None:
    """首源只抽出骨架行（0 个实质字段）→ 定向补搜一次，字段级择优合并。"""
    model = ScriptedChatModel(
        [
            # 首源抽取：只有姓名（薄记录）
            _structured("RecordDraft", {"name": "张三"}),
            # 补搜抽取：字段丰富
            _structured(
                "RecordDraft",
                {"name": "张三", "unit": "清华大学", "year": "2018", "category": "领军人才"},
            ),
        ]
    )
    node = make_extract_node(_ctx(model, [web_search, web_fetch]))
    state: MinerState = {"messages": [], "candidates": [_candidate()]}
    out = await node(state, _CONFIG)
    record = out["records"][0]
    assert record["unit"] == "清华大学"  # 补源字段并入
    assert record["year"] == "2018"
    assert "补搜" in record["notes"]


async def test_extract_thin_retry_disabled_keeps_single_source() -> None:
    """MINER_THIN_EXTRACT_RETRY=false：骨架行保持原样，不再补搜。"""
    model = ScriptedChatModel(
        [_structured("RecordDraft", {"name": "张三"})]
    )
    node = make_extract_node(
        _ctx(model, [web_search, web_fetch], miner_thin_extract_retry=False)
    )
    state: MinerState = {"messages": [], "candidates": [_candidate()]}
    out = await node(state, _CONFIG)
    assert len(model.received) == 1  # 只有一次抽取调用
    assert "补搜" not in out["records"][0]["notes"]
