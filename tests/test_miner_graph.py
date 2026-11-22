"""miner 图端到端测试（ADR-014）：五阶段全通、冲突合并、断点续跑
（sqlite checkpointer + astream(None)）、continue 的完成态空转。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent_base.core.config import Settings
from agent_base.core.contracts import ModuleContext
from agent_base.modules.miner.graph import build_miner_graph
from agent_base.modules.miner.state import MinerState
from fakes import ScriptedChatModel

# ─────────────────────── 脚本与夹具 ───────────────────────


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def _script(one_candidate: bool = True) -> list[AIMessage]:
    """scope → discover → extract(×候选数) 的完整脚本（模型侧）。"""
    scripts = [
        _structured("SeedPlan", {"queries": ["万人计划 名单"], "focus": ""}),
    ]
    candidates = (
        [
            {"name": "张三", "unit": "清华大学", "source_url": "https://a.edu/x"},
        ]
        if one_candidate
        else [
            {"name": "张三", "unit": "清华大学", "source_url": "https://a.edu/x"},
            # 字面与第一条不同（merge 的 NFKC 归一才把它们并作同键）。
            {"name": "张 三", "unit": "清华大学", "source_url": "https://dup.edu/d"},
        ]
    )
    scripts.append(_structured("CandidateList", {"candidates": candidates}))
    for candidate in candidates:
        scripts.append(
            _structured(
                "RecordDraft",
                {
                    "name": candidate["name"],
                    "unit": candidate["unit"],
                    "year": "2018",
                    "confidence": "高",
                },
            )
        )
    return scripts


async def test_full_pipeline_writes_artifacts(tmp_path: Path) -> None:
    from langchain_core.tools import tool

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """假搜索。"""
        return f"[1] 名单\n    URL: https://a.edu/x\n    摘要: {query}"

    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """假抓取。"""
        return "正文：张三，2018年入选科技创新领军人才，教授"

    settings = Settings(
        _env_file=None,
        llm_api_key="k",
        memory_enabled=False,
        miner_artifact_dir=str(tmp_path / "artifacts"),
    )
    graph = build_miner_graph(
        ModuleContext(
            settings=settings,
            llm=ScriptedChatModel(_script()),
            checkpointer=InMemorySaver(),
            tools=[web_search, web_fetch],
        )
    )
    result = await graph.ainvoke(
        {"messages": [("human", "挖掘领军人才名单")]},
        {"configurable": {"thread_id": "miner:g1"}},
    )
    assert result["finished"] is True
    records = result["records"]
    assert len(records) == 1
    assert records[0]["name"] == "张三"
    final = result["messages"][-1].content
    assert "挖掘完成" in str(final)
    # 三份产物落盘
    out_dir = tmp_path / "artifacts" / "g1"
    assert (out_dir / "g1.csv").read_text(encoding="utf-8").count("\n") >= 2
    assert "张三" in (out_dir / "g1.json").read_text(encoding="utf-8")
    assert "| 姓名 |" in (out_dir / "g1.md").read_text(encoding="utf-8")


async def test_merge_marks_conflicts_in_pipeline(tmp_path: Path) -> None:
    """两条记录同键：合并为一条并披露冲突。"""
    from langchain_core.tools import tool

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """假搜索。"""
        return "snippets"

    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """假抓取。"""
        return "正文"

    scripts = _script(one_candidate=False)
    # 第二条 extract 给不同年份 → 规范化后同键 → 冲突。
    # （discover 的规范化去重按"姓名+单位"字面键，"张 三"与"张三"字面
    # 不同不会被发现阶段丢弃；merge 的 NFKC 归一把它们并作同键。）
    scripts[-1] = _structured(
        "RecordDraft",
        {"name": "张 三", "unit": "清华大学", "year": "2019", "confidence": "中"},
    )
    settings = Settings(
        _env_file=None,
        llm_api_key="k",
        memory_enabled=False,
        miner_artifact_dir=str(tmp_path / "artifacts"),
    )
    graph = build_miner_graph(
        ModuleContext(
            settings=settings,
            llm=ScriptedChatModel(scripts),
            checkpointer=InMemorySaver(),
            tools=[web_search, web_fetch],
        )
    )
    result = await graph.ainvoke(
        {"messages": [("human", "挖掘")]},
        {"configurable": {"thread_id": "miner:g2"}},
    )
    records = result["records"]
    assert len(records) == 1  # 同键合并
    assert "[冲突]" in records[0]["notes"]
    assert records[0]["confidence"] == "中"  # 冲突 → 组内最低置信度


# ─────────────────────── 断点续跑（sqlite checkpointer） ───────────────────────


async def _sqlite_graph(tmp_path: Path, model: ScriptedChatModel) -> Any:
    import aiosqlite
    from langchain_core.tools import tool

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """假搜索。"""
        return "[1] 名单\n    URL: https://a.edu/x\n    摘要: q"

    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """假抓取。"""
        return "正文：张三 2018 年入选"

    conn = await aiosqlite.connect(str(tmp_path / "cp.db"))
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    settings = Settings(
        _env_file=None,
        llm_api_key="k",
        memory_enabled=False,
        miner_artifact_dir=str(tmp_path / "artifacts"),
    )
    graph = build_miner_graph(
        ModuleContext(
            settings=settings, llm=model, checkpointer=saver, tools=[web_search, web_fetch]
        )
    )
    return graph


async def test_continue_on_finished_run_is_noop(tmp_path: Path) -> None:
    """已自然跑完的线程：astream(None) 空转结束，不重复消耗模型调用。"""
    model = ScriptedChatModel(_script())
    graph = await _sqlite_graph(tmp_path, model)
    config = {"configurable": {"thread_id": "miner:r1"}}
    await graph.ainvoke({"messages": [("human", "挖掘")]}, config)
    calls_after_run = len(model.received)
    assert calls_after_run == 3  # scope + discover + extract×1
    async for _ in graph.astream(None, config):
        pass  # continue：无 pending 节点 → 零事件
    assert len(model.received) == calls_after_run  # 未新增任何模型调用


async def test_resume_from_mid_pipeline_state(tmp_path: Path) -> None:
    """extract 中断态：astream(None) 重放 extract → merge → report，
    已 done 候选幂等跳过（脚本只含缺失候选的抽取响应）。"""
    from langchain_core.tools import tool

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """假搜索。"""
        return "snippets"

    @tool
    def web_fetch(url: str, max_length: int = 5000) -> str:
        """假抓取。"""
        return "正文：李四 2019 年入选"

    model = ScriptedChatModel(
        [  # 富记录（unit+year）：不触发薄记录补搜
            _structured(
                "RecordDraft",
                {"name": "李四", "unit": "北京大学", "year": "2019", "confidence": "高"},
            )
        ]
    )
    graph = await _sqlite_graph(tmp_path, model)
    config = {"configurable": {"thread_id": "miner:r2"}}
    # 人工构造"extract 进行到一半"的检查点：张三已抽取完成，李四待抽取。
    mid_state: MinerState = {
        "messages": [("human", "挖掘")],
        "goal": "挖掘",
        "seed_queries": ["q"],
        "candidates": [
            {
                "id": 1,
                "name": "张三",
                "unit": "清华大学",
                "source_url": "https://a.edu/x",
                "status": "done",
                "note": "",
            },
            {
                "id": 2,
                "name": "李四",
                "unit": "北京大学",
                "source_url": "https://b.edu/y",
                "status": "pending",
                "note": "",
            },
        ],
        "records": [{"name": "张三", "source_url": "https://a.edu/x", "confidence": "高"}],
        "errors": [],
    }
    await graph.aupdate_state(config, mid_state, as_node="discover")
    async for _ in graph.astream(None, config):
        pass
    snapshot = await graph.aget_state(config)
    values = snapshot.values or {}
    assert values.get("finished") is True
    records = values.get("records") or []
    assert {r["name"] for r in records} == {"张三", "李四"}  # 张三未重抽、李四补齐
    assert len(model.received) == 1  # 只消耗了李四的抽取调用
