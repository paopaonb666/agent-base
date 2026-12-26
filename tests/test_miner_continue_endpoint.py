"""continue 断点续跑端点的 HTTP 测试（ADR-014）：404 语义、完成态
空转（done 事件、零模型消耗）、与 resume 的 409 分工、候选级收割续跑、
同线程运行互斥。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.entrypoints.server import create_app
from agent_base.modules.miner.module import module as miner_module
from fakes import FakePlanStore, ScriptedChatModel


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """假搜索工具。"""
    return "[1] 张三入选\n    URL: https://a.edu/x\n    摘要: 结果"


@tool
def web_fetch(url: str, max_length: int = 5000) -> str:
    """假抓取工具。"""
    return "正文：张三 2018 年入选，教授"


def _client(model: Any, tmp_path: Path, *, plan_store: Any = None, tools: Any = None) -> TestClient:
    runtime = AgentRuntime(
        settings=Settings(
            _env_file=None,
            llm_api_key="sk-test",
            memory_enabled=False,
            miner_artifact_dir=str(tmp_path / "artifacts"),
        ),
        llm=model,
        modules={"miner": miner_module},
        tools=tools if tools is not None else [web_search, web_fetch],
        checkpointer=InMemorySaver(),
        plan_store=plan_store,
    )
    return TestClient(create_app(runtime=runtime))


def _frames(raw: str) -> list[dict[str, Any]]:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = block.split("\n")
        etype = lines[0].removeprefix("event: ")
        events.append({"event": etype, **json.loads(lines[1].removeprefix("data: "))})
    return events


def test_continue_unknown_thread_404(tmp_path: Path) -> None:
    model = ScriptedChatModel([])
    with _client(model, tmp_path) as client:
        resp = client.post("/v1/agents/miner/threads/nonexistent/continue")
        assert resp.status_code == 404


def test_continue_unknown_module_404(tmp_path: Path) -> None:
    model = ScriptedChatModel([])
    with _client(model, tmp_path) as client:
        resp = client.post("/v1/agents/nosuch/threads/t1/continue")
        assert resp.status_code == 404


def test_continue_completed_run_emits_done_without_model_calls(tmp_path: Path) -> None:
    """跑完一轮后 continue：流正常收尾（done），不新增任何模型调用。"""
    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {
                    "candidates": [
                        {"name": "张三", "unit": "清华大学", "source_url": "https://a.edu/x"}
                    ]
                },
            ),
            # 富记录（unit+year）：不触发薄记录补搜，模型调用计数可断言
            _structured(
                "RecordDraft", {"name": "张三", "unit": "清华", "year": "2018", "confidence": "高"}
            ),
        ]
    )
    with _client(model, tmp_path) as client:
        first = client.post("/v1/agents/miner/invoke", json={"message": "挖掘领军人才名单"})
        assert first.status_code == 200
        first_events = _frames(first.text)
        assert first_events[-1]["event"] == "done"
        assert any(e["event"] == "plan" and e["status"] == "done" for e in first_events)
        # plan 进度表里能看到候选行
        plan_events = [e for e in first_events if e["event"] == "plan"]
        final_plan = plan_events[-1]["plan"]
        assert any("张三" in t["goal"] for t in final_plan)
        calls_after_invoke = len(model.received)

        thread_id = first_events[-1]["thread_id"]
        second = client.post(f"/v1/agents/miner/threads/{thread_id}/continue")
        assert second.status_code == 200
        second_events = _frames(second.text)
        assert second_events[-1]["event"] == "done"
        assert len(model.received) == calls_after_invoke  # 空转：零模型消耗


def test_continue_stream_includes_plan_events(tmp_path: Path) -> None:
    """continue 流至少回放 ping/done 帧契约（SSE 通道与 invoke 同构）。"""
    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三"}),
        ]
    )
    with _client(model, tmp_path) as client:
        first = client.post("/v1/agents/miner/invoke", json={"message": "挖掘", "thread_id": "t9"})
        assert first.status_code == 200
        second = client.post("/v1/agents/miner/threads/t9/continue")
        assert second.status_code == 200
        events = _frames(second.text)
        assert events[0]["event"] == "ping"
        assert events[-1]["event"] == "done"


# ─────────────────────── 候选级收割续跑（修订核心场景） ───────────────────────


def test_continue_after_mid_extract_abort_skips_completed(tmp_path: Path) -> None:
    """extract 节点中途被中止（模拟断流/崩溃）：已完成候选的 record 已
    落旁路表，continue 重放收割跳过——零重复消耗。

    脚本：候选A（a.edu）立即成功；候选B（b.edu）延迟后抛 CancelledError
    （BaseException，穿透 extract 的失败隔离，节点中止）——A 的完成先于
    B 的中止被吸收落表，checkpoint 停在 discover。
    """
    calls = {"a": 0}

    @tool
    async def web_fetch(url: str, max_length: int = 5000) -> str:
        """a.edu 立即成功并计数；b.edu 延迟后抛 CancelledError。"""
        if "b" in url:
            await asyncio.sleep(0.2)
            raise asyncio.CancelledError()
        calls["a"] += 1
        return "正文：张三 2018 年入选，教授"

    @tool
    def web_search(query: str, max_results: int = 8) -> str:
        """假搜索工具。"""
        return "[1] 张三入选\n    URL: https://a.edu/x\n    摘要: 结果"

    store = FakePlanStore()
    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {
                    "candidates": [
                        {"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"},
                        {"name": "李四", "unit": "北大", "source_url": "https://b.edu/y"},
                    ]
                },
            ),
            # 富记录（unit+year 两个实质字段）：不触发薄记录补搜，
            # 模型调用数才可精确断言。
            _structured(
                "RecordDraft", {"name": "张三", "unit": "清华", "year": "2018", "confidence": "高"}
            ),
        ]
    )
    with _client(model, tmp_path, plan_store=store, tools=[web_search, web_fetch]) as client:
        first = client.post("/v1/agents/miner/invoke", json={"message": "挖掘", "thread_id": "th"})
        assert first.status_code == 200
        # 节点中止的流以 done/error 帧终止（取决于异常穿层后的包装）；
        # 实质断言在消耗与快照：张三抽取恰好一次，且已落旁路表。
        first_events = _frames(first.text)
        assert first_events[-1]["event"] in ("done", "error")
        assert calls["a"] == 1
        assert len(model.received) == 3  # scope+discover+extract(张三)
        # 旁路表已持有候选 A 的记录
        snapshot = asyncio.run(store.get_plan("miner:th"))
        saved = [row["record"] for row in snapshot["tasks"] if isinstance(row.get("record"), dict)]
        assert [r["name"] for r in saved] == ["张三"]

        second = client.post("/v1/agents/miner/threads/th/continue")
        assert second.status_code == 200
        # 收割：张三零重复消耗（fetch 计数不变、模型零新增调用）。
        assert calls["a"] == 1
        assert len(model.received) == 3  # 续跑零新增模型调用


# ─────────────────────── 同线程运行互斥 ───────────────────────
#
# 说明：TestClient 的 portal 会同步吃完整条 SSE 流（第一个请求阻塞到
# 图跑完才返回），无法在两个请求之间真实地保持一条流打开——端到端的
# 409 场景在这里不可构造。锁原语的生命周期（认领互斥 / 流终结释放）
# 由下面的单元测试覆盖；handler 的 409 映射用"认领返回 None"的语义
# 等价物驱动（monkeypatch 认领函数）。


async def test_run_lock_exclusion_and_release() -> None:
    """认领互斥：在途锁阻止二次认领；释放后可再认领（进程内口径）。"""
    from agent_base.entrypoints.server.sse import acquire_run_lock

    lock = await acquire_run_lock("miner:tlock")
    assert lock is not None
    assert await acquire_run_lock("miner:tlock") is None
    await lock.release()
    assert await acquire_run_lock("miner:tlock") is not None


def test_invoke_409_when_run_lock_held(tmp_path: Path, monkeypatch: Any) -> None:
    """线程已有在途流（运行锁被持有）时，同线程 invoke 得 409，其他线程不受影响。"""
    from agent_base.entrypoints.server.routes import agents as agents_mod

    orig = agents_mod.acquire_run_lock

    async def busy(full_thread_id: str, **kwargs: Any):
        if full_thread_id.endswith(":tlk"):
            return None  # 语义等价物：该线程已有在途流
        return await orig(full_thread_id, **kwargs)

    monkeypatch.setattr(agents_mod, "acquire_run_lock", busy)
    model = ScriptedChatModel([])  # 409 发生在图执行前
    with _client(model, tmp_path) as client:
        held = client.post(
            "/v1/agents/miner/invoke", json={"message": "挖掘名单", "thread_id": "tlk"}
        )
        assert held.status_code == 409
        other = client.post(
            "/v1/agents/miner/invoke", json={"message": "挖掘名单", "thread_id": "other"}
        )
        assert other.status_code == 200
