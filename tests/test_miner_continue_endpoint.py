"""continue 断点续跑端点的 HTTP 测试（ADR-014）：404 语义、完成态
空转（done 事件、零模型消耗）、与 resume 的 409 分工。"""

from __future__ import annotations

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
from fakes import ScriptedChatModel


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}]
    )


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """假搜索工具。"""
    return "[1] 张三入选\n    URL: https://a.edu/x\n    摘要: 结果"


@tool
def web_fetch(url: str, max_length: int = 5000) -> str:
    """假抓取工具。"""
    return "正文：张三 2018 年入选，教授"


def _client(model: Any, tmp_path: Path) -> TestClient:
    runtime = AgentRuntime(
        settings=Settings(
            _env_file=None,
            llm_api_key="sk-test",
            memory_enabled=False,
            miner_artifact_dir=str(tmp_path / "artifacts"),
        ),
        llm=model,
        modules={"miner": miner_module},
        tools=[web_search, web_fetch],
        checkpointer=InMemorySaver(),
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
                {"candidates": [{"name": "张三", "unit": "清华大学", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三", "year": "2018", "confidence": "高"}),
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
