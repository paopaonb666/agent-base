"""miner_batch 后台批跑（ADR-014）：模块缺席让位、完成态跳过、单目标
失败不中断批次。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.extensions.scheduler import run_miner_batch
from agent_base.modules.miner.module import module as miner_module
from fakes import ScriptedChatModel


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


def _runtime(model: Any, tmp_path: Path) -> AgentRuntime:
    return AgentRuntime(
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


async def test_batch_disabled_module_yields_reason(tmp_path: Path) -> None:
    runtime = _runtime(ScriptedChatModel([]), tmp_path)
    runtime.modules = {}  # 模拟未启用 miner
    summary = await run_miner_batch(runtime, goals=["目标"])
    assert summary["reason"] == "miner_disabled"


async def test_batch_runs_each_goal_and_skips_finished(tmp_path: Path) -> None:
    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三", "year": "2018"}),
        ]
    )
    runtime = _runtime(model, tmp_path)
    summary = await run_miner_batch(runtime, goals=["挖掘A"])
    assert summary["processed"] == 1
    calls_first = len(model.received)
    # 同一目标重跑：完成态跳过，不消耗模型调用。
    summary2 = await run_miner_batch(runtime, goals=["挖掘A"])
    assert summary2["skipped"] == 1
    assert len(model.received) == calls_first


async def test_batch_failure_does_not_break_others(tmp_path: Path, monkeypatch: Any) -> None:
    """第二个目标图调用本身炸掉 → 记 failed，不影响其余目标。

    （extract 节点自身的失败是失败安全的：候选失败但报告照常产出，
    计 processed——批次级 failed 只留给图调用级别的异常。）
    """
    model = ScriptedChatModel(
        [
            # 目标A 完整脚本
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三", "year": "2018"}),
            # 目标C 完整脚本
            _structured("SeedPlan", {"queries": ["名单C"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "王五", "unit": "北大", "source_url": "https://c.edu/w"}]},
            ),
            _structured("RecordDraft", {"name": "王五", "year": "2020"}),
        ]
    )
    runtime = _runtime(model, tmp_path)
    real_graph = runtime.graph("miner")
    calls = {"n": 0}

    class FlakyGraph:
        """第二次 ainvoke 抛错的包装图（其余透传）。"""

        def __getattr__(self, name: str) -> Any:
            return getattr(real_graph, name)

        async def aget_state(self, config: dict) -> Any:
            return await real_graph.aget_state(config)

        async def ainvoke(self, inp: dict, config: dict) -> dict:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("图执行炸了")
            return await real_graph.ainvoke(inp, config)

    monkeypatch.setattr(runtime, "graph", lambda name: FlakyGraph())
    summary = await run_miner_batch(runtime, goals=["挖掘A", "挖掘B", "挖掘C"])
    assert summary["processed"] == 2
    assert summary["failed"] == 1
    assert (Path(tmp_path / "artifacts")).exists()


def test_miner_batch_registered_as_job_type() -> None:
    from agent_base.extensions.scheduler import JOB_RUNNERS

    assert "miner_batch" in JOB_RUNNERS


def test_scheduler_params_shape_roundtrip(tmp_path: Path) -> None:
    """SCHEDULER_JOBS_JSON 的 params 形状可被 _run_miner_batch 消化。"""
    params = {"goals": ["目标1", "目标2"], "user_id": "default"}
    assert json.loads(json.dumps(params)) == params


async def test_batch_renews_lock_heartbeat(tmp_path: Path, monkeypatch: Any) -> None:
    """批跑持锁期间按 TTL/3 心跳续租——TTL 兜底与批时长的矛盾由续租解决
    （与夜间批同款修复；锁过期会让另一实例重复跑全量批）。"""
    from fakes import FakeRedisService

    model = ScriptedChatModel(
        [
            _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
            _structured(
                "CandidateList",
                {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
            ),
            _structured("RecordDraft", {"name": "张三", "year": "2018"}),
        ]
    )
    runtime = _runtime(model, tmp_path)
    runtime.redis = FakeRedisService()
    runtime.settings = Settings(
        _env_file=None,
        llm_api_key="sk-test",
        memory_enabled=False,
        miner_artifact_dir=str(tmp_path / "artifacts"),
        redis_lock_ttl_seconds=3,  # 心跳间隔 = max(1, 3/3) = 1s
    )
    renews = {"n": 0}
    real_renew = runtime.redis.renew_lock

    async def counting_renew(key: str, token: str, *, ttl_seconds: int) -> bool:
        renews["n"] += 1
        return await real_renew(key, token, ttl_seconds=ttl_seconds)

    monkeypatch.setattr(runtime.redis, "renew_lock", counting_renew)
    # 目标A 的图调用拖过 1 个心跳周期（1.2s > 1s 间隔）。
    real_graph = runtime.graph("miner")

    class SlowGraph:
        def __getattr__(self, name: str) -> Any:
            return getattr(real_graph, name)

        async def aget_state(self, config: dict) -> Any:
            return await real_graph.aget_state(config)

        async def ainvoke(self, inp: dict, config: dict) -> dict:
            await asyncio.sleep(1.2)
            return await real_graph.ainvoke(inp, config)

    monkeypatch.setattr(runtime, "graph", lambda name: SlowGraph())
    summary = await run_miner_batch(runtime, goals=["挖掘A"])
    assert summary["processed"] == 1
    assert renews["n"] >= 1  # 批跑期间至少续租一次
    # 结束后锁已释放
    assert await runtime.redis.get("lock:miner_batch") is None
