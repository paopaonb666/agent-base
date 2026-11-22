"""执行与韧性层缺陷猎捕回归锁（批次 2，2026-11-22，账本 X1-X10）。

十条全部来自全新上下文对抗审查的实测验证后转正（审查脚本是 RED 证据，
本文件是修复后的回归锁，关键锁配变异咬合说明）：

- X1 审批门执行器吞工具内嵌套 interrupt（与 ToolNode 语义背离）；
- X2 SDK 静默重试与 ResilientLLM 叠加（429 放大 9 倍）；
- X3 取消把进行中工具记成"成功"清零健康账本；
- X4 ResilientLLM 对确定性 4xx 盲重试；
- X5 build_llm 未设 timeout（SDK read=600s，包装后 3×600s）；
- X6 LLM 失败在 metrics 不可见（只实现 on_llm_end）；
- X7 自定义 base_url 下流式 token 用量恒 0（未请求 include_usage）；
- X8 修复预算 TTL 在 <256 条目时永不生效（规模门槛短路）；
- X9 fast 档工具轮非流式回退不可取消（语义声明 + 超时兜底）；
- X10 错误分类裸子串 "429" 误匹配（"row 1429" 判 transient）。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ValidationError

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.llm import LlmUsageMeter, ResilientLLM, build_llm
from agent_base.core.tool_resilience import (
    ToolErrorReporter,
    ToolHealthRegistry,
    ToolResilience,
    classify_tool_error,
)
from agent_base.core.tools import build_tool_pool
from agent_base.entrypoints.server import create_app
from agent_base.extensions.metrics import TOOL_METRICS, LlmMetrics
from agent_base.modules.chat.module import ChatModule
from fakes import ScriptedChatModel


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _validation_error() -> ValidationError:
    class _StrictArgs(BaseModel):
        limit: int
        query: str

    try:
        _StrictArgs(limit="十", query="ok")  # type: ignore[arg-type]
    except ValidationError as exc:
        return exc
    raise AssertionError("unreachable")


def _frames(raw: str) -> list[dict[str, Any]]:
    import json

    return [
        {
            "event": block.split("\n")[0].removeprefix("event: "),
            **json.loads(block.split("\n")[1].removeprefix("data: ")),
        }
        for block in raw.strip().split("\n\n")
    ]


# ── X1：嵌套 interrupt 透传 ───────────────────────────────────────────


@tool
def nested_hitl(x: int) -> str:
    """内嵌 interrupt 的工具（subgraph-as-tool 场景）。"""
    from langgraph.types import interrupt

    answer = interrupt({"prompt": "nested", "x": x})
    return f"done:{answer}"


def _approval_client(model: Any) -> Any:
    runtime = AgentRuntime(
        settings=_settings(tool_approval_enabled=True, tool_approval_tools="nested_hitl"),
        llm=model,
        modules={"chat": ChatModule()},
        tools=[nested_hitl],
        checkpointer=InMemorySaver(),
    )
    return create_app(runtime=runtime)


def test_nested_interrupt_not_swallowed_by_gate_executor() -> None:
    """X1：工具内 interrupt 必须让图暂停，不得转成错误 ToolMessage。"""
    model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "nested_hitl", "args": {"x": 1}, "id": "call_1", "type": "tool_call"}
                ],
            ),
            AIMessage(content="已执行"),
        ]
    )
    from fastapi.testclient import TestClient

    with TestClient(_approval_client(model)) as client:
        first = client.post("/v1/agents/chat/invoke", json={"message": "go"})
        assert first.status_code == 200
        thread_id = next(
            e["thread_id"] for e in _frames(first.text) if e["event"] == "approval_request"
        )
        second = client.post(
            f"/v1/agents/chat/threads/{thread_id}/resume",
            json={"decisions": {"call_1": {"action": "approve"}}},
        )
        assert second.status_code == 200
        events = _frames(second.text)
        deltas = [e.get("content", "") for e in events if e["event"] == "delta"]
        assert not any("tool execution failed" in d for d in deltas), (
            f"嵌套 interrupt 被吞成错误 ToolMessage：{deltas}"
        )
        # 正向锚定（终审-10）：工具内的 interrupt 让图在工具轮暂停——
        # 模型未被再次调用（"已执行"收尾 delta 不存在），流以 done 收口。
        # （sse 对非门形态的嵌套载荷记日志丢弃，见账本观察项。）旧吞没
        # 行为下工具产出错误 ToolMessage → 模型被调用 → "已执行"出现，
        # 本断言红。
        assert not any("已执行" in d for d in deltas), (
            "嵌套 interrupt 被吞后图继续跑完（正向锚定失败）"
        )
        assert events[-1]["event"] == "done", f"流未正常收口：{events[-1]}"


# ── X2/X5/X7：build_llm 客户端参数 ────────────────────────────────────


def test_build_llm_disables_sdk_retries_and_bounds_timeout() -> None:
    """X2/X5/X7：max_retries=0、request_timeout=300、stream_usage=True。"""
    client = build_llm(_settings())
    assert getattr(client, "max_retries", None) == 0, "SDK 静默重试未关闭（X2）"
    assert float(getattr(client, "request_timeout", 0) or 0) == 300.0, "挂钟上界缺失（X5）"
    assert getattr(client, "stream_usage", None) is True, "include_usage 未请求（X7）"


def test_config_gap_llm_request_timeout_rejects_inf() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _settings(llm={"request_timeout_seconds": float("inf")})


# ── X4：确定性错误不烧重试 ────────────────────────────────────────────


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class _CountingPrimary:
    def __init__(self, status_code: int) -> None:
        self.calls = 0
        self._status_code = status_code

    async def ainvoke(self, messages: Any) -> Any:
        self.calls += 1
        raise _StatusError(self._status_code)


def test_resilient_llm_does_not_retry_deterministic_4xx() -> None:
    """X4：400 不重试——主调 1 次、直接回退。"""
    primary = _CountingPrimary(400)
    fallback_calls: list[Any] = []

    class _Fallback:
        async def ainvoke(self, messages: Any) -> Any:
            fallback_calls.append(messages)
            return "fallback"

    llm = ResilientLLM(primary, fallback=_Fallback(), max_retries=2, base_delay=0.01)
    out = asyncio.run(llm.ainvoke([("human", "hi")]))
    assert primary.calls == 1, f"确定性 400 被重试 {primary.calls} 次"
    assert out == "fallback" and len(fallback_calls) == 1


def test_resilient_llm_still_retries_transient_429() -> None:
    """429 仍重试（瞬时），耗尽后回退。"""
    primary = _CountingPrimary(429)

    class _Fallback:
        async def ainvoke(self, messages: Any) -> Any:
            return "fallback"

    llm = ResilientLLM(primary, fallback=_Fallback(), max_retries=2, base_delay=0.01)
    out = asyncio.run(llm.ainvoke([("human", "hi")]))
    assert primary.calls == 3, "429 应重试到耗尽（1+2）"
    assert out == "fallback"


# ── X6：失败调用计入 metrics ──────────────────────────────────────────


def test_usage_meter_counts_errors() -> None:
    """X6：on_llm_error 必须存在并计次（故障期观测面不全零）。"""
    metrics = LlmMetrics()
    meter = LlmUsageMeter("main", metrics=metrics)
    handler = getattr(meter, "on_llm_error", None)
    assert handler is not None, "on_llm_error 未实现：故障期观测面全零（X6）"
    handler(RuntimeError("connection refused"))
    rendered = metrics.render()
    assert 'llm_calls_total{profile="main"} 1' in rendered, f"失败调用未计次：{rendered!r}"


# ── X8：修复预算 TTL 生效 ─────────────────────────────────────────────


def test_repair_budget_expires_after_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """X8：TTL 过期后预算失效——第 3 次失败重新计数，不给终止性反馈。"""
    reporter = ToolErrorReporter(max_repair_attempts=3)
    monkeypatch.setattr(reporter, "_repair_ttl_seconds", 0.01)
    reporter.handle(_validation_error(), tool="t")
    reporter.handle(_validation_error(), tool="t")
    import time as _time

    _time.sleep(0.02)
    text = reporter.handle(_validation_error(), tool="t")
    assert "STOP calling this tool" not in text, f"TTL 过期后预算未失效：{text}"
    assert "attempt 1/3" in text


def test_repair_budget_terminal_without_expiry() -> None:
    """既有契约不回退：TTL 内第 3 次仍是终止性反馈。"""
    reporter = ToolErrorReporter(max_repair_attempts=3)
    reporter.handle(_validation_error(), tool="t")
    reporter.handle(_validation_error(), tool="t")
    assert "STOP calling this tool" in reporter.handle(_validation_error(), tool="t")


# ── X10：状态码词边界 ─────────────────────────────────────────────────


def test_classify_numeric_substring_not_transient() -> None:
    """X10："row 1429" 不得命中 429（裸子串误判 transient 烧退避）。"""
    assert classify_tool_error(RuntimeError("cannot parse row 1429")) == "permanent"
    assert classify_tool_error(RuntimeError("rate limit exceeded, retry after 429")) == "transient"


# ── X3：取消不改健康账本 ──────────────────────────────────────────────


async def test_cancelled_tool_preserves_health_ledger() -> None:
    """X3：取消中的调用不得清零连续失败计数（否则冷却永不触发）。"""

    @tool
    async def hanging() -> str:
        """挂到被取消。"""
        await asyncio.sleep(30)
        return "never"

    registry = ToolHealthRegistry(
        blacklist_threshold=3,
        blacklist_cooldown_seconds=60,
        blacklist_max_cooldown_seconds=60,
        global_failure_window_seconds=60,
        global_failure_budget=100,
    )
    resilience = ToolResilience(registry=registry, reporter=ToolErrorReporter(registry=registry))
    registry.record("hanging", "error")
    registry.record("hanging", "error")  # 连续失败 2/3（未达阈值，不在冷却）
    pool = build_tool_pool({"m": _FakeModule("m", [hanging])}, timeout=10, resilience=resilience)
    wrapped = pool[0]
    task = asyncio.create_task(wrapped.ainvoke({}))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # 行为断言：取消后第 3 次真实失败应触发黑名单（计数 2+1=3=阈值）。
    # 旧实现把取消落成 ok（note_success + record("ok") 清零），第 3 次
    # 失败数不出冷却——取消在吞掉健康账本。
    registry.record("hanging", "error")
    blocked = registry.snapshot()["blocked_tools"]
    assert "hanging" in blocked, f"取消清零了健康账本，冷却未触发（X3）：{list(blocked)}"


class _FakeModule:
    """最小化 AgentModule 替身（同 test_tools.py）。"""

    def __init__(self, name: str, tools: list[Any]) -> None:
        self.name = name
        self.description = "stand-in"
        self._tools = tools

    def get_tools(self) -> list[Any]:
        return self._tools


async def test_cancelled_tool_metrics_distinct_status() -> None:
    """X3 附属（终审-1 重写）：取消在指标里是独立 cancelled 计数，不是 ok。"""

    @tool
    async def hanging_metrics() -> str:
        """挂到被取消（指标面专属工具名，避免全局计数串扰）。"""
        await asyncio.sleep(30)
        return "never"

    pool = build_tool_pool({"m": _FakeModule("m", [hanging_metrics])}, timeout=10)
    before = TOOL_METRICS.render_tool_metrics()
    wrapped = pool[0]
    task = asyncio.create_task(wrapped.ainvoke({}))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    after = TOOL_METRICS.render_tool_metrics()
    assert 'tool="hanging_metrics",outcome="cancelled"' in after, (
        f"取消未以独立 cancelled 状态入指标（终审-1）：{after}"
    )
    assert 'tool="hanging_metrics",outcome="ok"' not in after.replace(
        'tool="hanging_metrics",outcome="cancelled"', ""
    ), "取消被记成 ok（终审-1）"
    _ = before


# ── X9：fast 工具轮取消语义声明 ───────────────────────────────────────


def test_fast_tool_round_cancel_semantics_documented() -> None:
    """X9：不可取消语义必须显式声明（docstring 锁），防回归成无声明。"""
    import inspect

    from agent_base.core.llm import _ToolSafeStreamChatOpenAI

    source = inspect.getsource(_ToolSafeStreamChatOpenAI)
    assert "取消语义" in source, "fast 工具轮 to_thread 的取消语义未声明（X9）"


# ── X1 附属：审批矩阵既有契约不回退 ──────────────────────────────────


def test_llm_metrics_global_has_meter_wiring() -> None:
    """观测回调挂载在 build_llm（X6/X7 的载体）。"""
    client = build_llm(_settings())
    callbacks = getattr(client, "callbacks", None)
    assert callbacks is not None and len(callbacks) >= 1
    assert any(isinstance(cb, LlmUsageMeter) for cb in callbacks)
