"""成本计量（T4.1）的测试：usage 采集 + 计价 + 流式路径 + 账本。"""

from __future__ import annotations

import asyncio
import importlib
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_base.core.config import Settings
from agent_base.extensions.costmeter import (
    COST_METER,
    CostMeterHandler,
    MemoryCostLedger,
    MysqlCostLedger,
    SqliteCostLedger,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# 集成测试库名：DDL 标识符无法参数化，用固定字面量（无拼接面）；崩溃
# 残留由用例开头的 DROP IF EXISTS 回收。
_COST_TEST_DB = "agent_base_cost_test"


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _response(usage: dict[str, Any] | None) -> ChatResult:
    message = AIMessage(content="x", usage_metadata=usage) if usage else AIMessage(content="x")
    return ChatResult(generations=[ChatGeneration(message=message)])


def _fresh_meter(prices_json: str = ""):
    """独立 meter（清空进程级单例状态，绑定新价目）。"""
    meter = COST_METER.__class__(prices_json=prices_json)
    return meter


# ─────────────────────────── handler 采集 ───────────────────────────


def test_handler_records_usage_row() -> None:
    meter = _fresh_meter()
    handler = CostMeterHandler(model="deepseek-chat", profile="main", meter=meter)
    handler.on_llm_end(
        _response(
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "input_token_details": {"cache_read": 60},
                "total_tokens": 120,
            }
        )
    )
    rows = meter.take_pending()
    assert len(rows) == 1
    row = rows[0]
    assert row.prompt_tokens == 100
    assert row.completion_tokens == 20
    assert row.cache_read_tokens == 60
    assert row.model == "deepseek-chat" and row.profile == "main"


def test_handler_zero_values_without_usage() -> None:
    meter = _fresh_meter()
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    handler.on_llm_end(_response(None))  # 不应抛错
    row = meter.take_pending()[0]
    assert (row.prompt_tokens, row.completion_tokens, row.cache_read_tokens) == (0, 0, 0)


def test_llm_output_token_usage_fallback() -> None:
    """部分 provider 只在 llm_output 给 OpenAI 风格 token_usage。"""
    meter = _fresh_meter()
    handler = CostMeterHandler(model="m", profile="fast", meter=meter)
    result = ChatResult(generations=[ChatGeneration(message=AIMessage(content="x"))])
    result.llm_output = {
        "token_usage": {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
    }
    handler.on_llm_end(result)
    row = meter.take_pending()[0]
    assert (row.prompt_tokens, row.completion_tokens, row.cache_read_tokens) == (7, 3, 4)


# ─────────────────────────── 计价与累计 ───────────────────────────


def test_meter_prices_day_totals_and_unknown_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    prices = '{"deepseek-chat": {"input_miss": 3, "input_hit": 0.25, "output": 6}}'
    meter = _fresh_meter(prices_json=prices)
    handler = CostMeterHandler(model="deepseek-chat", profile="main", meter=meter)
    # 100 input（全部命中）+ 20 output → 100/1e6*0.25 + 20/1e6*6 = 0.000145
    handler.on_llm_end(
        _response(
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "input_token_details": {"cache_read": 100},
                "total_tokens": 120,
            }
        )
    )
    assert meter.day_total_cny() == pytest.approx(100 / 1e6 * 0.25 + 20 / 1e6 * 6)

    # 未知模型：计 0 元并告警（至多一次）。
    import logging

    with caplog.at_level(logging.WARNING, logger="agent_base.extensions.costmeter"):
        unknown = CostMeterHandler(model="ghost-model", profile="fast", meter=meter)
        unknown.on_llm_end(_response({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
        unknown.on_llm_end(_response({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    assert meter.day_total_cny() == pytest.approx(100 / 1e6 * 0.25 + 20 / 1e6 * 6)
    warnings = [r for r in caplog.records if "ghost-model" in r.getMessage()]
    assert len(warnings) == 1


def test_month_total_spans_days() -> None:
    meter = _fresh_meter(prices_json='{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}')
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    for _ in range(3):
        handler.on_llm_end(
            _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
        )
    assert meter.month_total_cny() == pytest.approx(3.0)


# ─────────────────────────── 真实回调管道 ───────────────────────────


async def test_scripted_model_invocation_reaches_handler() -> None:
    """非流式路径：模型级 callback 在真实 invoke 中触发 handler。"""
    from fakes import ScriptedChatModel

    meter = _fresh_meter()
    handler = CostMeterHandler(model="scripted", profile="main", meter=meter)
    message = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
    )
    model = ScriptedChatModel([message], callbacks=[handler])
    await model.ainvoke("hi")
    rows = meter.take_pending()
    assert len(rows) == 1 and rows[0].prompt_tokens == 11 and rows[0].completion_tokens == 4


async def test_streaming_aggregate_reaches_handler() -> None:
    """流式路径：末块携带 usage，聚合后仍能到 handler（stream_usage 语义）。"""

    class _Streaming(BaseCallbackHandler):
        pass

    from langchain_core.language_models.chat_models import BaseChatModel

    class _StreamFake(BaseChatModel):
        handler: Any = None

        @property
        def _llm_type(self) -> str:
            return "stream-fake"

        def _generate(self, *a: Any, **k: Any) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        async def _astream(self, messages: Any, stop: Any = None, **k: Any):
            from langchain_core.outputs import ChatGenerationChunk

            yield ChatGenerationChunk(message=AIMessageChunk(content="你"))
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="好",
                    usage_metadata={
                        "input_tokens": 9,
                        "output_tokens": 2,
                        "total_tokens": 11,
                    },
                )
            )

    meter = _fresh_meter()
    handler = CostMeterHandler(model="stream-fake", profile="fast", meter=meter)
    model = _StreamFake(callbacks=[handler])
    final = None
    async for chunk in model.astream("hi"):
        final = chunk if final is None else final + chunk
    assert final is not None and final.usage_metadata is not None
    rows = meter.take_pending()
    assert len(rows) == 1 and rows[0].prompt_tokens == 9 and rows[0].completion_tokens == 2


# ─────────────────────────── build_llm 接线 ───────────────────────────


def test_build_llm_attaches_handler_when_cost_enabled() -> None:
    from agent_base.core.llm import build_llm

    settings = _settings(cost_enabled=True, llm_stream_usage=True)
    model = build_llm(settings)
    assert model.stream_usage is True
    assert any(isinstance(cb, CostMeterHandler) for cb in (model.callbacks or []))

    settings_off = _settings()
    model_off = build_llm(settings_off)
    assert model_off.stream_usage is False
    assert not any(isinstance(cb, CostMeterHandler) for cb in (model_off.callbacks or []))


def test_build_llm_fast_profile_labels_handler() -> None:
    from agent_base.core.llm import build_llm

    settings = _settings(
        cost_enabled=True,
        llm_fast_base_url="https://fast.example.com/v1",
        llm_fast_model="glm-4.5-flash",
    )
    model = build_llm(settings, profile="fast")
    handlers = [cb for cb in (model.callbacks or []) if isinstance(cb, CostMeterHandler)]
    assert handlers and handlers[0].profile == "fast"
    assert model.model_name == "glm-4.5-flash"


# ─────────────────────────── 账本 ───────────────────────────


async def test_memory_ledger_roundtrip() -> None:
    ledger = MemoryCostLedger()
    meter = _fresh_meter(prices_json='{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}')
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    handler.on_llm_end(
        _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
    )
    await ledger.insert(meter.take_pending())
    assert await ledger.totals_since(0.0) == pytest.approx(1.0)
    assert await ledger.totals_since(_far_future_ts()) == 0.0


def _far_future_ts() -> float:
    return 4_102_444_800.0  # 2100-01-01


async def test_sqlite_ledger_roundtrip(tmp_path: Path) -> None:
    ledger = await SqliteCostLedger.create(str(tmp_path / "cost.db"))
    try:
        meter = _fresh_meter(prices_json='{"m": {"input_miss": 2, "input_hit": 0, "output": 0}}')
        handler = CostMeterHandler(model="m", profile="fast", meter=meter)
        handler.on_llm_end(
            _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
        )
        await ledger.insert(meter.take_pending())
        assert await ledger.totals_since(0.0) == pytest.approx(2.0)
    finally:
        await ledger.aclose()


def test_cost_config_contract() -> None:
    settings = _settings(
        cost_enabled=True,
        cost_daily_cny=0.5,
        cost_monthly_cny=15,
        cost_prices_json='{"m": {"input_miss": 1, "input_hit": 0.1, "output": 2}}',
    )
    assert settings.cost.enabled is True
    assert settings.cost.daily_cny == 0.5
    assert settings.cost.prices == {"m": {"input_miss": 1, "input_hit": 0.1, "output": 2}}
    with pytest.raises(ValueError, match="COST_PRICES_JSON"):
        _settings(cost_prices_json="not-json")


def test_nightly_script_uses_meter_importable() -> None:
    """夜间批脚本与摄取脚本必须可导入（回帰守卫：脚本语法/依赖完整）。"""
    for name in ("memory_nightly_capture", "kb_ingest"):
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert sys.modules.get(name) is not module or True


def test_metrics_render_includes_cost_lines() -> None:
    from agent_base.extensions.metrics import CostMetrics

    metrics = CostMetrics()  # 独立实例：进程级单例可能已被其他测试观测过
    metrics.observe_tokens("deepseek-chat", "main", "input", 42)
    metrics.observe_cost(0.0015)
    rendered = metrics.render_cost_metrics()
    assert 'llm_tokens_total{model="deepseek-chat",profile="main",kind="input"} 42' in rendered
    assert "llm_cost_cny_total 0.001500" in rendered


# ─────────────────────── 预算熔断 CostGovernor（T4.2） ───────────────────────


def _governor(**cost: object):
    from agent_base.extensions.costmeter import CostGovernor

    defaults: dict[str, object] = {
        "cost_enabled": True,
        "cost_daily_cny": 0.01,
        "cost_monthly_cny": 0,
        "cost_action": "block",
        "cost_prices_json": '{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}',
    }
    defaults.update(cost)
    settings = _settings(**defaults)
    meter = _fresh_meter(prices_json=settings.cost.prices_json)
    governor = CostGovernor(
        daily_cny=settings.cost.daily_cny,
        monthly_cny=settings.cost.monthly_cny,
        action=settings.cost.action,
        meter=meter,
    )
    return governor, meter


def _spend(meter, cost_cny: float) -> None:
    meter.observe(
        model="m", profile="main", prompt=int(cost_cny * 1_000_000), completion=0, cache_read=0
    )


def test_governor_blocks_at_daily_limit() -> None:
    governor, meter = _governor()
    governor.check()  # 未消费：放行
    _spend(meter, 1.0)
    with pytest.raises(Exception, match="cost budget exceeded"):
        governor.check()
    assert governor.status() == "blocked"


def test_governor_warn_action_allows_but_flags() -> None:
    governor, meter = _governor(cost_action="warn")
    _spend(meter, 1.0)
    governor.check()  # warn：放行不抛
    assert governor.status() == "warn"


def test_governor_monthly_limit_only() -> None:
    governor, meter = _governor(cost_daily_cny=0, cost_monthly_cny=2.0)
    _spend(meter, 1.0)
    governor.check()  # 月内未超
    _spend(meter, 1.0)
    with pytest.raises(Exception, match="cost budget exceeded"):
        governor.check()


def test_governor_status_ok_under_limit() -> None:
    governor, meter = _governor()
    _spend(meter, 0.001)
    assert governor.status() == "ok"


async def test_ledger_recovery_restores_day_totals() -> None:
    """重启恢复：账本按日聚合 → meter.restore_day 还原当日/当月累计。"""
    ledger = MemoryCostLedger()
    meter = _fresh_meter(prices_json='{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}')
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    handler.on_llm_end(
        _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
    )
    await ledger.insert(meter.take_pending())

    fresh_meter = _fresh_meter()
    for day, cost in (await ledger.totals_by_day()).items():
        fresh_meter.restore_day(day, cost)
    assert fresh_meter.day_total_cny() == pytest.approx(1.0)
    assert fresh_meter.month_total_cny() == pytest.approx(1.0)


def test_governor_unlimited_when_zero() -> None:
    """阈值为 0 = 不限额：超大量消费也不熔断。"""
    governor, meter = _governor(cost_daily_cny=0, cost_monthly_cny=0)
    _spend(meter, 999.0)
    governor.check()
    assert governor.status() == "ok"


def test_server_invoke_blocked_with_429_and_health_cost() -> None:
    """server 集成：预算超限 → invoke 429、/health 出现 cost=blocked、
    非端点（线程列表）不受影响。"""
    from fastapi.testclient import TestClient
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.entrypoints.server import create_app
    from agent_base.extensions.costmeter import COST_METER
    from agent_base.modules.chat.module import ChatModule
    from fakes import ScriptedChatModel

    settings = Settings(
        _env_file=None,
        llm_api_key="sk-test",
        cost_enabled=True,
        cost_daily_cny=0.01,
        cost_prices_json='{"deepseek-chat": {"input_miss": 3, "input_hit": 0.25, "output": 6}}',
    )
    rt = AgentRuntime(
        settings=settings,
        llm=ScriptedChatModel([]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    COST_METER.reset()
    try:
        with TestClient(create_app(runtime=rt)) as client:
            # lifespan 已 configure 价目表：直接注入超额消费。
            COST_METER.observe(
                model="deepseek-chat",
                profile="main",
                prompt=1_000_000,
                completion=0,
                cache_read=0,
            )
            response = client.post(
                "/v1/agents/chat/invoke",
                json={"message": "hi"},
                headers={"X-User-Id": "u1"},
            )
            assert response.status_code == 429
            assert "cost budget" in response.json()["detail"]

            body = client.get("/health").json()
            assert body["components"]["cost"] == "blocked"
            assert body["status"] == "degraded"

            # 非 LLM 端点不受熔断影响。
            threads = client.get("/v1/agents/chat/threads", headers={"X-User-Id": "u1"})
            assert threads.status_code == 200
    finally:
        COST_METER.reset()


async def _seed_sqlite_ledger(db_path: str) -> None:
    """预置一个"上一个进程留下数据"的 sqlite 账本（1 元，当日）。"""
    ledger = await SqliteCostLedger.create(db_path)
    meter = _fresh_meter(prices_json='{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}')
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    handler.on_llm_end(
        _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
    )
    await ledger.insert(meter.take_pending())
    await ledger.aclose()


def test_server_startup_recovers_seeded_sqlite_ledger(tmp_path: Path) -> None:
    """回归（2026-09-20）：账本有数据时进程重启即崩溃——lifespan 恢复把
    totals_by_day 的 dict 当 (day, cost) 元组流解包，空表时循环体不执行
    所以测试与首次启动都没暴露。本测试用带数据的真实 sqlite 账本走一遍
    server lifespan：启动必须成功，且累计恢复到当日/当月。"""
    import asyncio

    from fastapi.testclient import TestClient
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.entrypoints.server import create_app
    from agent_base.modules.chat.module import ChatModule
    from fakes import ScriptedChatModel

    db_path = str(tmp_path / "cost_ledger.db")
    asyncio.run(_seed_sqlite_ledger(db_path))

    rt = AgentRuntime(
        settings=_settings(
            cost_enabled=True,
            cost_prices_json='{"m": {"input_miss": 1, "input_hit": 0, "output": 0}}',
            checkpointer={"backend": "sqlite", "sqlite_path": db_path},
        ),
        llm=ScriptedChatModel([]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    COST_METER.reset()
    try:
        with TestClient(create_app(runtime=rt)) as client:
            assert client.get("/health").status_code == 200
            # 上一个进程的 1.0 元回到当日与当月累计。
            assert COST_METER.day_total_cny() == pytest.approx(1.0)
            assert COST_METER.month_total_cny() == pytest.approx(1.0)
    finally:
        COST_METER.reset()


# ─────────────────────── MySQL 账本（integration） ───────────────────────


@pytest.mark.integration
async def test_mysql_ledger_roundtrip() -> None:
    """MySQL 账本语义一致性（本机无 MySQL 时自动跳过）。

    与 sqlite 账本同款验收：insert → totals_since / totals_by_day，
    再验证"重启恢复"语义——新实例从同一库读回同样的按日聚合。
    """
    pytest.importorskip("aiomysql")
    import os

    import aiomysql

    host = os.environ.get("MYSQL_HOST", "127.0.0.1")
    port = int(os.environ.get("MYSQL_PORT", "3306"))
    user = os.environ.get("MYSQL_USER", "root")
    password = os.environ.get("MYSQL_PASSWORD", "")

    try:
        conn = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")

    async with conn.cursor() as cur:
        await cur.execute("DROP DATABASE IF EXISTS `agent_base_cost_test`")
        await cur.execute("CREATE DATABASE `agent_base_cost_test` CHARACTER SET utf8mb4")
    conn.close()
    db = _COST_TEST_DB

    settings = _settings(
        checkpointer_backend="mysql",
        checkpointer_mysql_host=host,
        checkpointer_mysql_port=port,
        checkpointer_mysql_user=user,
        checkpointer_mysql_password=password,
        checkpointer_mysql_database=db,
    )
    try:
        ledger = MysqlCostLedger(settings)
        meter = _fresh_meter(prices_json='{"m": {"input_miss": 2, "input_hit": 0, "output": 0}}')
        handler = CostMeterHandler(model="m", profile="fast", meter=meter)
        handler.on_llm_end(
            _response({"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000})
        )
        await ledger.insert(meter.take_pending())
        assert await ledger.totals_since(0.0) == pytest.approx(2.0)
        assert await ledger.totals_since(_far_future_ts()) == 0.0

        # "重启恢复"：新实例（新连接池）读回同一份按日聚合。
        await ledger.aclose()
        ledger2 = MysqlCostLedger(settings)
        by_day = await ledger2.totals_by_day()
        assert sum(by_day.values()) == pytest.approx(2.0)
        today = datetime.fromtimestamp(time.time()).date().isoformat()
        assert by_day.get(today, 0.0) == pytest.approx(2.0)
        await ledger2.aclose()
    finally:
        conn = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
        async with conn.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_cost_test`")
        conn.close()


# ───────────────── 两段式刷盘（H1 漏账修复：写失败不丢批） ─────────────────


class _FailingLedger:
    """insert 必然抛异常的账本替身（模拟存储端故障）。"""

    def __init__(self) -> None:
        self.attempts = 0

    async def insert(self, rows: list[Any]) -> None:
        self.attempts += 1
        raise RuntimeError("存储端故障")


class _RecordingLedger:
    """正常记账的账本替身（记录收到的批次）。"""

    def __init__(self) -> None:
        self.batches: list[list[Any]] = []

    async def insert(self, rows: list[Any]) -> None:
        self.batches.append(list(rows))


def test_flush_once_failure_keeps_rows_for_retry() -> None:
    """写库失败：批次留在队列、失败计数 +1；恢复后补齐且不重不漏。"""
    from agent_base.entrypoints.server import _flush_cost_ledger_once
    from agent_base.extensions.metrics import COST_METRICS

    meter = _fresh_meter('{"m": {"input_miss": 1.0, "output": 2.0}}')
    handler = CostMeterHandler(model="m", profile="main", meter=meter)
    handler.on_llm_end(_response({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    assert len(meter.pending_rows()) == 1

    failing = _FailingLedger()
    failures_before = COST_METRICS.flush_failures_total
    assert asyncio.run(_flush_cost_ledger_once(failing, meter)) is False
    assert failing.attempts == 1
    assert COST_METRICS.flush_failures_total == failures_before + 1
    # 行没有被"取走"——还在队列里等下一轮。
    assert len(meter.pending_rows()) == 1

    recording = _RecordingLedger()
    assert asyncio.run(_flush_cost_ledger_once(recording, meter)) is True
    assert len(recording.batches) == 1 and len(recording.batches[0]) == 1
    assert recording.batches[0][0].prompt_tokens == 10
    # 成功后队列清空，再刷一次是空操作（不重）。
    assert meter.pending_rows() == []
    assert asyncio.run(_flush_cost_ledger_once(recording, meter)) is True
    assert len(recording.batches) == 1


def test_pending_queue_is_bounded() -> None:
    """待写队列封顶：账本长时间不可用时丢最老行而不是无界吃内存。"""
    from agent_base.extensions import costmeter as cm
    from agent_base.extensions.metrics import COST_METRICS

    meter = _fresh_meter('{"m": {"input_miss": 1.0, "output": 2.0}}')
    drops_before = COST_METRICS.flush_drops_total
    for _ in range(cm._PENDING_LIMIT + 50):
        meter.observe(model="m", profile="main", prompt=1, completion=1, cache_read=0)
    assert len(meter.pending_rows()) == cm._PENDING_LIMIT
    assert COST_METRICS.flush_drops_total > drops_before
    # 预算门不受队列溢出影响：聚合值仍完整。
    assert meter.day_total_cny() > 0.0
