"""WP4 可观测性/安全/运维回归锁。

覆盖：/health mysql 组件、/metrics 鉴权、CORS 白名单、gzip 压缩与 SSE
透传、traceparent 传播与日志字段、慢请求告警、审计分页/时间窗、运维只读
API、health_probe 缓存、记忆工具结果缓存、MemoryMetrics 封闭集、密钥
轮换、上传扫描钩子、敏感配置检查与中间件故障注入恢复。
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from typing import Any

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings, SettingsError, TaskQueueSettings
from agent_base.core.storage.memory_backend import CoreMemoryStore
from agent_base.entrypoints.server import create_app
from agent_base.entrypoints.server.routes.files import set_upload_scan_hook
from agent_base.entrypoints.worker import TaskWorker
from agent_base.extensions.filestore import MemoryUploadedFileStore
from agent_base.extensions.metrics import MemoryMetrics
from agent_base.extensions.observability import (
    JsonFormatter,
    RequestIdFilter,
    get_request_id,
    get_trace_id,
    log_context,
    parse_traceparent,
    request_id,
    trace_id,
)
from agent_base.extensions.taskqueue import TaskMessage, TaskQueuePublisher
from agent_base.extensions.toollog import MemoryToolCallRecorder, ToolCallRecord
from agent_base.modules.chat.module import ChatModule
from agent_base_memory.service import MemoryService
from agent_base_memory.store import MemoryMemoryStore, MemoryOp
from agent_base_memory.tools import build_memory_tools, set_memory_scope
from fakes import FakeMySQLPool, FakeRedisService, HashEmbedding, ScriptedChatModel


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"_env_file": None, "llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _runtime(**overrides: Any) -> AgentRuntime:
    settings = overrides.pop("settings", None) or _settings()
    checkpointer = overrides.pop("checkpointer", InMemorySaver())
    return AgentRuntime(
        settings=settings,
        llm=ScriptedChatModel([]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=checkpointer,
        **overrides,
    )


def _sign(secret: str, user_id: str) -> str:
    return hmac.new(secret.encode("utf-8"), user_id.encode("utf-8"), hashlib.sha256).hexdigest()


# ─────────────────────────── 配置与敏感检查 ───────────────────────────


def test_observability_settings_parse_and_validate() -> None:
    settings = _settings(metrics_token="tok-1", slow_request_threshold_seconds=2.5)
    assert settings.observability.metrics_token.get_secret_value() == "tok-1"
    assert settings.observability.slow_request_threshold_seconds == 2.5
    assert settings.metrics_token.get_secret_value() == "tok-1"
    assert settings.slow_request_threshold_seconds == 2.5
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            _settings(slow_request_threshold_seconds=bad)


def test_production_rejects_placeholder_mysql_password() -> None:
    settings = _settings(
        env="production",
        memory_enabled=False,
        checkpointer_backend="mysql",
        checkpointer_mysql_user="app",
        checkpointer_mysql_database="agent_base",
        checkpointer_mysql_password="agent",
    )
    with pytest.raises(SettingsError, match="placeholder"):
        settings.ensure_production_ready()
    real = _settings(
        env="production",
        memory_enabled=False,
        checkpointer_backend="mysql",
        checkpointer_mysql_user="app",
        checkpointer_mysql_database="agent_base",
        checkpointer_mysql_password="real-password",
    )
    real.ensure_production_ready()


# ─────────────────────────── /health 与 /metrics ───────────────────────────


def test_health_reports_mysql_component_and_recovers() -> None:
    pool = FakeMySQLPool(name="wp4_health")
    runtime = _runtime(
        settings=_settings(
            checkpointer_backend="mysql",
            checkpointer_mysql_password="pw",
        ),
        mysql_pool=pool,
    )
    with TestClient(create_app(runtime=runtime)) as client:
        body = client.get("/health").json()
        assert body["components"]["mysql"] == "ok"
        pool.fail_acquire = RuntimeError("mysql down")
        degraded = client.get("/health").json()
        assert degraded["status"] == "degraded"
        assert degraded["components"]["mysql"] == "error"
        pool.fail_acquire = None
        recovered = client.get("/health").json()
        assert recovered["status"] == "ok"
        assert recovered["components"]["mysql"] == "ok"


def test_metrics_token_auth() -> None:
    runtime = _runtime(settings=_settings(metrics_token="secret-token"))
    with TestClient(create_app(runtime=runtime)) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = client.get("/metrics", headers={"Authorization": "Bearer secret-token"})
        assert ok.status_code == 200
        assert "http_requests_total" in ok.text


def test_metrics_without_token_remains_open() -> None:
    with TestClient(create_app(runtime=_runtime())) as client:
        assert client.get("/metrics").status_code == 200


# ─────────────────────────── CORS / 压缩 / trace / 慢请求 ───────────────────────────


def test_cors_whitelist_rejects_unknown_method_and_header() -> None:
    with TestClient(create_app(runtime=_runtime())) as client:
        allowed = client.options(
            "/v1/agents/chat/invoke",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, x-user-id",
            },
        )
        assert allowed.status_code == 200
        assert "POST" in allowed.headers["access-control-allow-methods"]
        allowed_put = client.options(
            "/v1/agents/chat/invoke",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Headers": "traceparent",
            },
        )
        assert allowed_put.status_code == 200
        assert "PUT" in allowed_put.headers["access-control-allow-methods"]
        assert "traceparent" in allowed_put.headers["access-control-allow-headers"].lower()
        bad_method = client.options(
            "/v1/agents/chat/invoke",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "TRACE",
            },
        )
        assert bad_method.status_code == 400
        bad_header = client.options(
            "/v1/agents/chat/invoke",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-evil",
            },
        )
        assert bad_header.status_code == 400


def test_response_compression_gzip_and_sse_passthrough() -> None:
    app = create_app(runtime=_runtime())

    @app.get("/v1/test-large")
    async def _large() -> dict[str, str]:
        return {"data": "x" * 5000}

    @app.get("/v1/test-sse")
    async def _sse() -> StreamingResponse:
        async def _gen() -> Any:
            yield b"data: hello\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    with TestClient(app) as client:
        large = client.get("/v1/test-large", headers={"Accept-Encoding": "gzip"})
        assert large.headers.get("content-encoding") == "gzip"
        assert large.json()["data"] == "x" * 5000
        small = client.get("/v1/modules", headers={"Accept-Encoding": "gzip"})
        assert "content-encoding" not in small.headers
        sse = client.get("/v1/test-sse", headers={"Accept-Encoding": "gzip"})
        assert "content-encoding" not in sse.headers
        assert sse.text == "data: hello\n\n"


def test_traceparent_propagation_and_log_fields() -> None:
    trace = "a" * 32
    parent = "b" * 16
    assert parse_traceparent(f"00-{trace}-{parent}-01") == trace
    assert parse_traceparent("00-" + "0" * 32 + f"-{parent}-01") == ""
    assert parse_traceparent("bad") == ""
    with TestClient(create_app(runtime=_runtime())) as client:
        response = client.get(
            "/v1/modules",
            headers={"traceparent": f"00-{trace}-{parent}-01", "X-User-Id": "alice"},
        )
    assert response.headers["x-trace-id"] == trace
    record = logging.LogRecord("m", logging.INFO, "f", 1, "hello", None, None)
    with request_id("rid-1"), trace_id(trace), log_context(thread_id="chat:t1", user_id="alice"):
        RequestIdFilter().filter(record)
    payload = JsonFormatter().payload(record)
    assert payload["request_id"] == "rid-1"
    assert payload["trace_id"] == trace
    assert payload["thread_id"] == "chat:t1"
    assert payload["user_id"] == "alice"


def test_slow_request_warning(caplog: pytest.LogCaptureFixture) -> None:
    app = create_app(runtime=_runtime(settings=_settings(slow_request_threshold_seconds=0.0001)))

    @app.get("/v1/test-slow")
    async def _slow() -> dict[str, bool]:
        await asyncio.sleep(0.02)
        return {"ok": True}

    with (
        caplog.at_level(logging.WARNING, logger="agent_base.entrypoints.server"),
        TestClient(app) as client,
    ):
        assert client.get("/v1/test-slow").status_code == 200
    assert "slow request" in caplog.text


# ─────────────────────────── 审计分页 / 时间窗 ───────────────────────────


def test_tool_calls_pagination_and_time_window(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = MemoryToolCallRecorder()
    runtime = _runtime(tool_recorder=recorder)
    times = iter([1000.0, 2000.0, 3000.0])
    with monkeypatch.context() as patch:
        patch.setattr("agent_base.extensions.toollog.time.time", lambda: next(times))
        for idx in range(3):
            recorder.record(
                ToolCallRecord(
                    call_id=f"c{idx}",
                    tool="calculator",
                    status="ok",
                    thread_id="chat:t1",
                    module="chat",
                )
            )
    with TestClient(create_app(runtime=runtime)) as client:
        page0 = client.get("/v1/agents/chat/threads/t1/tool-calls?limit=1&offset=0").json()
        assert page0["total"] == 3
        assert page0["next_offset"] == 1
        assert [item["call_id"] for item in page0["tool_calls"]] == ["c2"]
        page1 = client.get("/v1/agents/chat/threads/t1/tool-calls?limit=1&offset=1").json()
        assert [item["call_id"] for item in page1["tool_calls"]] == ["c1"]
        page2 = client.get("/v1/agents/chat/threads/t1/tool-calls?limit=1&offset=2").json()
        assert page2["next_offset"] is None
        window = client.get("/v1/agents/chat/threads/t1/tool-calls?since=1500&until=2500").json()
        assert window["total"] == 1
        assert [item["call_id"] for item in window["tool_calls"]] == ["c1"]
        bad = client.get("/v1/agents/chat/threads/t1/tool-calls?since=10&until=5")
        assert bad.status_code == 400


def test_memory_audit_pagination_and_time_window() -> None:
    settings = _settings()
    store = MemoryMemoryStore()
    service = MemoryService(store=store, embedder=HashEmbedding(), settings=settings)
    runtime = _runtime(settings=settings)
    runtime.memory = service
    for idx, ts in enumerate((1000.0, 2000.0, 3000.0)):
        asyncio.run(
            store.record_op(
                MemoryOp(
                    op_id=f"op{idx}",
                    op="search",
                    user_id="alice",
                    created_at=ts,
                )
            )
        )
    with TestClient(create_app(runtime=runtime)) as client:
        page = client.get(
            "/v1/memory/audit?limit=1&offset=0", headers={"X-User-Id": "alice"}
        ).json()
        assert page["next_offset"] == 1
        assert [op["op_id"] for op in page["ops"]] == ["op2"]
        window = client.get(
            "/v1/memory/audit?since=1500&until=2500", headers={"X-User-Id": "alice"}
        ).json()
        assert [op["op_id"] for op in window["ops"]] == ["op1"]
        assert window["next_offset"] is None


# ─────────────────────────── 运维只读 API ───────────────────────────


class _FakeQueue:
    def __init__(self) -> None:
        self.fail = False
        self.depths: dict[str, Any] = {}

    async def ping(self) -> None:
        if self.fail:
            raise RuntimeError("rabbit down")

    async def refresh_depths(self) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("rabbit down")
        return self.depths

    def render_metrics(self) -> str:
        return ""

    async def close(self) -> None:
        return None


def test_ops_status_reports_queue_outbox_cache_locks() -> None:
    store = CoreMemoryStore()
    asyncio.run(store.insert_outbox_event("e1", "thread.created", "{}"))
    queue = _FakeQueue()
    queue.depths = {"tasks.ingest": type("Depth", (), {"ready": 2, "consumers": 1})()}
    runtime = _runtime(thread_index=store, task_queue=queue)
    with TestClient(create_app(runtime=runtime)) as client:
        body = client.get("/v1/ops/status").json()
    assert body["status"] == "ok"
    assert body["outbox"]["pending"] == 1
    assert body["queues"]["depths"]["tasks.ingest"] == {"ready": 2, "consumers": 1}
    assert "hits" in body["cache"]["embedding"]
    assert "waits" in body["locks"]


def test_ops_status_requires_auth_when_secret_configured() -> None:
    runtime = _runtime(
        settings=_settings(memory_auth_secret="secret", memory_auth_replay_window_seconds=0)
    )
    with TestClient(create_app(runtime=runtime)) as client:
        assert client.get("/v1/ops/status").status_code == 401
        ok = client.get(
            "/v1/ops/status",
            headers={"X-User-Id": "alice", "X-User-Sig": _sign("secret", "alice")},
        )
        assert ok.status_code == 200


# ─────────────────────────── 缓存与指标 ───────────────────────────


def test_memory_health_probe_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    calls = 0
    original = service.store.list_ops

    async def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return await original(*args, **kwargs)

    monkeypatch.setattr(service.store, "list_ops", counting)
    assert asyncio.run(service.health_probe()) == "ok"
    assert asyncio.run(service.health_probe()) == "ok"
    assert calls == 1
    service._health_probe_cache = (time.monotonic() - 10.0, "ok")
    assert asyncio.run(service.health_probe()) == "ok"
    assert calls == 2


def test_memory_tool_search_cache_and_invalidation() -> None:
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    calls = 0
    original = service.search

    async def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return await original(*args, **kwargs)

    service.search = counting  # type: ignore[method-assign]
    search, save, _block, _delete, _knowledge = build_memory_tools(service)
    set_memory_scope("alice", "chat:t1")

    async def run() -> None:
        first = await search.ainvoke({"query": "不存在"})
        second = await search.ainvoke({"query": "不存在"})
        assert first == second
        assert calls == 1
        await save.ainvoke({"content": "用户的部署环境是 Ubuntu 22.04"})
        await search.ainvoke({"query": "不存在"})
        assert calls == 2

    asyncio.run(run())


def test_memory_tool_search_cache_invalidated_by_service_mutation() -> None:
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    calls = 0
    original = service.search

    async def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return await original(*args, **kwargs)

    service.search = counting  # type: ignore[method-assign]
    search, _save, _block, _delete, _knowledge = build_memory_tools(service)
    set_memory_scope("alice", "chat:t1")

    async def run() -> None:
        await search.ainvoke({"query": "不存在"})
        await search.ainvoke({"query": "不存在"})
        assert calls == 1
        await service.add_memory(user_id="alice", agent_id="chat", content="新事实")
        await search.ainvoke({"query": "不存在"})
        assert calls == 2

    asyncio.run(run())


def test_memory_tool_search_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_base_memory import tools as tools_module

    monkeypatch.setattr(tools_module, "TOOL_SEARCH_CACHE_MAX_ENTRIES", 2)
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    calls = 0
    original = service.search

    async def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return await original(*args, **kwargs)

    service.search = counting  # type: ignore[method-assign]
    search, _save, _block, _delete, _knowledge = build_memory_tools(service)
    set_memory_scope("alice", "chat:t1")

    async def run() -> None:
        for query in ("q1", "q2", "q3"):
            await search.ainvoke({"query": query})
        assert calls == 3
        await search.ainvoke({"query": "q1"})
        assert calls == 4

    asyncio.run(run())


def test_memory_metrics_closed_op_set() -> None:
    metrics = MemoryMetrics()
    metrics.observe("search", "ok", 0.01)
    assert 'memory_operations_total{op="search",outcome="ok"} 1' in metrics.render_memory_metrics()
    with pytest.raises(ValueError, match="unknown memory op"):
        metrics.observe("arbitrary-user-input", "ok", 0.01)


# ─────────────────────────── 密钥轮换 / 上传扫描 ───────────────────────────


def test_auth_secret_rotation_accepts_old_and_new() -> None:
    runtime = _runtime(
        settings=_settings(
            memory_auth_secret="new-secret,old-secret",
            memory_auth_replay_window_seconds=0,
        )
    )
    with TestClient(create_app(runtime=runtime)) as client:
        for secret in ("new-secret", "old-secret"):
            response = client.get(
                "/v1/ops/status",
                headers={"X-User-Id": "alice", "X-User-Sig": _sign(secret, "alice")},
            )
            assert response.status_code == 200
        bad = client.get(
            "/v1/ops/status",
            headers={"X-User-Id": "alice", "X-User-Sig": _sign("wrong", "alice")},
        )
        assert bad.status_code == 401


def test_upload_scan_hook_rejects_without_storing() -> None:
    runtime = _runtime(checkpointer=None, file_store=MemoryUploadedFileStore())
    seen: list[tuple[str, bytes]] = []

    def reject(filename: str, data: bytes) -> None:
        seen.append((filename, data))
        raise ValueError("virus found")

    try:
        set_upload_scan_hook(reject)
        with TestClient(create_app(runtime=runtime)) as client:
            response = client.post(
                "/v1/agents/chat/files",
                files={"file": ("a.txt", b"hello", "text/plain")},
            )
        assert response.status_code == 400
        assert seen == [("a.txt", b"hello")]
        assert runtime.file_store._files == {}  # type: ignore[union-attr]
        set_upload_scan_hook(None)
        with TestClient(create_app(runtime=runtime)) as client:
            ok = client.post(
                "/v1/agents/chat/files",
                files={"file": ("a.txt", b"hello", "text/plain")},
            )
        assert ok.status_code == 200
    finally:
        set_upload_scan_hook(None)


# ─────────────────────────── trace 传播 / 故障注入 ───────────────────────────


async def test_taskqueue_publisher_and_worker_propagate_trace() -> None:
    class _Adapter:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def publish(
            self,
            exchange: str,
            routing_key: str,
            body: str,
            *,
            message_id: str,
            headers: dict[str, Any],
        ) -> None:
            self.calls.append({"headers": headers, "message_id": message_id})

        async def close(self) -> None:
            return None

    adapter = _Adapter()
    publisher = TaskQueuePublisher(TaskQueueSettings(), adapter=adapter)
    with trace_id("trace-abc"):
        await publisher.publish("ingest", {"file_id": "f1"})
    assert adapter.calls[-1]["headers"]["trace_id"] == "trace-abc"
    await publisher.close()

    captured: dict[str, str] = {}

    class _Source:
        async def open(self) -> None:
            return None

        async def fetch(self, timeout: float) -> list[TaskMessage]:
            return []

        async def ack(self, message: TaskMessage) -> None:
            return None

        async def nack(self, message: TaskMessage, *, requeue: bool = False) -> None:
            return None

        async def retry(self, message: TaskMessage, delay_seconds: int) -> None:
            return None

        async def close(self) -> None:
            return None

    async def handler(rt: AgentRuntime, payload: dict[str, Any]) -> str:
        captured["request_id"] = get_request_id()
        captured["trace_id"] = get_trace_id()
        return "ok"

    worker = TaskWorker(_runtime(), _Source(), handlers={"ingest": handler})
    message = TaskMessage(
        delivery_tag=1,
        task_type="ingest",
        payload={"file_id": "f1"},
        message_id="m1",
        headers={"request_id": "rid-worker", "trace_id": "trace-worker"},
        attempt=0,
        body="{}",
    )
    assert await worker.handle(message) == "ok"
    assert captured == {"request_id": "rid-worker", "trace_id": "trace-worker"}


def test_fault_injection_health_recovers_for_redis_mysql_rabbit() -> None:
    pool = FakeMySQLPool(name="wp4_fault")
    redis = FakeRedisService()
    queue = _FakeQueue()
    runtime = _runtime(
        settings=_settings(checkpointer_backend="mysql", checkpointer_mysql_password="pw"),
        mysql_pool=pool,
        redis=redis,
        task_queue=queue,
    )
    with TestClient(create_app(runtime=runtime)) as client:
        healthy = client.get("/health").json()
        assert healthy["components"]["mysql"] == "ok"
        assert healthy["components"]["redis"] == "ok"
        assert healthy["components"]["rabbitmq"] == "ok"
        pool.fail_acquire = RuntimeError("mysql down")
        redis.fail_ping = True
        queue.fail = True
        degraded = client.get("/health").json()
        assert degraded["status"] == "degraded"
        assert degraded["components"]["mysql"] == "error"
        assert degraded["components"]["redis"] == "error"
        assert degraded["components"]["rabbitmq"] == "error"
        assert client.get("/metrics").status_code == 200
        pool.fail_acquire = None
        redis.fail_ping = False
        queue.fail = False
        recovered = client.get("/health").json()
        assert recovered["status"] == "ok"
