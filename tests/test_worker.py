"""RabbitMQ 任务 worker（ADR-017，WP3）的测试。

用内存替身覆盖：任务处理器、幂等、超时、重试/死信、重连与优雅停机。
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings, TaskQueueSettings
from agent_base.core.storage import CoreMemoryStore
from agent_base.entrypoints import worker as worker_module
from agent_base.entrypoints.worker import (
    TaskWorker,
    _resolve_queues,
    build_parser,
    handle_ingest,
    handle_memory_capture,
    handle_retention,
    handle_scheduler,
    start_embedded_worker,
)
from agent_base.extensions.taskqueue import TaskMessage
from fakes import ScriptedChatModel


def _settings(**overrides: Any) -> Settings:
    task_queue = TaskQueueSettings(
        enabled=True,
        retry_delays_seconds=[1, 2],
        max_attempts=2,
        task_timeout_seconds=0.05,
    )
    return Settings(_env_file=None, llm_api_key="sk-test", task_queue=task_queue, **overrides)


def _runtime(**overrides: Any) -> AgentRuntime:
    return AgentRuntime(
        settings=_settings(**overrides),
        llm=ScriptedChatModel([]),
        modules={},
        tools=[],
        checkpointer=None,
        thread_index=CoreMemoryStore(),
    )


def _message(
    tag: int = 1,
    *,
    task_type: str = "ingest",
    payload: dict[str, Any] | None = None,
    message_id: str = "m1",
    attempt: int = 0,
) -> TaskMessage:
    return TaskMessage(
        delivery_tag=tag,
        task_type=task_type,
        payload=payload or {},
        message_id=message_id,
        headers={"task_type": task_type, "attempt": attempt},
        attempt=attempt,
        body="{}",
    )


class FakeTaskSource:
    def __init__(self, batches: list[list[TaskMessage]] | None = None) -> None:
        self._batches = list(batches or [])
        self.opened = 0
        self.closed = 0
        self.acked: list[int] = []
        self.nacked: list[tuple[int, bool]] = []
        self.retried: list[tuple[int, int]] = []
        self.fetch_error: Exception | None = None
        self.retry_error: Exception | None = None

    async def open(self) -> None:
        self.opened += 1

    async def fetch(self, timeout: float) -> list[TaskMessage]:
        if self.fetch_error is not None:
            error, self.fetch_error = self.fetch_error, None
            raise error
        return self._batches.pop(0) if self._batches else []

    async def ack(self, message: TaskMessage) -> None:
        self.acked.append(message.delivery_tag)

    async def nack(self, message: TaskMessage, *, requeue: bool = False) -> None:
        self.nacked.append((message.delivery_tag, requeue))

    async def retry(self, message: TaskMessage, delay_seconds: int) -> None:
        if self.retry_error is not None:
            raise self.retry_error
        self.retried.append((message.delivery_tag, delay_seconds))
        self.acked.append(message.delivery_tag)

    async def close(self) -> None:
        self.closed += 1


# ── 任务处理器 ───────────────────────────────────────────────────────────


async def test_handle_memory_capture_rebuilds_messages_and_calls_memory() -> None:
    class FakeCheckpointer:
        async def aget_tuple(self, config: Any) -> Any:
            return SimpleNamespace(
                checkpoint={"channel_values": {"messages": [HumanMessage(content="你好")]}}
            )

    class FakeMemory:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def capture_turn(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            return {"ok": True}

    rt = _runtime()
    rt.checkpointer = FakeCheckpointer()  # type: ignore[assignment]
    memory = FakeMemory()
    rt.memory = memory  # type: ignore[assignment]
    result = await handle_memory_capture(
        rt,
        {
            "thread_id": "chat:t",
            "user_id": "u1",
            "agent_id": "chat",
            "turn_node_id": "n1",
            "covered": 2,
        },
    )
    assert result == {"captured": True, "detail": {"ok": True}}
    [call] = memory.calls
    assert call["user_id"] == "u1"
    assert call["agent_id"] == "chat"
    assert call["thread_id"] == "chat:t"
    assert call["summary_node"] == "n1"
    assert call["covered_message_count"] == 2
    assert len(call["messages"]) == 1


async def test_handle_memory_capture_uses_checkpoint_reference() -> None:
    class FakeCheckpointer:
        def __init__(self) -> None:
            self.configs: list[Any] = []

        async def aget_tuple(self, config: Any) -> Any:
            self.configs.append(config)
            return SimpleNamespace(
                checkpoint={"channel_values": {"messages": [HumanMessage(content="你好")]}}
            )

    class FakeMemory:
        async def capture_turn(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

    rt = _runtime()
    checkpointer = FakeCheckpointer()
    rt.checkpointer = checkpointer  # type: ignore[assignment]
    rt.memory = FakeMemory()  # type: ignore[assignment]
    result = await handle_memory_capture(
        rt,
        {
            "thread_id": "chat:t",
            "checkpoint_id": "cp-1",
            "checkpoint_ns": "ns-1",
        },
    )
    assert result == {"captured": True, "detail": {"ok": True}}
    assert checkpointer.configs == [
        {"configurable": {"thread_id": "chat:t", "checkpoint_id": "cp-1", "checkpoint_ns": "ns-1"}}
    ]


async def test_handle_memory_capture_skips_and_validates() -> None:
    rt = _runtime()
    assert await handle_memory_capture(rt, {"thread_id": "t"}) == {"skipped": "memory_unavailable"}
    rt.memory = SimpleNamespace()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="missing thread_id"):
        await handle_memory_capture(rt, {})
    rt.checkpointer = SimpleNamespace(aget_tuple=lambda config: _empty_state())  # type: ignore[assignment]
    assert await handle_memory_capture(rt, {"thread_id": "t"}) == {"skipped": "no_messages"}


async def _empty_state() -> Any:
    return SimpleNamespace(checkpoint={"channel_values": {"messages": []}})


async def test_handle_ingest_reads_text_and_calls_ingest_document() -> None:
    class FakeFileStore:
        def __init__(self) -> None:
            self.mode = ""

        async def get_many(self, ids: list[str], *, mode: str = "meta") -> list[Any]:
            self.mode = mode
            return [SimpleNamespace(extracted_text="文档正文", user_id="owner", module="chat")]

    class FakeMemory:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] = {}

        async def ingest_document(self, **kwargs: Any) -> int:
            self.kwargs = kwargs
            return 3

    rt = _runtime()
    file_store = FakeFileStore()
    memory = FakeMemory()
    rt.file_store = file_store  # type: ignore[assignment]
    rt.memory = memory  # type: ignore[assignment]
    result = await handle_ingest(
        rt, {"file_id": "f1", "user_id": "u2", "agent_id": "chat2", "thread_id": "t1"}
    )
    assert result == {"chunks": 3}
    assert file_store.mode == "text"
    assert memory.kwargs == {
        "file_id": "f1",
        "user_id": "u2",
        "agent_id": "chat2",
        "text": "文档正文",
        "thread_id": "t1",
    }


async def test_handle_ingest_zero_chunks_raises() -> None:
    class FakeFileStore:
        async def get_many(self, ids: list[str], *, mode: str = "meta") -> list[Any]:
            return [SimpleNamespace(extracted_text="文档正文", user_id="owner", module="chat")]

    class FakeMemory:
        async def ingest_document(self, **kwargs: Any) -> int:
            return 0

    rt = _runtime()
    rt.file_store = FakeFileStore()  # type: ignore[assignment]
    rt.memory = FakeMemory()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="no chunks"):
        await handle_ingest(rt, {"file_id": "f1"})


async def test_handle_ingest_skips_and_validates() -> None:
    rt = _runtime()
    assert await handle_ingest(rt, {"file_id": "f1"}) == {"skipped": "storage_unavailable"}
    rt.file_store = SimpleNamespace()  # type: ignore[assignment]
    rt.memory = SimpleNamespace()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="missing file_id"):
        await handle_ingest(rt, {})
    rt.file_store = SimpleNamespace(get_many=lambda ids, mode="text": _empty_files())  # type: ignore[assignment]
    assert await handle_ingest(rt, {"file_id": "f1"}) == {"skipped": "no_text"}


async def _empty_files() -> list[Any]:
    return [SimpleNamespace(extracted_text="  ", user_id="u", module="chat")]


async def test_handle_scheduler_runs_job_with_redis_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def runner(rt: AgentRuntime, params: dict[str, Any]) -> dict[str, Any]:
        calls.append(params)
        return {"ran": True}

    monkeypatch.setitem(worker_module.JOB_RUNNERS, "test_job", runner)

    class FakeRedis:
        def __init__(self, token: str | None) -> None:
            self.token = token
            self.acquired: list[tuple[str, int, float]] = []
            self.released: list[tuple[str, str]] = []

        async def acquire_lock(
            self, key: str, *, ttl_seconds: int, acquire_timeout_seconds: float
        ) -> str | None:
            self.acquired.append((key, ttl_seconds, acquire_timeout_seconds))
            return self.token

        async def release_lock(self, key: str, token: str) -> None:
            self.released.append((key, token))

    rt = _runtime()
    redis = FakeRedis("tok")
    rt.redis = redis  # type: ignore[assignment]
    result = await handle_scheduler(
        rt, {"job_name": "j1", "job_type": "test_job", "params": {"x": 1}}
    )
    assert result == {"ran": True}
    assert calls == [{"x": 1}]
    assert redis.acquired == [("lock:scheduler:j1", 300, 0.0)]
    assert redis.released == [("lock:scheduler:j1", "tok")]

    rt.redis = FakeRedis(None)  # type: ignore[assignment]
    assert await handle_scheduler(rt, {"job_name": "j1", "job_type": "test_job", "params": {}}) == {
        "skipped": "locked"
    }
    with pytest.raises(ValueError, match="unknown scheduler job type"):
        await handle_scheduler(rt, {"job_name": "j1", "job_type": "nope"})


async def test_handle_retention_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFileStore:
        async def purge_orphans(self) -> int:
            return 4

    rt = _runtime()
    assert await handle_retention(rt, {"action": "purge_orphans"}) == {
        "skipped": "file_store_unavailable"
    }
    rt.file_store = FakeFileStore()  # type: ignore[assignment]
    assert await handle_retention(rt, {"action": "purge_orphans"}) == {"removed": 4}

    seen: list[bool] = []

    async def fake_thread(rt: AgentRuntime, *, force_dry_run: bool = False) -> dict[str, Any]:
        seen.append(force_dry_run)
        return {"thread": True}

    async def fake_audit(rt: AgentRuntime, *, force_dry_run: bool = False) -> dict[str, Any]:
        seen.append(force_dry_run)
        return {"audit": True}

    monkeypatch.setattr(worker_module, "run_thread_retention", fake_thread)
    monkeypatch.setattr(worker_module, "run_audit_retention", fake_audit)
    assert await handle_retention(
        rt, {"action": "thread_retention", "params": {"dry_run": True}}
    ) == {"thread": True}
    assert await handle_retention(rt, {"action": "audit_retention", "params": {}}) == {
        "audit": True
    }
    assert seen == [True, False]
    with pytest.raises(ValueError, match="unknown retention action"):
        await handle_retention(rt, {"action": "nope"})


# ── TaskWorker ───────────────────────────────────────────────────────────


async def test_worker_success_ack_and_duplicate_idempotency() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    calls: list[dict[str, Any]] = []

    async def handler(rt: AgentRuntime, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        return {"ok": True}

    worker = TaskWorker(rt, source, handlers={"ingest": handler})
    assert await worker.handle(_message(1, payload={"file_id": "f1"})) == "ok"
    assert source.acked == [1]
    assert calls == [{"file_id": "f1"}]
    assert await rt.thread_index.get_task_idempotency("m1") == "done"  # type: ignore[union-attr]
    assert await worker.handle(_message(2, payload={"file_id": "f1"})) == "duplicate"
    assert source.acked == [1, 2]
    assert len(calls) == 1


async def test_worker_failure_retries_then_dead_letters() -> None:
    rt = _runtime()
    source = FakeTaskSource()

    async def failing(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
        raise RuntimeError("boom")

    worker = TaskWorker(rt, source, handlers={"ingest": failing})
    assert await worker.handle(_message(1, attempt=0)) == "retried"
    assert source.retried == [(1, 1)]
    assert source.acked == [1]
    assert await rt.thread_index.get_task_idempotency("m1") is None  # type: ignore[union-attr]
    assert await worker.handle(_message(2, attempt=1)) == "dead_lettered"
    assert source.nacked == [(2, False)]
    assert await rt.thread_index.get_task_idempotency("m1") is None  # type: ignore[union-attr]


async def test_worker_retry_publish_failure_requeues_original() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    source.retry_error = ConnectionError("broker down")

    async def failing(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
        raise RuntimeError("boom")

    worker = TaskWorker(rt, source, handlers={"ingest": failing})
    assert await worker.handle(_message(1, attempt=0)) == "in_progress"
    assert source.nacked == [(1, True)]


async def test_worker_timeout_is_treated_as_failure() -> None:
    rt = _runtime()
    source = FakeTaskSource()

    async def slow(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
        await asyncio.sleep(0.2)
        return {"ok": True}

    worker = TaskWorker(rt, source, handlers={"ingest": slow}, timeout_seconds=0.01)
    assert await worker.handle(_message(1, attempt=0)) == "retried"
    assert source.retried == [(1, 1)]


async def test_worker_unknown_task_type_dead_letters() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    worker = TaskWorker(rt, source, handlers={})
    assert await worker.handle(_message(1, task_type="nope")) == "dead_lettered"
    assert source.nacked == [(1, False)]


async def test_task_idempotency_owner_checked_release_and_complete() -> None:
    store = CoreMemoryStore()
    assert await store.claim_task_idempotency("t1", owner_token="a", lease_seconds=60)
    assert not await store.claim_task_idempotency("t1", owner_token="b", lease_seconds=60)
    await store.release_task_idempotency("t1", owner_token="b")
    assert await store.get_task_idempotency("t1") == "pending"
    await store.complete_task_idempotency("t1", "r", owner_token="b")
    assert await store.get_task_idempotency("t1") == "pending"
    await store.complete_task_idempotency("t1", "r", owner_token="a")
    assert await store.get_task_idempotency("t1") == "done"


async def test_task_idempotency_expired_lease_can_be_taken_over() -> None:
    store = CoreMemoryStore()
    assert await store.claim_task_idempotency("t1", owner_token="a", lease_seconds=0.01)
    await asyncio.sleep(0.02)
    assert await store.claim_task_idempotency("t1", owner_token="b", lease_seconds=60)
    await store.release_task_idempotency("t1", owner_token="a")
    assert await store.get_task_idempotency("t1") == "pending"
    await store.release_task_idempotency("t1", owner_token="b")
    assert await store.get_task_idempotency("t1") is None


async def test_worker_pending_claim_is_not_stolen() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    async def handler(rt: AgentRuntime, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        started.set()
        await release.wait()
        return {"ok": True}

    worker = TaskWorker(
        rt,
        source,
        handlers={"ingest": handler},
        timeout_seconds=5.0,
        in_progress_backoff_start=0.0,
    )
    first = asyncio.create_task(worker.handle(_message(1, message_id="same")))
    await started.wait()
    assert await worker.handle(_message(2, message_id="same")) == "in_progress"
    assert source.nacked == [(2, True)]
    release.set()
    assert await first == "ok"
    assert calls == [1]


async def test_worker_in_progress_requeues() -> None:
    class BusyStore:
        async def claim_task_idempotency(self, task_id: str) -> bool:
            return False

        async def get_task_idempotency(self, task_id: str) -> str | None:
            return "pending"

        async def release_task_idempotency(self, task_id: str) -> None:
            return None

    rt = _runtime()
    rt.thread_index = BusyStore()  # type: ignore[assignment]
    source = FakeTaskSource()
    called: list[int] = []

    async def handler(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
        called.append(1)
        return {}

    worker = TaskWorker(rt, source, handlers={"ingest": handler})
    assert await worker.handle(_message(1)) == "in_progress"
    assert source.nacked == [(1, True)]
    assert called == []


async def test_worker_in_progress_backoff_delays_requeue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BusyStore:
        async def claim_task_idempotency(self, task_id: str) -> bool:
            return False

        async def get_task_idempotency(self, task_id: str) -> str | None:
            return "pending"

    rt = _runtime()
    rt.thread_index = BusyStore()  # type: ignore[assignment]
    source = FakeTaskSource()
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(worker_module.asyncio, "sleep", fake_sleep)
    worker = TaskWorker(
        rt,
        source,
        handlers={"ingest": lambda rt, payload: None},  # type: ignore[arg-type]
        in_progress_backoff_start=1.0,
        in_progress_backoff_max=4.0,
    )
    assert await worker.handle(_message(1)) == "in_progress"
    assert await worker.handle(_message(2)) == "in_progress"
    assert sleeps == [1.0, 2.0]
    assert source.nacked == [(1, True), (2, True)]


async def test_worker_run_once_and_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = _runtime()
    source = FakeTaskSource([[_message(1, message_id="m1")], [_message(2, message_id="m2")]])
    source.fetch_error = ConnectionError("connection reset")
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        if seconds <= 0:
            await real_sleep(0)
            return
        sleeps.append(seconds)

    monkeypatch.setattr(worker_module.asyncio, "sleep", fake_sleep)
    calls: list[int] = []
    worker_ref: list[TaskWorker] = []

    async def handler(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
        calls.append(1)
        if len(calls) >= 2:
            worker_ref[0].stop()
        return {"ok": True}

    worker = TaskWorker(rt, source, handlers={"ingest": handler})
    worker_ref.append(worker)
    assert await worker.run() == 2
    assert source.opened == 2
    assert source.closed == 1
    assert sleeps == [1.0]
    assert source.acked == [1, 2]


async def test_worker_run_once_raises_on_connection_error() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    source.fetch_error = ConnectionError("connection reset")
    worker = TaskWorker(rt, source, handlers={})
    with pytest.raises(ConnectionError, match="connection reset"):
        await worker.run(once=1)


async def test_worker_aclose_closes_source_and_sets_stop() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    worker = TaskWorker(rt, source, handlers={})
    await worker.aclose()
    assert source.closed == 1
    assert worker._stop.is_set()


async def test_start_embedded_worker_respects_switch_and_stops() -> None:
    rt = _runtime()
    source = FakeTaskSource()
    embedded = start_embedded_worker(rt, source=source)
    assert embedded is not None
    await asyncio.sleep(0.01)
    assert source.opened == 1
    await embedded.stop()
    assert source.closed >= 1
    assert embedded.task is not None and embedded.task.done()

    rt.settings.task_queue.embedded_worker = False
    assert start_embedded_worker(rt, source=FakeTaskSource()) is None


def test_create_app_starts_embedded_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from agent_base.entrypoints.server import create_app

    source = FakeTaskSource()
    monkeypatch.setattr(worker_module, "build_task_source", lambda settings, queues=None: source)
    app = create_app(runtime=_runtime())
    with TestClient(app) as client:
        assert app.state.task_worker is not None
        deadline = time.monotonic() + 2.0
        while source.opened == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert source.opened == 1
        assert client.get("/health").status_code == 200
    assert source.closed >= 1


def test_worker_parser_and_queue_resolution() -> None:
    args = build_parser().parse_args(["--once", "2", "--queues", "ingest,tasks.custom"])
    assert args.once == 2
    assert args.queues == "ingest,tasks.custom"
    settings = _settings()
    assert _resolve_queues(settings, "ingest,tasks.custom") == ["tasks.ingest", "tasks.custom"]
    assert _resolve_queues(settings, "") is None
    assert _resolve_queues(settings, " , ") is None
