"""WP2 MySQL 数据层回归锁：池指标、重试、claim 合并、分页、批量写、列裁剪、
outbox/幂等表、审计保留期与请求体上限。"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.storage.memory_backend import CoreMemoryStore
from agent_base.core.storage.models import MessageNode, ThreadIndex
from agent_base.core.storage.mysql_backend import CoreMysqlStore
from agent_base.core.storage.mysql_pool import (
    is_retryable_mysql_error,
    register_pool,
    render_pool_metrics,
    run_with_mysql_retry,
    unregister_pool,
)
from agent_base.entrypoints.server import (
    _INVOKE_BODY_BYTES,
    _MAX_BODY_BYTES,
    _UPLOAD_BODY_BYTES,
    _body_limit_for,
)
from agent_base.extensions.filestore import MysqlUploadedFileStore
from agent_base.extensions.scheduler import (
    AUDIT_RETENTION_LOCK,
    JOB_RUNNERS,
    run_audit_retention,
)
from agent_base.extensions.toollog import (
    MemoryToolCallRecorder,
    MySqlToolCallRecorder,
    ToolCallRecord,
)
from agent_base_memory.store.memory_backend import MemoryMemoryStore
from agent_base_memory.store.models import DocChunk, MemoryOp, MemoryRecord
from agent_base_memory.store.mysql_backend import MysqlMemoryStore
from fakes import FakeMySQLPool, FakeRedisService


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"_env_file": None, "llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# ─────────────────────────── 池指标与重试（条目 4/22） ───────────────────────────


async def test_render_pool_metrics_aggregates_and_skips_closed() -> None:
    pool = FakeMySQLPool(maxsize=10, name="wp2_test")
    register_pool("wp2_test", pool)
    try:
        conn = await pool.acquire()
        rendered = render_pool_metrics()
        assert 'mysql_pool_size{pool="wp2_test"} 1' in rendered
        assert 'mysql_pool_freesize{pool="wp2_test"} 0' in rendered
        assert 'mysql_pool_used{pool="wp2_test"} 1' in rendered
        assert 'mysql_pool_maxsize{pool="wp2_test"} 10' in rendered
        assert 'mysql_pool_waiters{pool="wp2_test"} 0' in rendered
        await pool.release(conn)
        pool.close()
        assert "wp2_test" not in render_pool_metrics()
    finally:
        unregister_pool(pool)


def test_is_retryable_mysql_error_classifies_write_and_read() -> None:
    assert is_retryable_mysql_error(Exception(1213, "deadlock"))
    assert is_retryable_mysql_error(Exception(2006, "gone away"))
    assert is_retryable_mysql_error(Exception(1213, "deadlock"), write=True)
    assert not is_retryable_mysql_error(Exception(2006, "gone away"), write=True)
    assert not is_retryable_mysql_error(Exception(1062, "duplicate"))
    assert not is_retryable_mysql_error(RuntimeError("not mysql"))


async def test_run_with_mysql_retry_retries_transient_then_succeeds() -> None:
    calls = 0

    async def op() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise Exception(1213, "deadlock")
        return "ok"

    assert await run_with_mysql_retry(op, base_delay=0.0) == "ok"
    assert calls == 3


async def test_run_with_mysql_retry_write_does_not_retry_connection_loss() -> None:
    calls = 0

    async def op() -> str:
        nonlocal calls
        calls += 1
        raise Exception(2006, "server has gone away")

    with pytest.raises(Exception, match="server has gone away"):
        await run_with_mysql_retry(op, write=True, base_delay=0.0)
    assert calls == 1


async def test_run_with_mysql_retry_non_retryable_raises_immediately() -> None:
    calls = 0

    async def op() -> str:
        nonlocal calls
        calls += 1
        raise Exception(1062, "duplicate entry")

    with pytest.raises(Exception, match="duplicate entry"):
        await run_with_mysql_retry(op, base_delay=0.0)
    assert calls == 1


# ─────────────────────────── claim 合并与分页（条目 9/11/81） ───────────────────────────


async def test_claim_or_get_thread_index_memory_created_flag() -> None:
    store = CoreMemoryStore()
    entry = ThreadIndex(
        thread_id="chat:t1",
        user_id="alice",
        module="chat",
        title="hi",
        created_at=1.0,
        updated_at=1.0,
    )
    row, created = await store.claim_or_get_thread_index(entry)
    assert created is True
    assert row.user_id == "alice"

    refreshed = ThreadIndex(
        thread_id="chat:t1",
        user_id="alice",
        module="chat",
        title="hi",
        created_at=1.0,
        updated_at=2.0,
    )
    row2, created2 = await store.claim_or_get_thread_index(refreshed)
    assert created2 is False
    assert row2.updated_at == 2.0

    intruder = ThreadIndex(
        thread_id="chat:t1",
        user_id="bob",
        module="chat",
        title="steal",
        created_at=3.0,
        updated_at=3.0,
    )
    row3, created3 = await store.claim_or_get_thread_index(intruder)
    assert created3 is False
    assert row3.user_id == "alice"


async def test_claim_or_get_thread_index_mysql_uses_insert_ignore_rowcount() -> None:
    pool = FakeMySQLPool(maxsize=2, name="core")
    store = CoreMysqlStore(_settings(), pool=pool)
    store._table_ready = True
    entry = ThreadIndex(
        thread_id="chat:t1",
        user_id="alice",
        module="chat",
        title="hi",
        created_at=1.0,
        updated_at=1.0,
    )
    row = ("chat:t1", "alice", "chat", "hi", datetime(2026, 1, 1), datetime(2026, 1, 1))
    pool.next_rowcount = 1
    pool.results = [None, None, [row]]
    claimed, created = await store.claim_or_get_thread_index(entry)
    assert created is True
    assert claimed.user_id == "alice"
    assert any("INSERT IGNORE INTO thread_index" in sql for sql, _ in pool.executed)

    pool.next_rowcount = 0
    pool.results = [None, None, [row]]
    claimed2, created2 = await store.claim_or_get_thread_index(entry)
    assert created2 is False
    assert claimed2.thread_id == "chat:t1"


async def test_list_nodes_pagination_memory_and_sql() -> None:
    store = CoreMemoryStore()
    for seq in range(1, 6):
        await store.append_node(
            MessageNode(
                node_id=f"n{seq}",
                seq=seq,
                thread_id="chat:t1",
                parent_id=None,
                msg_id=f"m{seq}",
                role="user",
                content=str(seq),
            )
        )
    page = await store.list_nodes("chat:t1", after_seq=2, limit=2)
    assert [node.seq for node in page] == [3, 4]

    pool = FakeMySQLPool(maxsize=2, name="core")
    sql_store = CoreMysqlStore(_settings(), pool=pool)
    sql_store._table_ready = True
    pool.results = [[]]
    assert await sql_store.list_nodes("chat:t1", after_seq=2, limit=2) == []
    sql, params = pool.executed[-1]
    assert "seq > %s" in sql and "LIMIT %s" in sql
    assert params == ("chat:t1", 0, 2, 2, 2)


# ─────────────────────────── outbox / task_idempotency（条目 23/24） ───────────────────────────


async def test_outbox_and_task_idempotency_memory() -> None:
    store = CoreMemoryStore()
    await store.insert_outbox_event("e1", "thread.created", '{"thread_id": "t1"}')
    pending = await store.list_pending_outbox_events()
    assert [item["event_id"] for item in pending] == ["e1"]
    await store.mark_outbox_failed("e1")
    assert (await store.list_pending_outbox_events())[0]["attempts"] == 1
    await store.mark_outbox_published("e1")
    assert await store.list_pending_outbox_events() == []

    assert await store.claim_task_idempotency("task-1") is True
    assert await store.claim_task_idempotency("task-1") is False
    assert await store.get_task_idempotency("task-1") == "pending"
    await store.complete_task_idempotency("task-1", "result-1")
    assert await store.get_task_idempotency("task-1") == "done"
    await store.release_task_idempotency("task-1")
    assert await store.get_task_idempotency("task-1") is None


async def test_outbox_and_task_idempotency_mysql_sql() -> None:
    pool = FakeMySQLPool(maxsize=2, name="core")
    store = CoreMysqlStore(_settings(), pool=pool)
    store._table_ready = True
    await store.insert_outbox_event("e1", "file.ingested", "{}")
    assert "INSERT INTO outbox_events" in pool.executed[-1][0]

    pool.results = [[("e1", "file.ingested", "{}", 2, datetime(2026, 1, 1))]]
    pending = await store.list_pending_outbox_events(limit=5)
    assert pending[0]["event_id"] == "e1"
    assert pending[0]["attempts"] == 2

    await store.mark_outbox_published("e1")
    assert "UPDATE outbox_events SET status = 'published'" in pool.executed[-1][0]
    await store.mark_outbox_failed("e1")
    assert "attempts = attempts + %s" in pool.executed[-1][0]

    pool.next_rowcount = 1
    assert await store.claim_task_idempotency("task-1") is True
    assert "INSERT IGNORE INTO task_idempotency" in pool.executed[-1][0]
    pool.next_rowcount = 0
    assert await store.claim_task_idempotency("task-1") is False
    await store.complete_task_idempotency("task-1", "ref")
    assert "status = 'done'" in pool.executed[-1][0]
    pool.results = [[("done",)]]
    assert await store.get_task_idempotency("task-1") == "done"
    await store.release_task_idempotency("task-1")
    assert "DELETE FROM task_idempotency" in pool.executed[-1][0]


# ─────────────────────────── 批量写（条目 12/13/14/110） ───────────────────────────


def _memory_record(memory_id: str) -> MemoryRecord:
    return MemoryRecord(
        memory_id=memory_id,
        user_id="u1",
        agent_id="chat",
        kind="semantic",
        content=f"content-{memory_id}",
    )


async def test_upsert_memories_memory_backend() -> None:
    store = MemoryMemoryStore()
    await store.upsert_memories([_memory_record("m1"), _memory_record("m2")])
    assert (await store.get_memory("m1")) is not None
    assert (await store.get_memory("m2")) is not None


async def test_upsert_memories_mysql_batches_into_one_statement() -> None:
    pool = FakeMySQLPool(maxsize=2, name="memory")
    store = MysqlMemoryStore(_settings(), pool=pool)
    store._table_ready = True
    await store.upsert_memories([_memory_record("m1"), _memory_record("m2")])
    sql, params = pool.executed[-1]
    assert sql.startswith("REPLACE INTO memories")
    assert sql.count("(%s") == 2
    assert len(params) == 32


async def test_put_chunks_and_record_ops_batch_sql() -> None:
    pool = FakeMySQLPool(maxsize=2, name="memory")
    store = MysqlMemoryStore(_settings(), pool=pool)
    store._table_ready = True
    chunks = [
        DocChunk(
            chunk_id=f"c{i}",
            file_id="f1",
            thread_id="t1",
            user_id="u1",
            agent_id="chat",
            ordinal=i,
            text=f"text-{i}",
        )
        for i in range(3)
    ]
    await store.put_chunks(chunks)
    sql, params = pool.executed[-1]
    assert sql.startswith("REPLACE INTO doc_chunks")
    assert sql.count("(%s") == 3
    assert len(params) == 33

    ops = [MemoryOp(op_id=f"o{i}", op="extract", user_id="u1", thread_id="t1") for i in range(3)]
    await store.record_ops(ops)
    sql, params = pool.executed[-1]
    assert sql.startswith("INSERT INTO memory_ops")
    assert sql.count("(%s") == 3
    assert len(params) == 30


async def test_list_blocks_for_and_node_summaries_single_query() -> None:
    pool = FakeMySQLPool(maxsize=2, name="memory")
    store = MysqlMemoryStore(_settings(), pool=pool)
    store._table_ready = True
    pool.results = [[]]
    assert await store.list_blocks_for("u1", "chat") == []
    sql, params = pool.executed[-1]
    assert "agent_id IN ('*', %s)" in sql
    assert params == ("u1", "chat")

    pool.results = [[]]
    assert await store.get_node_summaries("u1", ["n1", "n2"]) == {}
    sql, params = pool.executed[-1]
    assert "node_id IN (%s, %s)" in sql
    assert params == ("u1", "n1", "n2")


async def test_delete_old_ops_and_versions() -> None:
    pool = FakeMySQLPool(maxsize=2, name="memory")
    store = MysqlMemoryStore(_settings(), pool=pool)
    store._table_ready = True
    pool.next_rowcount = 2
    assert await store.delete_old_ops(1000.0) == 2
    assert "DELETE FROM memory_ops WHERE created_at < %s" in pool.executed[-1][0]
    assert await store.delete_old_versions(1000.0) == 2
    assert "DELETE FROM memory_versions WHERE created_at < %s" in pool.executed[-1][0]


# ─────────────────────────── filestore 列裁剪（条目 16/85） ───────────────────────────


async def test_filestore_get_many_modes_trim_columns() -> None:
    pool = FakeMySQLPool(maxsize=2, name="filestore")
    store = MysqlUploadedFileStore(_settings(), pool=pool)
    created = datetime(2026, 1, 1, 12, 0, 0)
    meta_row = ("f1", "t1", "chat", "u1", "a.txt", "txt", 1, 2, False, 10, "", created)
    pool.results = [[meta_row]]
    infos = await store.get_many(["f1"], mode="meta")
    sql, _ = pool.executed[-1]
    assert "content" not in sql and "extracted_text" not in sql
    assert infos[0].file_id == "f1"
    assert infos[0].extracted_text == "" and infos[0].content == b""

    text_row = ("f1", "t1", "chat", "u1", "a.txt", "txt", 1, 2, False, 10, "", "hello", created)
    pool.results = [[text_row]]
    infos = await store.get_many(["f1"], mode="text")
    sql, _ = pool.executed[-1]
    assert "extracted_text" in sql and "content" not in sql
    assert infos[0].extracted_text == "hello" and infos[0].content == b""

    full_row = (
        "f1",
        "t1",
        "chat",
        "u1",
        "a.txt",
        "txt",
        1,
        2,
        False,
        10,
        "",
        "hello",
        b"raw",
        created,
    )
    pool.results = [[full_row]]
    infos = await store.get_many(["f1"], mode="full")
    sql, _ = pool.executed[-1]
    assert "content" in sql and "extracted_text" in sql
    assert infos[0].content == b"raw"

    with pytest.raises(ValueError, match="unknown filestore mode"):
        await store.get_many(["f1"], mode="bogus")


async def test_filestore_list_for_user_uses_meta_columns() -> None:
    pool = FakeMySQLPool(maxsize=2, name="filestore")
    store = MysqlUploadedFileStore(_settings(), pool=pool)
    created = datetime(2026, 1, 1, 12, 0, 0)
    pool.results = [[("f1", "t1", "chat", "u1", "a.txt", "txt", 1, 2, False, 10, "", created)]]
    infos = await store.list_for_user("u1")
    sql, _ = pool.executed[-1]
    assert "content" not in sql and "extracted_text" not in sql
    assert [info.file_id for info in infos] == ["f1"]


# ─────────────────────────── 审计保留期（条目 19） ───────────────────────────


class _FakeRecorder:
    def __init__(self, deleted: int = 3) -> None:
        self.deleted = deleted
        self.cutoffs: list[float] = []

    async def delete_older_than(self, cutoff: float) -> int:
        self.cutoffs.append(cutoff)
        return self.deleted


class _FakeMemory:
    def __init__(self) -> None:
        self.cutoffs: list[float] = []

    async def purge_audit(self, cutoff: float) -> dict[str, int]:
        self.cutoffs.append(cutoff)
        return {"memory_ops": 2, "memory_versions": 1}


def _retention_runtime(
    *,
    enabled: bool = True,
    dry_run: bool = False,
    recorder: Any = None,
    memory: Any = None,
    redis: Any = None,
) -> AgentRuntime:
    settings = _settings(
        retention={
            "audit_enabled": enabled,
            "dry_run": dry_run,
            "audit_days": 30,
        }
    )
    return AgentRuntime(
        settings=settings,
        llm=None,  # type: ignore[arg-type]
        modules={},
        tool_recorder=recorder,
        memory=memory,
        redis=redis,
    )


async def test_audit_retention_disabled_by_default() -> None:
    recorder = _FakeRecorder()
    memory = _FakeMemory()
    rt = _retention_runtime(enabled=False, recorder=recorder, memory=memory)
    result = await run_audit_retention(rt)
    assert result["reason"] == "disabled"
    assert recorder.cutoffs == [] and memory.cutoffs == []


async def test_audit_retention_dry_run_does_not_delete() -> None:
    recorder = _FakeRecorder()
    memory = _FakeMemory()
    rt = _retention_runtime(dry_run=True, recorder=recorder, memory=memory)
    result = await run_audit_retention(rt)
    assert result["reason"] == "dry_run"
    assert result["dry_run"] is True
    assert recorder.cutoffs == [] and memory.cutoffs == []


async def test_audit_retention_deletes_and_releases_lock() -> None:
    recorder = _FakeRecorder(deleted=3)
    memory = _FakeMemory()
    redis = FakeRedisService()
    rt = _retention_runtime(recorder=recorder, memory=memory, redis=redis)
    result = await run_audit_retention(rt)
    assert result["tool_calls"] == 3
    assert result["memory_ops"] == 2
    assert result["memory_versions"] == 1
    assert result["failed"] == 0
    assert len(recorder.cutoffs) == 1 and len(memory.cutoffs) == 1
    assert recorder.cutoffs[0] == pytest.approx(time.time() - 30 * 86400.0, abs=5.0)
    # 锁已释放：同一 key 可再次获取。
    token = await redis.acquire_lock(
        AUDIT_RETENTION_LOCK, ttl_seconds=10, acquire_timeout_seconds=0.0
    )
    assert token is not None


async def test_audit_retention_yields_when_lock_held() -> None:
    recorder = _FakeRecorder()
    memory = _FakeMemory()
    redis = FakeRedisService()
    await redis.acquire_lock(AUDIT_RETENTION_LOCK, ttl_seconds=10, acquire_timeout_seconds=0.0)
    rt = _retention_runtime(recorder=recorder, memory=memory, redis=redis)
    result = await run_audit_retention(rt)
    assert result["reason"] == "locked"
    assert recorder.cutoffs == [] and memory.cutoffs == []


def test_audit_retention_job_registered() -> None:
    assert "audit_retention" in JOB_RUNNERS


async def test_toollog_delete_older_than_memory_and_mysql() -> None:
    memory = MemoryToolCallRecorder()
    old = ToolCallRecord(call_id="c1", tool="t", status="ok")
    new = ToolCallRecord(call_id="c2", tool="t", status="ok")
    memory._records.append((old, 100.0))
    memory._records.append((new, 200.0))
    assert await memory.delete_older_than(150.0) == 1
    assert [record.call_id for record, _ in memory._records] == ["c2"]

    pool = FakeMySQLPool(maxsize=2, name="toollog")
    recorder = MySqlToolCallRecorder(_settings(), pool=pool)
    pool.next_rowcount = 4
    assert await recorder.delete_older_than(150.0) == 4
    assert (
        "DELETE FROM tool_call_records WHERE created_at < FROM_UNIXTIME(%s)"
        in (pool.executed[-1][0])
    )


# ─────────────────────────── 配置与请求体上限（条目 86/90） ───────────────────────────


def test_llm_max_concurrency_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).llm.max_concurrency == 2
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "4")
    assert Settings(_env_file=None).llm.max_concurrency == 4
    with pytest.raises(ValidationError, match="LLM_MAX_CONCURRENCY"):
        Settings(_env_file=None, llm={"max_concurrency": 0})


def test_body_limit_by_endpoint() -> None:
    assert _body_limit_for("/v1/agents/chat/files") == _UPLOAD_BODY_BYTES
    assert _body_limit_for("/v1/agents/chat/invoke") == _INVOKE_BODY_BYTES
    assert _body_limit_for("/v1/agents/chat/threads/t1/continue") == _INVOKE_BODY_BYTES
    assert _body_limit_for("/v1/agents/chat/threads/t1/resume") == _INVOKE_BODY_BYTES
    assert _body_limit_for("/v1/agents/chat/threads") == _MAX_BODY_BYTES
    assert _body_limit_for("/v1/memory/search") == _MAX_BODY_BYTES
