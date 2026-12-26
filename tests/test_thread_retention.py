"""对话保留期清理（perf B2）：调度任务 ``thread_retention`` 的回归锁。

这是本批唯一**删数据**的功能，锁的重点是"不该删的绝不删"：

- 默认关闭（``RETENTION_ENABLED=false``），声明了任务也不执行；
- 默认 dry_run：只打日志，任何存储都不动；
- 只删超过 ``max_idle_days`` 未活跃的线程，未到期的不碰；
- ``batch_size`` 封顶单次删除量，最久未活跃的先处理；
- 多实例：全局锁抢不到即让位；树锁争用的线程本轮跳过；
- 单条失败不中断批次；
- 枚举之后又活跃的线程被复核放过（删掉刚用过的对话是最坏的失误）；
- 任务参数只能把运行推向只读演练，不能关掉配置里的 dry_run。

线程索引/附件/记忆/审计用记录型替身（本用例测的是编排与闸门，不是
各存储的删除语义——那由 DELETE 端点与真库 integration 用例覆盖）。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pytest

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.storage import CoreMemoryStore, ThreadIndex
from agent_base.extensions import scheduler
from agent_base.extensions.scheduler import RETENTION_LOCK, run_thread_retention
from fakes import FakeRedisService, ScriptedChatModel

DAY = 86400.0
NOW = time.time()


class _FakeCheckpointer:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def adelete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class _FakeThreadIndex:
    """按 updated_at 枚举闲置线程的替身；``refresh_on_get`` 模拟枚举后又活跃。"""

    def __init__(self, threads: dict[str, float]) -> None:
        self.updated_at = dict(threads)
        self.deleted: list[str] = []
        self.nodes_deleted: list[str] = []
        self.plans_deleted: list[str] = []
        self.refresh_on_get: dict[str, float] = {}
        self.fail_get_on: set[str] = set()

    async def list_idle_threads(self, older_than: float, limit: int) -> list[str]:
        idle = sorted((ts, tid) for tid, ts in self.updated_at.items() if ts < older_than)
        return [tid for _, tid in idle[:limit]]

    async def get_thread_index(self, thread_id: str) -> ThreadIndex | None:
        if thread_id in self.fail_get_on:
            raise RuntimeError("thread_index unavailable")
        ts = self.updated_at.get(thread_id)
        if ts is None:
            return None
        if thread_id in self.refresh_on_get:
            ts = self.updated_at[thread_id] = self.refresh_on_get.pop(thread_id)
        return ThreadIndex(
            thread_id=thread_id, user_id="alice", module="chat", created_at=ts, updated_at=ts
        )

    async def delete_thread_index(self, thread_id: str) -> None:
        self.deleted.append(thread_id)
        self.updated_at.pop(thread_id, None)

    async def list_nodes(self, thread_id: str, *, include_deleted: bool = False) -> list[Any]:
        return []

    async def delete_nodes_for_thread(self, thread_id: str) -> None:
        self.nodes_deleted.append(thread_id)

    async def delete_plan(self, thread_id: str) -> None:
        self.plans_deleted.append(thread_id)


class _FakeFileStore:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.fail_on: set[str] = set()

    async def delete_for_thread(self, thread_id: str) -> None:
        if thread_id in self.fail_on:
            raise RuntimeError("disk on fire")
        self.deleted.append(thread_id)


class _FakeMemory:
    def __init__(self) -> None:
        self.purged: list[str] = []
        self.fail_on: set[str] = set()

    async def purge_thread(self, thread_id: str) -> None:
        if thread_id in self.fail_on:
            raise RuntimeError("memory store unavailable")
        self.purged.append(thread_id)


_UNSET = object()


def _runtime(
    threads: dict[str, float],
    *,
    enabled: bool = True,
    dry_run: bool = False,
    batch_size: int = 50,
    max_idle_days: int = 90,
    redis: FakeRedisService | None = None,
    checkpointer: Any = _UNSET,
) -> AgentRuntime:
    return AgentRuntime(
        settings=Settings(
            _env_file=None,
            llm_api_key="sk-test",
            retention_enabled=enabled,
            retention_dry_run=dry_run,
            retention_batch_size=batch_size,
            retention_max_idle_days=max_idle_days,
        ),
        llm=ScriptedChatModel([]),
        modules={},
        checkpointer=_FakeCheckpointer() if checkpointer is _UNSET else checkpointer,
        thread_index=_FakeThreadIndex(threads),
        file_store=_FakeFileStore(),
        memory=_FakeMemory(),
        redis=redis,
    )


def _stores(rt: AgentRuntime) -> dict[str, list[str]]:
    return {
        "checkpointer": rt.checkpointer.deleted,  # type: ignore[union-attr]
        "index": rt.thread_index.deleted,  # type: ignore[union-attr]
        "nodes": rt.thread_index.nodes_deleted,  # type: ignore[union-attr]
        "plan": rt.thread_index.plans_deleted,  # type: ignore[union-attr]
        "files": rt.file_store.deleted,  # type: ignore[union-attr]
        "memory": rt.memory.purged,  # type: ignore[union-attr]
    }


EXPIRED = {"chat:old1": NOW - 120 * DAY, "chat:old2": NOW - 200 * DAY}
FRESH = {"chat:new": NOW - 3 * DAY}


# ── 两道闸：默认关闭、默认 dry_run ─────────────────────────────────────────


def test_job_type_is_registered() -> None:
    assert "thread_retention" in scheduler.JOB_RUNNERS


def test_retention_settings_default_to_disabled_and_dry_run() -> None:
    retention = Settings(_env_file=None).retention
    assert (retention.enabled, retention.dry_run) == (False, True)
    assert (retention.max_idle_days, retention.batch_size) == (90, 50)


def test_retention_settings_read_flat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETENTION_ENABLED", "true")
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")
    monkeypatch.setenv("RETENTION_MAX_IDLE_DAYS", "30")
    monkeypatch.setenv("RETENTION_BATCH_SIZE", "5")
    retention = Settings(_env_file=None).retention
    assert (retention.enabled, retention.dry_run) == (True, False)
    assert (retention.max_idle_days, retention.batch_size) == (30, 5)


@pytest.mark.parametrize("field", ["retention_max_idle_days", "retention_batch_size"])
def test_retention_settings_reject_zero(field: str) -> None:
    """0 天等于"一切即时过期"——把手滑值挡在启动期。"""
    with pytest.raises(ValueError, match="must be >= 1"):
        Settings(_env_file=None, **{field: 0})


async def test_disabled_by_default_deletes_nothing() -> None:
    """RETENTION_ENABLED=false：任务被声明/触发也不执行。"""
    rt = _runtime({**EXPIRED, **FRESH}, enabled=False)
    summary = await run_thread_retention(rt)
    assert summary["reason"] == "disabled"
    assert all(records == [] for records in _stores(rt).values())


async def test_dry_run_is_the_default_and_deletes_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """只开 enabled、不动 dry_run：逐条打日志，任何存储都不动。"""
    rt = _runtime({**EXPIRED, **FRESH}, dry_run=True)
    caplog.set_level(logging.INFO, logger="agent_base.extensions.scheduler")
    summary = await run_thread_retention(rt)
    assert summary == {"processed": 2, "skipped": 0, "failed": 0, "dry_run": True}
    assert all(records == [] for records in _stores(rt).values())
    lines = " ".join(record.getMessage() for record in caplog.records)
    assert "dry-run" in lines and "chat:old1" in lines and "chat:old2" in lines
    assert "chat:new" not in lines  # 未到期的线程不出现在待删清单里


# ── 删除范围与批量 ─────────────────────────────────────────────────────────


async def test_deletes_expired_threads_across_every_store() -> None:
    rt = _runtime({**EXPIRED, **FRESH})
    summary = await run_thread_retention(rt)
    assert summary == {"processed": 2, "skipped": 0, "failed": 0, "dry_run": False}
    for name, records in _stores(rt).items():
        assert sorted(records) == ["chat:old1", "chat:old2"], name
    assert rt.thread_index.updated_at == FRESH  # type: ignore[union-attr]


async def test_batch_size_caps_one_run_oldest_first() -> None:
    threads = {f"chat:t{i}": NOW - (100 + i) * DAY for i in range(5)}
    rt = _runtime(threads, batch_size=2)
    summary = await run_thread_retention(rt)
    assert summary["processed"] == 2
    assert sorted(rt.checkpointer.deleted) == ["chat:t3", "chat:t4"]  # type: ignore[union-attr]
    # 再跑一轮继续推进：分批直到清完。
    assert (await run_thread_retention(rt))["processed"] == 2
    assert (await run_thread_retention(rt))["processed"] == 1
    assert (await run_thread_retention(rt))["processed"] == 0


async def test_rechecks_activity_before_deleting() -> None:
    """枚举之后线程又活跃了（updated_at 被刷新）——复核放过，不删。"""
    rt = _runtime(dict(EXPIRED))
    rt.thread_index.refresh_on_get = {"chat:old2": NOW}  # type: ignore[union-attr]
    summary = await run_thread_retention(rt)
    assert (summary["processed"], summary["skipped"]) == (1, 1)
    assert all(records == ["chat:old1"] for records in _stores(rt).values())


# ── 并发与失败隔离 ─────────────────────────────────────────────────────────


async def test_yields_when_another_instance_holds_the_lock() -> None:
    redis = FakeRedisService()
    assert (
        await redis.acquire_lock(RETENTION_LOCK, ttl_seconds=60, acquire_timeout_seconds=0.0)
        is not None
    )
    rt = _runtime(dict(EXPIRED), redis=redis)
    summary = await run_thread_retention(rt)
    assert summary["reason"] == "locked"
    assert all(records == [] for records in _stores(rt).values())


async def test_lock_is_released_after_the_run() -> None:
    redis = FakeRedisService()
    rt = _runtime(dict(EXPIRED), redis=redis)
    assert (await run_thread_retention(rt))["processed"] == 2
    assert (
        await redis.acquire_lock(RETENTION_LOCK, ttl_seconds=60, acquire_timeout_seconds=0.0)
        is not None
    )


async def test_single_failure_does_not_abort_batch() -> None:
    """单条失败不中断批次；失败线程的索引行保留，作为下一轮重试的依据。"""
    rt = _runtime({**EXPIRED, "chat:old3": NOW - 150 * DAY})
    rt.file_store.fail_on = {"chat:old2"}  # type: ignore[union-attr]
    summary = await run_thread_retention(rt)
    assert (summary["processed"], summary["failed"]) == (2, 1)
    # purge_thread_data 不是原子的：old2 的 checkpoint 已删、索引行仍在——
    # 索引行最后删，正是为了让失败的线程留在候选集里被重试。
    assert sorted(rt.thread_index.deleted) == ["chat:old1", "chat:old3"]  # type: ignore[union-attr]
    rt.file_store.fail_on.clear()  # type: ignore[union-attr]
    assert (await run_thread_retention(rt))["processed"] == 1
    assert sorted(rt.thread_index.deleted) == ["chat:old1", "chat:old2", "chat:old3"]  # type: ignore[union-attr]


async def test_thread_busy_with_tree_write_is_skipped_this_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """树锁争用（在途 invoke/维护操作）→ TreeBusyError → 本轮跳过（一行都不删），下轮再清。"""
    # 树锁等待超时 10s 默认——测试注入短超时，别让用例空等。
    monkeypatch.setattr("agent_base.core.storage.tree._TREE_LOCK_TIMEOUT_SECONDS", 0.05)
    redis = FakeRedisService()
    tree_key = "lock:tree:chat:old1"
    token = await redis.acquire_lock(tree_key, ttl_seconds=60, acquire_timeout_seconds=0.0)
    assert token is not None
    rt = _runtime(dict(EXPIRED), redis=redis)
    summary = await run_thread_retention(rt)
    assert (summary["processed"], summary["skipped"], summary["failed"]) == (1, 1, 0)
    assert rt.thread_index.deleted == ["chat:old2"]  # type: ignore[union-attr]
    # old1 的树锁没拿到：六个存储对 old1 都没动过（"本轮跳过"才成立——
    # checkpoint/附件若在锁外先删，在途对话的数据就丢了）。
    assert all("chat:old1" not in records for records in _stores(rt).values())
    # old1 的索引行仍在：树锁释放后下一轮把它清掉。
    assert await redis.release_lock(tree_key, token) is True
    assert (await run_thread_retention(rt))["processed"] == 1
    assert sorted(rt.thread_index.deleted) == ["chat:old1", "chat:old2"]  # type: ignore[union-attr]


async def test_memory_failure_keeps_index_row_for_next_round_retry() -> None:
    """记忆级联失败：索引行最后删所以还在——下一轮仍能找到并重试（不产永久孤儿）。"""
    rt = _runtime(dict(EXPIRED))
    rt.memory.fail_on = {"chat:old1"}  # type: ignore[union-attr]
    summary = await run_thread_retention(rt)
    assert (summary["processed"], summary["failed"]) == (1, 1)
    assert rt.thread_index.deleted == ["chat:old2"]  # type: ignore[union-attr]
    assert "chat:old1" in rt.thread_index.updated_at  # type: ignore[union-attr]  # 索引行仍在
    rt.memory.fail_on.clear()  # type: ignore[union-attr]
    assert (await run_thread_retention(rt))["processed"] == 1
    assert sorted(rt.thread_index.deleted) == ["chat:old1", "chat:old2"]  # type: ignore[union-attr]
    assert "chat:old1" not in rt.thread_index.updated_at  # type: ignore[union-attr]


async def test_storage_unavailable_yields_reason() -> None:
    assert (await run_thread_retention(_runtime(dict(EXPIRED), checkpointer=None)))[
        "reason"
    ] == "storage_unavailable"
    rt = _runtime(dict(EXPIRED))
    rt.thread_index = None
    assert (await run_thread_retention(rt))["reason"] == "storage_unavailable"


async def test_recheck_read_failure_is_isolated_to_one_thread() -> None:
    """删除前复核的读失败只记单条 failed，不中止整批（其余线程照常清）。"""
    rt = _runtime(dict(EXPIRED))
    rt.thread_index.fail_get_on = {"chat:old1"}  # type: ignore[union-attr]
    summary = await run_thread_retention(rt)
    assert (summary["processed"], summary["failed"]) == (1, 1)
    assert rt.thread_index.deleted == ["chat:old2"]  # type: ignore[union-attr]
    rt.thread_index.fail_get_on.clear()  # type: ignore[union-attr]
    assert (await run_thread_retention(rt))["processed"] == 1


# ── 任务参数只能推向只读 ───────────────────────────────────────────────────


async def test_job_params_can_only_force_dry_run() -> None:
    rt = _runtime(dict(EXPIRED), dry_run=False)
    forced = await scheduler._run_thread_retention(rt, {"dry_run": True})
    assert forced["dry_run"] is True
    assert all(records == [] for records in _stores(rt).values())

    rt = _runtime(dict(EXPIRED), dry_run=True)
    # 配置里是 dry_run：参数写 false 也关不掉。
    assert (await scheduler._run_thread_retention(rt, {"dry_run": False}))["dry_run"] is True
    assert all(records == [] for records in _stores(rt).values())


# ── 索引存储的候选枚举 ─────────────────────────────────────────────────────


async def test_memory_backend_has_nothing_to_purge() -> None:
    """进程内数据随进程消亡：候选恒为空，保留期清理不会去删内存后端的线程。"""
    store = CoreMemoryStore()
    assert await store.list_idle_threads(time.time() + DAY, limit=10) == []
