"""WP2 条目 1/2/3/21：统一 MySQL 连接池工厂与共享池注入的回归锁。"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from agent_base.core.config import Settings
from agent_base.core.storage import build_core_store
from agent_base.core.storage.mysql_backend import CoreMysqlStore
from agent_base.core.storage.mysql_pool import (
    DEFAULT_POOL_SIZES,
    close_pool,
    create_pool,
    resolve_pool_size,
    resolve_shared_pool_size,
)
from agent_base.extensions.filestore import MysqlUploadedFileStore, build_uploaded_file_store
from agent_base.extensions.toollog import MySqlToolCallRecorder, build_tool_call_recorder
from fakes import FakeMySQLPool


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"_env_file": None, "checkpointer_backend": "mysql"}
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_pool_size_defaults_unchanged() -> None:
    """默认值不变：core 2 / toollog 4 / memory 5 / filestore 2。"""
    s = _settings()
    assert DEFAULT_POOL_SIZES == {"core": 2, "toollog": 4, "memory": 5, "filestore": 2}
    assert resolve_pool_size(s, "core") == 2
    assert resolve_pool_size(s, "toollog") == 4
    assert resolve_pool_size(s, "memory") == 5
    assert resolve_pool_size(s, "filestore") == 2
    assert resolve_shared_pool_size(s) == 13


def test_pool_size_unified_and_component_overrides() -> None:
    s = _settings(mysql_pool_size=10)
    assert resolve_pool_size(s, "core") == 10
    assert resolve_pool_size(s, "toollog") == 10
    assert resolve_pool_size(s, "memory") == 10
    assert resolve_pool_size(s, "filestore") == 10
    assert resolve_shared_pool_size(s) == 10

    s2 = _settings(mysql_pool_size=10, mysql_pool_core_size=3, mysql_pool_filestore_size=6)
    assert resolve_pool_size(s2, "core") == 3
    assert resolve_pool_size(s2, "toollog") == 10
    assert resolve_pool_size(s2, "filestore") == 6


def test_memory_pool_size_legacy_override_still_works() -> None:
    """既有 MEMORY_MYSQL_POOL_SIZE 在未设 MYSQL_POOL_* 时继续生效。"""
    s = _settings(memory_mysql_pool_size=7)
    assert resolve_pool_size(s, "memory") == 7
    s2 = _settings(memory_mysql_pool_size=7, mysql_pool_size=4)
    assert resolve_pool_size(s2, "memory") == 4


async def test_create_pool_passes_explicit_connection_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_create_pool(**kwargs: Any) -> FakeMySQLPool:
        captured.update(kwargs)
        return FakeMySQLPool(maxsize=kwargs["maxsize"])

    monkeypatch.setitem(
        sys.modules, "aiomysql", types.SimpleNamespace(create_pool=fake_create_pool)
    )
    s = _settings(
        checkpointer_mysql_user="u1",
        checkpointer_mysql_database="db1",
        mysql_pool_size=8,
        mysql_pool_min=2,
        mysql_pool_acquire_timeout_seconds=3.5,
        mysql_pool_connect_timeout_seconds=4.5,
    )
    pool = await create_pool(s, component="core", client_flag=123)
    assert isinstance(pool, FakeMySQLPool)
    assert captured["maxsize"] == 8
    assert captured["minsize"] == 2
    assert captured["charset"] == "utf8mb4"
    assert captured["init_command"] == "SET time_zone = '+00:00'"
    assert captured["connect_timeout"] == 4.5
    assert captured["client_flag"] == 123
    assert captured["autocommit"] is True
    assert (captured["user"], captured["db"]) == ("u1", "db1")


def test_mysql_timestamp_helpers_use_utc() -> None:
    """会话时区固定 UTC：naive datetime 按 UTC 解释，不随本机时区漂移。"""
    from datetime import datetime

    from agent_base_memory.store.mysql_backend import MysqlMemoryStore

    settings = _settings()
    core = CoreMysqlStore(settings)
    memory = MysqlMemoryStore(settings)
    for store in (core, memory):
        assert store._to_sql_ts(0.0) == datetime(1970, 1, 1, 0, 0, 0)
        assert store._from_sql_ts(datetime(1970, 1, 1, 0, 0, 0)) == 0.0


async def test_create_runtime_shared_pool_keeps_found_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """共享池注入 CoreMysqlStore 时必须保留 CLIENT.FOUND_ROWS。"""
    from pymysql.constants import CLIENT

    from agent_base.core import bootstrap
    from agent_base.core.bootstrap import create_runtime

    captured: dict[str, Any] = {}

    async def fake_create_pool(
        settings: Settings,
        *,
        component: str,
        maxsize: int | None = None,
        client_flag: int = 0,
        **kwargs: Any,
    ) -> FakeMySQLPool:
        captured["component"] = component
        captured["client_flag"] = client_flag
        return FakeMySQLPool(maxsize=maxsize or 1)

    async def fake_build_checkpointer(settings: Settings) -> Any:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()

    monkeypatch.setattr("agent_base.core.storage.mysql_pool.create_pool", fake_create_pool)
    monkeypatch.setattr(bootstrap, "build_checkpointer", fake_build_checkpointer)
    settings = _settings(
        llm_api_key="sk-test",
        memory_enabled=False,
        redis_enabled=False,
        log_queue_enabled=False,
        task_queue_enabled=False,
        scheduler_enabled=False,
    )
    runtime = await create_runtime(settings)
    try:
        assert captured["component"] == "shared"
        assert captured["client_flag"] & CLIENT.FOUND_ROWS
    finally:
        await runtime.close()


async def test_close_pool_is_idempotent_and_none_safe() -> None:
    await close_pool(None)
    pool = FakeMySQLPool()
    await close_pool(pool)
    assert pool.closed is True


async def test_shared_pool_injected_into_all_stores() -> None:
    """条目 1：core / toollog / filestore / memory 共用同一 pool 对象。"""
    from agent_base_memory.store import MysqlMemoryStore, build_memory_store

    pool = FakeMySQLPool(maxsize=10, name="shared")
    s = _settings()
    core = CoreMysqlStore(s, pool=pool)
    recorder = MySqlToolCallRecorder(s, pool=pool)
    filestore = MysqlUploadedFileStore(s, pool=pool)
    memory = MysqlMemoryStore(s, pool=pool)
    assert await core._get_pool() is pool
    assert await filestore._get_pool() is pool
    assert await memory._get_pool() is pool
    assert recorder._pool_handle is pool

    # 工厂函数透传共享池。
    assert (await build_core_store(s, pool=pool))._pool is pool  # type: ignore[attr-defined]
    assert (await build_uploaded_file_store(s, pool=pool))._pool is pool  # type: ignore[attr-defined]
    assert build_tool_call_recorder(s, pool=pool)._pool_handle is pool  # type: ignore[attr-defined]
    assert (await build_memory_store(s, pool=pool))._pool is pool  # type: ignore[attr-defined]

    # 注入池的 store 关闭时不得关闭共享池（由运行时统一关闭）。
    await core.aclose()
    await filestore.aclose()
    await memory.aclose()
    await recorder.aclose()
    assert pool.closed is False
    await close_pool(pool)
    assert pool.closed is True


async def test_stores_create_own_pool_via_factory_when_not_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未注入共享池时各 store 经统一工厂自建，并在 aclose 时关闭自建池。"""
    created: list[FakeMySQLPool] = []

    async def fake_create_pool(**kwargs: Any) -> FakeMySQLPool:
        pool = FakeMySQLPool(maxsize=kwargs["maxsize"], name=kwargs.get("db", "fake"))
        created.append(pool)
        return pool

    monkeypatch.setitem(
        sys.modules, "aiomysql", types.SimpleNamespace(create_pool=fake_create_pool)
    )
    s = _settings()
    core = CoreMysqlStore(s)
    assert await core._get_pool() is created[0]
    await core.aclose()
    assert created[0].closed is True

    filestore = MysqlUploadedFileStore(s)
    assert await filestore._get_pool() is created[1]
    await filestore.aclose()
    assert created[1].closed is True
