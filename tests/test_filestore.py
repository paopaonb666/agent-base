"""extensions/filestore 的测试（M4b）：字节入库、绑定、级联、孤儿清理。"""

from __future__ import annotations

import sys
import time
import types

import pytest

from agent_base.core.config import Settings
from agent_base.extensions.filestore import (
    MemoryUploadedFileStore,
    MysqlUploadedFileStore,
    UploadedFileInfo,
    build_uploaded_file_store,
)


def _info(file_id: str = "f1", thread_id: str = "", **overrides: object) -> UploadedFileInfo:
    fields: dict[str, object] = {
        "file_id": file_id,
        "filename": "简历.pdf",
        "format": "pdf",
        "pages": 2,
        "paragraphs": None,
        "truncated": False,
        "text_len": 1771,
        "extracted_text": "刘骁铖 简历正文…",
        "content": b"%PDF-1.7 fake bytes",
        "thread_id": thread_id,
        "module": "chat",
    }
    fields.update(overrides)
    return UploadedFileInfo(**fields)  # type: ignore[arg-type]


async def test_memory_roundtrip_order_and_bind() -> None:
    store = MemoryUploadedFileStore()
    await store.save(_info("f1"))
    await store.save(_info("f2"))
    # get_many 按请求顺序返回（注入顺序与前端附件列表一致）
    rows = await store.get_many(["f2", "f1"])
    assert [r.file_id for r in rows] == ["f2", "f1"]
    assert rows[0].content == b"%PDF-1.7 fake bytes"
    assert rows[0].extracted_text.startswith("刘骁铖")
    await store.bind_thread(["f1", "f2"], "chat:t1")
    await store.delete_for_thread("chat:t1")
    assert await store.get_many(["f1", "f2"]) == []


async def test_memory_purge_orphans() -> None:
    store = MemoryUploadedFileStore()
    old = _info("old", created_at=time.time() - 25 * 3600)
    fresh = _info("fresh", created_at=time.time())
    bound = _info("bound", thread_id="chat:t1", created_at=time.time() - 25 * 3600)
    for info in (old, fresh, bound):
        await store.save(info)
    removed = await store.purge_orphans(max_age_hours=24)
    assert removed == 1
    remaining = await store.get_many(["old", "fresh", "bound"])
    assert [r.file_id for r in remaining] == ["fresh", "bound"]


# ── mysql（桥接路径，aiomysql 用替身） ──────────────────────────────


class _FakeCursor:
    def __init__(self, sink: list[tuple[str, object]]) -> None:
        self._sink = sink

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, sql: str, params: object = None) -> None:
        self._sink.append((sql, params))

    async def fetchall(self) -> list[object]:
        return []


class _FakeConnection:
    def __init__(self, sink: list[tuple[str, object]]) -> None:
        self._sink = sink
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._sink)

    def close(self) -> None:
        self.closed = True


async def test_mysql_save_and_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP2 条目 2：filestore 走共享连接池（不再每次操作 aiomysql.connect）。"""
    from fakes import FakeMySQLPool

    pool = FakeMySQLPool(maxsize=2, name="filestore")
    connect_calls = 0

    async def fake_connect(**kwargs: object) -> _FakeConnection:
        nonlocal connect_calls
        connect_calls += 1
        return _FakeConnection([])

    async def fake_create_pool(**kwargs: object) -> FakeMySQLPool:
        return pool

    monkeypatch.setitem(
        sys.modules,
        "aiomysql",
        types.SimpleNamespace(connect=fake_connect, create_pool=fake_create_pool),
    )
    settings = Settings(_env_file=None, checkpointer_backend="mysql")
    store = MysqlUploadedFileStore(settings)
    await store.save(_info("f1"))
    await store.bind_thread(["f1"], "chat:t1")
    await store.delete_for_thread("chat:t1")
    sqls = [sql for sql, _ in pool.executed]
    assert any("CREATE TABLE IF NOT EXISTS uploaded_files" in s for s in sqls)
    assert any("INSERT INTO uploaded_files" in s and "LONGBLOB" not in s for s in sqls)
    assert any(s.startswith("UPDATE uploaded_files") for s in sqls)
    assert any(s.startswith("DELETE FROM uploaded_files") for s in sqls)
    # 回归锁：池化后不再按操作新建连接（aiomysql.connect 计数为 0）。
    assert connect_calls == 0
    assert pool.acquire_count == 3
    assert pool.used == 0
    await store.aclose()
    assert pool.closed is True


# ── 装配 ────────────────────────────────────────────────────────────


async def test_build_store_follows_backend() -> None:
    memory_store = await build_uploaded_file_store(Settings(_env_file=None))
    assert isinstance(memory_store, MemoryUploadedFileStore)


async def test_user_id_roundtrip_and_delete_file(tmp_path: object) -> None:
    """user_id 落库读回 + delete_file 单行删除（撤销端点的存储基础）。"""
    store = MemoryUploadedFileStore()
    await store.save(_info("f1", user_id="alice"))
    assert (await store.get_many(["f1"]))[0].user_id == "alice"
    assert await store.delete_file("f1") is True
    assert await store.delete_file("f1") is False
    assert await store.get_many(["f1"]) == []


async def test_list_for_user_scopes_and_order() -> None:
    """list_for_user：用户精确匹配 + module 过滤 + 时间倒序。"""
    store = MemoryUploadedFileStore()
    base = time.time()
    await store.save(_info("a1", user_id="alice", created_at=base - 100))
    await store.save(_info("a2", user_id="alice", module="writer", created_at=base - 50))
    await store.save(_info("a3", user_id="alice", created_at=base))  # 最新
    await store.save(_info("b1", user_id="bob"))
    await store.save(_info("legacy"))  # 旧行空属主：不进任何人的列表

    all_alice = await store.list_for_user("alice")
    assert [r.file_id for r in all_alice] == ["a3", "a2", "a1"]  # created_at DESC
    writer_only = await store.list_for_user("alice", module="writer")
    assert [r.file_id for r in writer_only] == ["a2"]
    bob_rows = await store.list_for_user("bob")
    assert bob_rows[0].file_id == "b1"
    assert await store.list_for_user("carol") == []
    limited = await store.list_for_user("alice", limit=1)
    assert [r.file_id for r in limited] == ["a3"]


def test_mysql_bind_thread_no_overwrite_guard() -> None:
    """S5（终审-4）：MySQL 后端 bind_thread 必须带防覆写守卫——与
    Memory 后端同口径（已被其他线程绑定的不覆写）。无 MySQL 服务
    的环境下以 SQL 形态锁行为。"""
    import inspect

    from agent_base.extensions.filestore import MysqlUploadedFileStore

    source = inspect.getsource(MysqlUploadedFileStore.bind_thread)
    assert "thread_id = '' OR thread_id = %s" in source, (
        "MySQL bind_thread 无防覆写守卫（S5 在 MySQL 后端复发）"
    )


def _mysql_env() -> tuple[str, int, str, str]:
    import os

    return (
        os.environ.get("MYSQL_HOST", "127.0.0.1"),
        int(os.environ.get("MYSQL_PORT", "3306")),
        os.environ.get("MYSQL_USER", "root"),
        os.environ.get("MYSQL_PASSWORD", ""),
    )


@pytest.mark.integration
async def test_mysql_uploaded_file_store_semantics() -> None:
    """MysqlUploadedFileStore 落库语义（原 sqlite 用例改写，ADR-016；缺库跳过）：
    字节读回、绑定、级联删除、user_id 往返。"""
    pytest.importorskip("aiomysql")
    import aiomysql

    host, port, user, password = _mysql_env()
    try:
        conn = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")

    db = "agent_base_filestore_test"
    async with conn.cursor() as cur:
        await cur.execute("DROP DATABASE IF EXISTS `agent_base_filestore_test`")
        await cur.execute("CREATE DATABASE `agent_base_filestore_test` CHARACTER SET utf8mb4")
    conn.close()

    settings = Settings(
        _env_file=None,
        checkpointer_backend="mysql",
        checkpointer_mysql_host=host,
        checkpointer_mysql_port=port,
        checkpointer_mysql_user=user,
        checkpointer_mysql_password=password,
        checkpointer_mysql_database=db,
    )
    try:
        store = MysqlUploadedFileStore(settings)
        await store.save(_info("f1"))
        rows = await store.get_many(["f1"], mode="full")
        assert len(rows) == 1
        assert rows[0].content == b"%PDF-1.7 fake bytes"
        assert rows[0].pages == 2
        assert rows[0].truncated is False
        await store.bind_thread(["f1"], "chat:t1")
        rows = await store.get_many(["f1"])
        assert rows[0].thread_id == "chat:t1"
        # 已被绑定的文件不被其他线程覆写（S5 口径）。
        await store.bind_thread(["f1"], "chat:t2")
        rows = await store.get_many(["f1"])
        assert rows[0].thread_id == "chat:t1"
        await store.delete_for_thread("chat:t1")
        assert await store.get_many(["f1"]) == []

        await store.save(_info("f2", user_id="bob"))
        rows = await store.get_many(["f2"])
        assert rows[0].user_id == "bob"
        assert await store.delete_file("f2") is True
        assert await store.delete_file("f2") is False
    finally:
        cleanup = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
        async with cleanup.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_filestore_test`")
        cleanup.close()
