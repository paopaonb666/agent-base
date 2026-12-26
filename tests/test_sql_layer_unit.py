"""SQL 生成层的无库单元测试（ADR-016 之后对 sqlite 测试「出路 1」的补位）。

sqlite 后端删除后，两个 SQL 共享层（``core/storage/sql_base.py`` 与记忆包
``store/sql_base.py``）的逻辑只剩 integration 标记的真 MySQL 用例覆盖——
本地没有 MySQL 时它们整片跳过，覆盖率门 ``--cov-fail-under=85`` 失守
（隔离校验实测 84.78%）。这里用「记录型替身」驱动 SQL 层：不连库，断言
生成的 SQL 文本与绑定参数、行解码与时间戳兜底——这些是纯逻辑，本就不该
依赖数据库。

同时充当几处真实缺陷的无库回归锁（都曾在 MySQL 上炸、而 sqlite 路径测
不出来）：保留字 ``cursor`` 必须反引号；``NOT LIKE 'profile:%%'`` 的字面
``%`` 必须写成 ``%%``（aiomysql 用 pyformat）；决稳次序键；pre-1970 时间
戳在 Windows 上的 ``OSError`` 兜底（R4-6）；连接池带 ``CLIENT.FOUND_ROWS``。
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from agent_base.core.config import Settings
from agent_base.core.storage import MessageNode, ThreadIndex
from agent_base.core.storage.ddl import _MYSQL_DDLS as _CORE_MYSQL_DDLS
from agent_base.core.storage.mysql_backend import CoreMysqlStore
from agent_base.core.storage.sql_base import _CoreSqlStoreBase
from agent_base_memory.store import MemoryRecord, MemoryStoreError
from agent_base_memory.store.mysql_backend import MysqlMemoryStore
from agent_base_memory.store.sql_base import _SqlMemoryStoreBase

TS = 1_700_000_000.123456
DT = datetime.fromtimestamp(TS)


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


class _RecordingCoreStore(_CoreSqlStoreBase):
    """记录 ``(sql, params)`` 并按脚本返回行/rowcount；不连库。"""

    def __init__(self, rows: Sequence[tuple[Any, ...]] = (), rowcount: int = 0) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._rows = list(rows)
        self._rowcount = rowcount

    async def _execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        # 与 CoreMysqlStore._execute 同口径：翻译后的语句才交给游标。
        self.calls.append((self._sql(sql), tuple(params)))
        return self._rowcount

    async def _fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        self.calls.append((self._sql(sql), tuple(params)))
        return list(self._rows)

    def _to_sql_ts(self, seconds: float) -> Any:
        return datetime.fromtimestamp(seconds)

    # 用真实 MySQL 后端的兜底实现（被测对象之一）。
    _from_sql_ts = CoreMysqlStore._from_sql_ts


class _RecordingMemoryStore(_SqlMemoryStoreBase):
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.rowcount = 0

    async def _execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        self.calls.append((self._sql(sql), tuple(params)))
        return self.rowcount

    async def _fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        self.calls.append((self._sql(sql), tuple(params)))
        return []

    def _to_sql_ts(self, seconds: float) -> Any:
        return datetime.fromtimestamp(seconds)

    _from_sql_ts = MysqlMemoryStore._from_sql_ts


def _node_row(node_id: str = "n1", **overrides: Any) -> tuple[Any, ...]:
    """一行 message_nodes（列序 = _NODE_COLUMNS）。"""
    row: dict[str, Any] = {
        "node_id": node_id,
        "seq": 3,
        "thread_id": "chat:t1",
        "parent_id": "n0",
        "msg_id": "m-1",
        "role": "ai",
        "content": "hi",
        "content_json": 1,
        "tool_calls_json": "[]",
        "tool_call_id": "",
        "name": "calculator",
        "status": "ok",
        "attachments_json": "[]",
        "label": "L",
        "starred": 1,
        "archived": 0,
        "created_at": DT,
        "deleted_at": None,
    }
    row.update(overrides)
    return tuple(row.values())


def _entry(**overrides: Any) -> ThreadIndex:
    fields: dict[str, Any] = {
        "thread_id": "chat:t1",
        "user_id": "alice",
        "module": "chat",
        "title": "标题",
        "created_at": TS,
        "updated_at": TS,
    }
    fields.update(overrides)
    return ThreadIndex(**fields)


# ── 基座 SQL 层：方言与连接原语 ─────────────────────────────────────────────


def test_dialect_helpers_emit_mysql_statements() -> None:
    store = _RecordingCoreStore()
    assert store._sql("a = ? AND b IN (?, ?)") == "a = %s AND b IN (%s, %s)"
    assert store._insert_ignore_into("thread_index", ("thread_id", "user_id")) == (
        "INSERT IGNORE INTO thread_index (thread_id, user_id) VALUES (%s, %s)"
    )
    # 保留字列名由调用方带反引号传入（MySQL 8.0.3+ 的 cursor）。
    assert store._replace_into("plan_snapshots", ("thread_id", "`cursor`")) == (
        "REPLACE INTO plan_snapshots (thread_id, `cursor`) VALUES (%s, %s)"
    )


# ── 基座 SQL 层：会话索引 ──────────────────────────────────────────────────


async def test_claim_thread_index_is_insert_ignore_then_conditional_update() -> None:
    """认领三步：INSERT IGNORE → 仅属主一致才刷新 → SELECT 权威行（属主不会被翻转）。"""
    store = _RecordingCoreStore(rows=[("chat:t1", "alice", "chat", "标题", DT, DT)])
    claimed = await store.claim_thread_index(_entry())
    sqls = [sql for sql, _ in store.calls]
    assert sqls[0].startswith("INSERT IGNORE INTO thread_index")
    assert sqls[1] == (
        "UPDATE thread_index SET updated_at = %s WHERE thread_id = %s AND user_id = %s"
    )
    assert store.calls[1][1] == (DT, "chat:t1", "alice")
    assert sqls[2].endswith("FROM thread_index WHERE thread_id = %s")
    assert (claimed.user_id, claimed.title) == ("alice", "标题")


async def test_claim_retries_once_when_select_reads_empty_then_raises_if_persistent() -> None:
    """T3：SELECT 读空（并发删除窗口）重试一次；仍空必须报错而不是冒充权威行。"""
    store = _RecordingCoreStore()
    original = store._fetch_all
    script: list[list[tuple[Any, ...]]] = [
        [],
        [("chat:t1", "alice", "chat", "", DT, DT)],
    ]

    async def flaky(sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        if "FROM thread_index" in sql and script:
            store._rows = script.pop(0)
        return await original(sql, params)

    store._fetch_all = flaky  # type: ignore[method-assign]
    assert (await store.claim_thread_index(_entry())).user_id == "alice"
    assert sum(1 for sql, _ in store.calls if sql.startswith("INSERT IGNORE")) == 2

    always_empty = _RecordingCoreStore(rows=[])
    with pytest.raises(RuntimeError, match="chat:t1"):
        await always_empty.claim_thread_index(_entry())


async def test_list_thread_index_orders_by_recency_then_thread_id() -> None:
    """R4-7 决稳：同（微）秒并列按 thread_id，跨请求顺序不翻转。"""
    store = _RecordingCoreStore()
    await store.list_thread_index("alice", module="chat", limit=7)
    sql, params = store.calls[0]
    assert "WHERE user_id = %s AND module = %s" in sql
    assert sql.endswith("ORDER BY updated_at DESC, thread_id DESC LIMIT %s")
    assert params == ("alice", "chat", 7)


async def test_thread_row_decoder_fills_empty_strings() -> None:
    store = _RecordingCoreStore(rows=[("chat:t1", None, None, None, DT, DT)])
    entry = await store.get_thread_index("chat:t1")
    assert (entry.user_id, entry.module, entry.title) == ("", "", "")
    assert entry.updated_at == pytest.approx(TS)
    store._rows = []
    assert await store.get_thread_index("nope") is None


async def test_list_idle_threads_filters_by_last_active() -> None:
    """保留期清理的候选枚举（perf B2）：按 updated_at 过滤、最久未活跃在前、LIMIT 封顶。"""
    store = _RecordingCoreStore(rows=[("chat:old",)])
    assert await store.list_idle_threads(TS - 90 * 86400, 50) == ["chat:old"]
    sql, params = store.calls[0]
    assert sql == (
        "SELECT thread_id FROM thread_index WHERE updated_at < %s"
        " ORDER BY updated_at, thread_id LIMIT %s"
    )
    assert params == (DT - timedelta(days=90), 50)
    assert await store.list_idle_threads(TS, 0) == ["chat:old"]
    assert store.calls[1][1][1] == 1  # limit 下限 1


# ── 基座 SQL 层：计划快照（保留字 cursor） ─────────────────────────────────


async def test_plan_sql_quotes_reserved_word_cursor() -> None:
    """cursor 是 MySQL 8.0.3+ 保留字：REPLACE 与 SELECT 都必须反引号（否则 1064）。"""
    store = _RecordingCoreStore()
    await store.save_plan(
        thread_id="chat:t1", module="planner", tasks=[{"id": 1}], cursor=2, replans=1
    )
    sql, params = store.calls[0]
    assert sql.startswith(
        "REPLACE INTO plan_snapshots (thread_id, module, tasks_json, `cursor`, replans, updated_at)"
    )
    assert params[:5] == ("chat:t1", "planner", '[{"id": 1}]', 2, 1)
    store._rows = [("planner", "not json", 3, 1)]
    plan = await store.get_plan("chat:t1")
    select = store.calls[1][0]
    assert "tasks_json, `cursor`, replans FROM plan_snapshots WHERE thread_id = %s" in select
    assert plan == {
        "thread_id": "chat:t1",
        "module": "planner",
        "tasks": [],  # 畸形 JSON 容错为空表
        "cursor": 3,
        "replans": 1,
    }


# ── 基座 SQL 层：消息树 ────────────────────────────────────────────────────


async def test_update_node_meta_builds_only_requested_columns() -> None:
    store = _RecordingCoreStore(rowcount=1)
    assert await store.update_node_meta("chat:t1", "n1", starred=True, label="x" * 200) is True
    sql, params = store.calls[0]
    assert sql == (
        "UPDATE message_nodes SET label = %s, starred = %s WHERE thread_id = %s AND node_id = %s"
    )
    assert params == ("x" * 120, 1, "chat:t1", "n1")  # label 截到 120
    store._rowcount = 0
    assert await store.update_node_meta("chat:t1", "nope", archived=False) is False


async def test_update_node_meta_without_fields_falls_back_to_existence_check() -> None:
    store = _RecordingCoreStore(rows=[_node_row("n1")])
    assert await store.update_node_meta("chat:t1", "n1") is True
    assert len(store.calls) == 1
    assert store.calls[0][0].endswith("FROM message_nodes WHERE thread_id = %s AND node_id = %s")


async def test_node_decoder_coerces_row_values() -> None:
    store = _RecordingCoreStore(rows=[_node_row("n1", deleted_at=DT)])
    nodes = await store.list_nodes("chat:t1")
    assert [node.node_id for node in nodes] == ["n1"]
    node = nodes[0]
    assert (node.seq, node.parent_id, node.msg_id, node.content_json) == (3, "n0", "m-1", 1)
    assert node.starred is True and node.archived is False and node.deleted is True
    assert node.created_at == pytest.approx(TS)
    assert store.calls[0][0].endswith("WHERE thread_id = %s AND deleted_at IS NULL ORDER BY seq")
    store._rows = [_node_row("n1"), _node_row("n2", parent_id="n1", role="human", starred=0)]
    assert len(await store.list_nodes("chat:t1", include_deleted=True)) == 2


async def test_append_node_allocates_seq_and_binds_columns_in_order() -> None:
    store = _RecordingCoreStore(rows=[(5,)])
    node = MessageNode(node_id="n6", thread_id="chat:t1", parent_id="n1", role="human", content="q")
    await store.append_node(node)
    assert store.calls[0] == (
        "SELECT COALESCE(MAX(seq), 0) FROM message_nodes WHERE thread_id = %s",
        ("chat:t1",),
    )
    sql, params = store.calls[1]
    assert sql.startswith(
        "INSERT INTO message_nodes (node_id, seq, thread_id, parent_id, msg_id, role,"
    )
    assert sql.count("%s") == len(params) == 18
    assert params[:6] == ("n6", 6, "chat:t1", "n1", "", "human")


async def test_set_nodes_deleted_binds_marks_once() -> None:
    store = _RecordingCoreStore(rowcount=2)
    assert await store.set_nodes_deleted("chat:t1", ["n2", "n3"], deleted=True) == 2
    sql, params = store.calls[0]
    assert sql == (
        "UPDATE message_nodes SET deleted_at = %s WHERE thread_id = %s AND node_id IN (%s, %s)"
    )
    assert params[1:] == ("chat:t1", "n2", "n3") and isinstance(params[0], datetime)
    await store.set_nodes_deleted("chat:t1", ["n2"], deleted=False)
    assert store.calls[1][1][0] is None  # 恢复 = 清标
    assert await store.set_nodes_deleted("chat:t1", [], deleted=True) == 0
    assert len(store.calls) == 2  # 空清单不发 SQL


async def test_tree_pointer_upsert_read_and_clear() -> None:
    store = _RecordingCoreStore()
    assert await store.set_current_node("chat:t1", "n2") is True
    sql, params = store.calls[0]
    assert sql == (
        "REPLACE INTO tree_pointers (thread_id, current_node_id, updated_at) VALUES (%s, %s, %s)"
    )
    assert params[:2] == ("chat:t1", "n2")
    assert await store.set_current_node("chat:t1", None) is True
    assert store.calls[1] == ("DELETE FROM tree_pointers WHERE thread_id = %s", ("chat:t1",))
    store._rows = [("n2",)]
    assert await store.get_current_node("chat:t1") == "n2"
    await store.delete_nodes_for_thread("chat:t1")
    assert [sql for sql, _ in store.calls[-2:]] == [
        "DELETE FROM message_nodes WHERE thread_id = %s",
        "DELETE FROM tree_pointers WHERE thread_id = %s",
    ]


# ── 时间戳兜底（R4-6） ─────────────────────────────────────────────────────


@pytest.mark.parametrize("guard", [CoreMysqlStore._from_sql_ts, MysqlMemoryStore._from_sql_ts])
def test_mysql_from_sql_ts_guards_pre_epoch_and_garbage(guard: Any) -> None:
    """pre-1970 在 Windows 上 timestamp() 抛 OSError 22——必须兜底而不是穿透。

    平台无关断言：POSIX 上 pre-1970 返回负的合法时间戳，Windows 上走兜底
    （当前时间）——两者都不能抛。
    """
    probe = SimpleNamespace()
    assert guard(probe, DT) == pytest.approx(TS)
    assert math.isfinite(guard(probe, datetime(1969, 12, 31, 23, 59, 59)))
    before = time.time()
    assert guard(probe, "not-a-timestamp") >= before
    assert guard(probe, None) >= before


# ── MySQL 后端的连接与自举（aiomysql 用替身） ──────────────────────────────


async def test_core_mysql_pool_requests_found_rows_and_is_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FOUND_ROWS：UPDATE 回报匹配行数（同值再写不算 0），与内存后端同口径。"""
    from pymysql.constants import CLIENT

    captured: dict[str, Any] = {}

    class _Pool:
        async def acquire(self) -> Any:
            return object()

        def release(self, conn: Any) -> None: ...

        def close(self) -> None: ...

        async def wait_closed(self) -> None: ...

    async def fake_create_pool(**kwargs: Any) -> _Pool:
        captured.update(kwargs)
        return _Pool()

    monkeypatch.setitem(sys.modules, "aiomysql", SimpleNamespace(create_pool=fake_create_pool))
    store = CoreMysqlStore(
        _settings(
            checkpointer_backend="mysql",
            checkpointer_mysql_user="u1",
            checkpointer_mysql_database="db1",
        )
    )
    await store._get_pool()
    await store._get_pool()  # 池只建一次
    assert captured["client_flag"] & CLIENT.FOUND_ROWS
    assert captured["autocommit"] is True
    assert (captured["user"], captured["db"]) == ("u1", "db1")


async def test_core_mysql_store_bootstraps_each_table_once() -> None:
    executed: list[str] = []

    class _Cursor:
        async def execute(self, sql: str, params: Any = None) -> None:
            executed.append(sql)

    store = CoreMysqlStore(_settings(checkpointer_backend="mysql"))
    cursor = _Cursor()
    await store._ensure_tables(cursor)
    await store._ensure_tables(cursor)
    assert executed == list(_CORE_MYSQL_DDLS)


async def test_factories_build_mysql_backends_without_connecting() -> None:
    """装配不连库（首次操作才建池）；未知后端降级为 None/报错。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.storage import CoreMysqlStore as _CoreMysql
    from agent_base.core.storage import build_core_store
    from agent_base.extensions.filestore import MysqlUploadedFileStore, build_uploaded_file_store
    from agent_base.extensions.memory import build_checkpointer
    from agent_base.extensions.toollog import MySqlToolCallRecorder, build_tool_call_recorder
    from agent_base_memory.store import build_memory_store

    settings = _settings(checkpointer_backend="mysql")
    assert isinstance(await build_core_store(settings), _CoreMysql)
    assert isinstance(await build_uploaded_file_store(settings), MysqlUploadedFileStore)
    assert isinstance(build_tool_call_recorder(settings), MySqlToolCallRecorder)
    assert isinstance(await build_memory_store(settings), MysqlMemoryStore)
    assert isinstance(
        await build_checkpointer(_settings(checkpointer_backend="memory")), InMemorySaver
    )
    with pytest.raises(ValueError, match="unknown CHECKPOINTER_BACKEND"):
        await build_checkpointer(
            SimpleNamespace(checkpointer=SimpleNamespace(backend="nonsense"))  # type: ignore[arg-type]
        )
    unknown = SimpleNamespace(
        checkpointer=SimpleNamespace(backend="nonsense"),
        toolkit=SimpleNamespace(call_log_enabled=True),
    )
    assert await build_core_store(unknown) is None  # type: ignore[arg-type]
    assert await build_uploaded_file_store(unknown) is None  # type: ignore[arg-type]
    assert build_tool_call_recorder(unknown) is None  # type: ignore[arg-type]
    assert await build_memory_store(unknown) is None  # type: ignore[arg-type]


# ── 记忆包 SQL 层 ──────────────────────────────────────────────────────────


async def test_list_memories_escapes_like_percent_for_pyformat() -> None:
    """aiomysql 用 pyformat：SQL 里的字面 % 必须写成 %%，否则 ValueError。"""
    store = _RecordingMemoryStore()
    await store.list_memories(
        "alice", agent_id="chat", exclude_profile=True, statuses=("active",), kinds=("semantic",)
    )
    sql, params = store.calls[0]
    assert " AND memory_id NOT LIKE 'profile:%%'" in sql
    assert "?" not in sql
    assert " AND (agent_id = %s OR agent_id = '*')" in sql
    assert sql.endswith("ORDER BY updated_at DESC, memory_id DESC LIMIT %s")  # parity-23 决稳
    assert params[0] == "alice" and "chat" in params and "semantic" in params


async def test_list_memories_needing_embedding_escapes_like_percent() -> None:
    store = _RecordingMemoryStore()
    await store.list_memories_needing_embedding(3)
    sql, params = store.calls[0]
    assert "memory_id NOT LIKE 'profile:%%'" in sql
    assert "embedding_dim != %s" in sql
    assert params == (3, 100)


async def test_ops_and_versions_tiebreak_on_seq() -> None:
    store = _RecordingMemoryStore()
    await store.list_ops("alice", limit=5)
    assert store.calls[0][0].endswith(
        "WHERE user_id = %s ORDER BY created_at DESC, seq DESC LIMIT %s"
    )
    await store.list_ops()
    assert store.calls[1][1] == (100,)
    await store.list_versions("m1")
    assert store.calls[2][0].endswith(
        "WHERE memory_id = %s ORDER BY created_at DESC, seq DESC LIMIT %s"
    )
    assert store.calls[2][1] == ("m1", 50)
    assert store._OPS_TIEBREAK == store._VERSIONS_TIEBREAK == "seq DESC"


async def test_upsert_memory_round_trips_through_row_decoder() -> None:
    record = MemoryRecord(
        memory_id="m1",
        user_id="alice",
        agent_id="chat",
        kind="semantic",
        content="用户偏好简洁的中文回答",
        tags=["偏好"],
        embedding=b"\x01\x02",
        embedding_dim=2,
        salience=0.8,
        source_thread_id="chat:t1",
        source_refs=["m0"],
        created_at=TS,
        updated_at=TS,
        last_accessed_at=TS,
        access_count=3,
    )
    store = _RecordingMemoryStore()
    await store.upsert_memory(record)
    sql, params = store.calls[0]
    assert "REPLACE INTO memories (memory_id, user_id, agent_id, kind, content, tags_json," in sql
    assert "?" not in sql and sql.count("%s") == len(params) == 16
    decoded = store._record_from_row(params)
    assert (decoded.memory_id, decoded.tags, decoded.embedding) == ("m1", ["偏好"], b"\x01\x02")
    assert decoded.source_refs == ["m0"] and decoded.access_count == 3
    assert decoded.salience == pytest.approx(0.8)
    assert decoded.created_at == pytest.approx(TS)
    assert decoded.last_accessed_at == pytest.approx(TS)
    with pytest.raises(MemoryStoreError):
        await store.upsert_memory(
            MemoryRecord(
                memory_id="m2", user_id="alice", agent_id="chat", kind="gossip", content="x"
            )
        )
    assert len(store.calls) == 1  # 校验先于写库


async def test_thread_scoped_deletes_keep_cross_session_memories() -> None:
    """线程消亡只清摘要与分块；跨会话记忆保留（出处仍在 source_thread_id）。"""
    store = _RecordingMemoryStore()
    await store.delete_for_thread("chat:t1")
    assert store.calls == [
        ("DELETE FROM doc_chunks WHERE thread_id = %s", ("chat:t1",)),
        ("DELETE FROM session_summaries WHERE thread_id = %s", ("chat:t1",)),
    ]


def test_offsets_codec_round_trip_and_tolerates_garbage() -> None:
    encode, decode = _SqlMemoryStoreBase._encode_offsets, _SqlMemoryStoreBase._decode_offsets
    offsets = ((0, 5), (10, 20))
    assert decode(encode(offsets)) == offsets
    assert encode(()) is None and encode(None) is None
    assert decode(None) is None
    assert decode("not json") is None
    assert decode('{"a": 1}') is None
    assert decode("[[1], [2, 3]]") == ((2, 3),)
