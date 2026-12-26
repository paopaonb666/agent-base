"""基座存储在 MySQL 上的可执行性与口径回归锁（2026-12-25，perf A1 前置修复）。

三处预存缺陷都出在"运行时路径从未被真 MySQL 执行过"：

1. R4-7 把 thread_index / tree_pointers / plan_snapshots 的 ``updated_at``
   改成 ``TIMESTAMP(6)`` 时，默认值没跟着改成 ``CURRENT_TIMESTAMP(6)``。
   MySQL 要求两者精度一致，否则 ``1067 Invalid default value``——而列定义
   校验先于"表是否已存在"的判断，``IF NOT EXISTS`` 挡不住。
2. ``plan_snapshots.cursor`` 在 MySQL 8.0.3+ 是保留字，运行时 DDL 与
   ``save_plan`` / ``get_plan`` 的 DML 都裸写，报 ``1064``（alembic 0009
   全部标识符带反引号，所以先跑迁移的库建表没事——但 ``_ensure_tables``
   照样执行那条 DDL）。
3. MySQL 的 UPDATE 默认回报"实际改动的行数"：同值再收藏一次，
   ``update_node_meta`` 报 False、路由 404"节点不存在"；``set_nodes_deleted``
   的计数偏小。内存 / SQLite 后端都是"匹配即存在"。连接池补
   ``CLIENT.FOUND_ROWS`` 对齐。

前两条合起来：``_ensure_tables`` 在**任何** MySQL 部署（含已跑 alembic 的
库）上的首个查询必炸，invoke 恒 500。R4-7 当时的锁只 grep 了排序键；CI
的 MySQL 集成测试也没覆盖 ``CoreMysqlStore``。

锁的形态：

- 静态锁（无需 MySQL，修复前必红）：全部运行时 MySQL DDL 里带小数精度
  的时间列，默认值精度必须与列一致；连接池源码带 ``FOUND_ROWS``。
- 集成锁（真 MySQL，缺库跳过）：空库上 ``CoreMysqlStore`` 自举成功且三个
  仓储全量往返；``updated_at`` 确为 ``timestamp(6)`` 且微秒不被截断
  （R4-7 的本意）；同值再写的 rowcount 口径与另两个后端一致。
"""

from __future__ import annotations

import os
import re
import time

import pytest

from agent_base.core.config import Settings
from agent_base.core.storage import MessageNode, ThreadIndex
from agent_base.core.storage.ddl import _MYSQL_DDLS as _CORE_MYSQL_DDLS
from agent_base.core.storage.mysql_backend import CoreMysqlStore

# 列名 + TIMESTAMP(n) + 同一列定义的余文（到逗号或行尾）。
_FRACTIONAL_TS = re.compile(r"\b\w+\s+TIMESTAMP\((?P<fsp>\d+)\)(?P<rest>[^,\n]*)", re.IGNORECASE)
_DEFAULT_NOW = re.compile(r"DEFAULT\s+CURRENT_TIMESTAMP(?:\((?P<fsp>\d+)\))?", re.IGNORECASE)


def _runtime_mysql_ddls() -> list[pytest.ParameterSet]:
    """四处运行时 MySQL DDL 单一来源（基座表 / 附件 / 审计 / 记忆表）。"""
    from agent_base.extensions import filestore, toollog
    from agent_base_memory.store import ddl as memory_ddl

    named: list[tuple[str, str]] = [
        (f"core:{i}:{ddl.split('(')[0].split()[-1].strip()}", ddl)
        for i, ddl in enumerate(_CORE_MYSQL_DDLS)
    ]
    named += [("filestore", filestore._MYSQL_DDL), ("toollog", toollog._MYSQL_DDL)]
    named += [(f"memory:{i}", ddl) for i, ddl in enumerate(memory_ddl._MYSQL_DDLS)]
    return [pytest.param(ddl, id=name) for name, ddl in named]


def test_reserved_word_cursor_is_quoted_in_runtime_ddl() -> None:
    """plan_snapshots.cursor 是 MySQL 8.0.3+ 保留字：运行时 DDL 必须反引号（否则 1064）。"""
    plan_ddls = [
        ddl for ddl in _CORE_MYSQL_DDLS if "CREATE TABLE IF NOT EXISTS plan_snapshots" in ddl
    ]
    assert plan_ddls, "找不到 plan_snapshots 的运行时 DDL"
    for ddl in plan_ddls:
        assert "`cursor`" in ddl, "plan_snapshots 的 cursor 列未加反引号"
        assert "  cursor " not in ddl, "plan_snapshots 的 cursor 列有裸写"


@pytest.mark.parametrize("ddl", _runtime_mysql_ddls())
def test_fractional_timestamp_default_matches_column_precision(ddl: str) -> None:
    """``TIMESTAMP(n)`` 的 ``DEFAULT CURRENT_TIMESTAMP`` 必须写成 ``(n)``。"""
    for column in _FRACTIONAL_TS.finditer(ddl):
        default = _DEFAULT_NOW.search(column.group("rest"))
        if default is None:
            continue
        fsp = column.group("fsp")
        assert default.group("fsp") == fsp, (
            f"TIMESTAMP({fsp}) 列的默认值是 "
            f"CURRENT_TIMESTAMP({default.group('fsp') or ''})：MySQL 会报 "
            "1067 Invalid default value（且 IF NOT EXISTS 挡不住）"
        )


def _mysql_env() -> tuple[str, int, str, str]:
    return (
        os.environ.get("MYSQL_HOST", "127.0.0.1"),
        int(os.environ.get("MYSQL_PORT", "3306")),
        os.environ.get("MYSQL_USER", "root"),
        os.environ.get("MYSQL_PASSWORD", ""),
    )


def test_mysql_pool_counts_matched_rows() -> None:
    """UPDATE 的 rowcount 口径：连接池须带 ``CLIENT.FOUND_ROWS``（无需 MySQL 的源码锁）。"""
    import inspect

    source = inspect.getsource(CoreMysqlStore._get_pool)
    assert "FOUND_ROWS" in source, (
        "基座存储连接池未带 CLIENT.FOUND_ROWS：UPDATE 同值再写的 rowcount 为 0，"
        "update_node_meta 会把存在的节点判成不存在"
    )


@pytest.mark.integration
async def test_core_mysql_store_bootstraps_and_round_trips() -> None:
    """空库自举 + 三个仓储全量往返：每条运行时 DDL/DML 都能被真 MySQL 执行（缺库时跳过）。

    修复前的两个失败点都在 ``_ensure_tables``：thread_index 的 ``1067``
    （默认值精度）与 plan_snapshots 的 ``1064``（保留字 ``cursor``）。
    """
    pytest.importorskip("aiomysql")
    import aiomysql

    host, port, user, password = _mysql_env()
    try:
        admin = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")

    # DDL 标识符无法参数化：固定库名字面量（无拼接面），残留由 DROP 回收。
    db = "agent_base_core_ddl_test"
    try:
        async with admin.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_core_ddl_test`")
            await cur.execute("CREATE DATABASE `agent_base_core_ddl_test` CHARACTER SET utf8mb4")
        admin.close()
        admin = None

        store = CoreMysqlStore(
            Settings(
                _env_file=None,
                llm_api_key="sk-test",
                checkpointer_backend="mysql",
                checkpointer_mysql_host=host,
                checkpointer_mysql_port=port,
                checkpointer_mysql_user=user,
                checkpointer_mysql_password=password,
                checkpointer_mysql_database=db,
            )
        )
        try:
            # 会话索引：首个查询即触发 _ensure_tables——修复前这里抛 1067。
            stamp = time.time() + 0.0005
            claimed = await store.claim_thread_index(
                ThreadIndex(
                    thread_id="ddl:t1",
                    user_id="alice",
                    module="chat",
                    created_at=stamp,
                    updated_at=stamp,
                )
            )
            assert claimed.user_id == "alice"
            fetched = await store.get_thread_index("ddl:t1")
            assert fetched is not None
            # 微秒精度往返不截断（R4-7 的本意；TIMESTAMP(0) 旧库会截到秒）。
            assert abs(fetched.updated_at - stamp) < 1e-4, fetched.updated_at - stamp
            assert [t.thread_id for t in await store.list_thread_index("alice")] == ["ddl:t1"]

            # 计划快照：cursor 列（MySQL 8.0.3+ 保留字）的 REPLACE / SELECT——
            # 修复前 1064。
            await store.save_plan(
                thread_id="ddl:t1", module="planner", tasks=[{"id": 1}], cursor=2, replans=1
            )
            plan = await store.get_plan("ddl:t1")
            assert plan == {
                "thread_id": "ddl:t1",
                "module": "planner",
                "tasks": [{"id": 1}],
                "cursor": 2,
                "replans": 1,
            }
            await store.delete_plan("ddl:t1")
            assert await store.get_plan("ddl:t1") is None

            # 消息树：节点行 + 活跃叶子指针。
            await store.append_node(
                MessageNode(node_id="n1", thread_id="ddl:t1", parent_id=None, role="human")
            )
            await store.append_node(
                MessageNode(node_id="n2", thread_id="ddl:t1", parent_id="n1", role="ai")
            )
            assert [n.node_id for n in await store.list_nodes("ddl:t1")] == ["n1", "n2"]
            # UPDATE 的 rowcount 须是"匹配行数"而非"改动行数"：同值再写，
            # 节点仍然存在（修复前 False → 路由 404）、计数不变（修复前 0）。
            assert await store.update_node_meta("ddl:t1", "n2", starred=True) is True
            assert await store.update_node_meta("ddl:t1", "n2", starred=True) is True
            assert await store.update_node_meta("ddl:t1", "nope", starred=True) is False
            assert await store.set_nodes_deleted("ddl:t1", ["n2"], deleted=True) == 1
            assert await store.set_nodes_deleted("ddl:t1", ["n2"], deleted=True) == 1
            await store.set_nodes_deleted("ddl:t1", ["n2"], deleted=False)
            assert await store.set_current_node("ddl:t1", "n2") is True
            assert await store.get_current_node("ddl:t1") == "n2"
            await store.delete_nodes_for_thread("ddl:t1")
            assert await store.get_current_node("ddl:t1") is None

            # 保留期清理的候选枚举（perf B2）：真实时间列上的严格小于、
            # 最久未活跃在前、LIMIT 封顶。
            ancient = time.time() - 200 * 86400
            for tid, owner, ts in (
                ("ddl:t0", "alice", ancient),
                ("ddl:t2", "bob", ancient + 100 * 86400),  # 100 天前：介于两者之间
            ):
                await store.claim_thread_index(
                    ThreadIndex(
                        thread_id=tid, user_id=owner, module="chat", created_at=ts, updated_at=ts
                    )
                )
            cutoff = time.time() - 30 * 86400
            assert await store.list_idle_threads(cutoff, 10) == ["ddl:t0", "ddl:t2"]
            assert await store.list_idle_threads(cutoff, 1) == ["ddl:t0"]
            assert await store.list_idle_threads(ancient - 1.0, 10) == []  # 没有更早的

            pool = await store._get_pool()
            async with pool.acquire() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT COLUMN_TYPE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = %s"
                    " AND TABLE_NAME = 'thread_index' AND COLUMN_NAME = 'updated_at'",
                    (db,),
                )
                row = await cur.fetchone()
                assert row is not None and row[0] == "timestamp(6)", row
        finally:
            await store.aclose()
    finally:
        if admin is None:
            admin = await aiomysql.connect(
                host=host, port=port, user=user, password=password, autocommit=True
            )
        async with admin.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_core_ddl_test`")
        admin.close()
