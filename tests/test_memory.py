"""对话状态装配的测试（阶段 3）：后端 + 恢复。

恢复测试是阶段 3 的验收证据：两个运行时使用同一个 MySQL 库（进程
重启的缩影），在同一个 thread id 下续接同一次对话。跨重启语义是
持久化后端的职责——memory 后端无法表达，故走 integration 标记连真
MySQL（本机无 MySQL 时自动跳过）。
"""

from __future__ import annotations

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime, create_runtime
from agent_base.core.config import Settings
from agent_base.extensions.memory import build_checkpointer, close_checkpointer
from agent_base.modules.chat.module import ChatModule
from fakes import ScriptedChatModel


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


async def test_memory_backend_returns_inmemory_saver() -> None:
    saver = await build_checkpointer(_settings(checkpointer_backend="memory"))
    assert isinstance(saver, InMemorySaver)


async def test_threads_are_isolated() -> None:
    """不同的 thread id 永远不会看到彼此的历史。"""
    runtime = AgentRuntime(
        settings=_settings(),
        llm=ScriptedChatModel([AIMessage(content="a"), AIMessage(content="b")]),
        modules={"chat": ChatModule()},
        checkpointer=InMemorySaver(),
    )
    graph = runtime.graph("chat")
    r1 = await graph.ainvoke(
        {"messages": [HumanMessage(content="one")]}, {"configurable": {"thread_id": "chat:t1"}}
    )
    r2 = await graph.ainvoke(
        {"messages": [HumanMessage(content="two")]}, {"configurable": {"thread_id": "chat:t2"}}
    )
    assert [m.content for m in r1["messages"]] == ["one", "a"]
    assert [m.content for m in r2["messages"]] == ["two", "b"]


def _mysql_env() -> tuple[str, int, str, str]:
    return (
        os.environ.get("MYSQL_HOST", "127.0.0.1"),
        int(os.environ.get("MYSQL_PORT", "3306")),
        os.environ.get("MYSQL_USER", "root"),
        os.environ.get("MYSQL_PASSWORD", ""),
    )


@pytest.mark.integration
async def test_mysql_backend_builds_and_probes() -> None:
    """MySQL 后端装配测试（本机无 MySQL 时自动跳过）。

    连接参数可通过 MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD
    环境变量覆盖，默认 root/空密码连 127.0.0.1:3306。
    """
    pytest.importorskip("aiomysql")
    try:
        from langgraph.checkpoint.mysql.aio import AIOMySQLSaver
    except ImportError:
        pytest.skip("langgraph-checkpoint-mysql[aiomysql] 未安装")

    import aiomysql

    host, port, user, password = _mysql_env()

    try:
        conn = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")

    # DDL 标识符无法参数化：固定库名字面量（无拼接面），残留由 DROP 回收。
    db = "agent_base_checkpointer_test"
    async with conn.cursor() as cur:
        await cur.execute("DROP DATABASE IF EXISTS `agent_base_checkpointer_test`")
        await cur.execute("CREATE DATABASE `agent_base_checkpointer_test` CHARACTER SET utf8mb4")
    conn.close()

    saver = None
    try:
        settings = _settings(
            checkpointer_backend="mysql",
            checkpointer_mysql_host=host,
            checkpointer_mysql_port=port,
            checkpointer_mysql_user=user,
            checkpointer_mysql_password=password,
            checkpointer_mysql_database=db,
        )
        saver = await build_checkpointer(settings)
        assert isinstance(saver, AIOMySQLSaver)
        # setup() 已建表；读取不存在的 thread 应返回 None。
        assert await saver.aget_tuple({"configurable": {"thread_id": "nope"}}) is None
    finally:
        if saver is not None:
            await close_checkpointer(saver)
        cleanup = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
        async with cleanup.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_checkpointer_test`")
        cleanup.close()


@pytest.mark.integration
async def test_thread_state_recovers_across_runtimes_mysql() -> None:
    """阶段 3 验收（原 sqlite 版改写，ADR-016）：重启"进程"，续接对话。

    两个完整 ``create_runtime``（真实组合根：checkpointer + core store +
    filestore 全部 mysql）指向同一个库——历史必须从 checkpointer 回放，
    而不是在内存中携带。
    """
    pytest.importorskip("aiomysql")

    import aiomysql

    host, port, user, password = _mysql_env()
    try:
        conn = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")

    db = "agent_base_recover_test"
    async with conn.cursor() as cur:
        await cur.execute("DROP DATABASE IF EXISTS `agent_base_recover_test`")
        await cur.execute("CREATE DATABASE `agent_base_recover_test` CHARACTER SET utf8mb4")
    conn.close()

    settings = _settings(
        checkpointer_backend="mysql",
        checkpointer_mysql_host=host,
        checkpointer_mysql_port=port,
        checkpointer_mysql_user=user,
        checkpointer_mysql_password=password,
        checkpointer_mysql_database=db,
    )
    try:
        # 进程 1：第 1 轮（"my name is Alice"）。
        runtime1 = await create_runtime(settings)
        runtime1.llm = ScriptedChatModel([AIMessage(content="nice to meet you")])
        graph1 = runtime1.graph("chat")
        await graph1.ainvoke(
            {"messages": [HumanMessage(content="my name is Alice")]},
            {"configurable": {"thread_id": "chat:t1"}},
        )
        await runtime1.close()

        # 进程 2：同一个库、同一个 thread。
        runtime2 = await create_runtime(settings)
        runtime2.llm = ScriptedChatModel([AIMessage(content="I remember Alice")])
        graph2 = runtime2.graph("chat")
        result2 = await graph2.ainvoke(
            {"messages": [HumanMessage(content="what is my name?")]},
            {"configurable": {"thread_id": "chat:t1"}},
        )
        await runtime2.close()

        contents = [m.content for m in result2["messages"]]
        assert contents[:2] == ["my name is Alice", "nice to meet you"]  # 已恢复的历史
        assert contents[2:] == ["what is my name?", "I remember Alice"]  # 新的一轮
    finally:
        cleanup = await aiomysql.connect(
            host=host, port=port, user=user, password=password, autocommit=True
        )
        async with cleanup.cursor() as cur:
            await cur.execute("DROP DATABASE IF EXISTS `agent_base_recover_test`")
        cleanup.close()
