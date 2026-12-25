"""消息树缺陷猎捕回归锁（批次 1，2026-11-22，账本 T1-T4）。

四条全部来自全新上下文对抗审查的实测验证后转正：

- T1 ``build_path`` 断链抛 KeyError 而非文档承诺的 TreeError——全部
  ``except TreeError`` 防御（jump/历史/树回写）失效，KeyError 穿透成 500；
- T2 restore 允许恢复父链仍在删除状态的内层节点 → "半活树"：
  jump/历史/后续 invoke 全部 500，且 invoke 每次重试再留一个孤儿节点；
- T3 ``claim_thread_index`` 防御回退把调用方 entry 冒充权威行——并发删除
  窗口里属主校验被穿透，已删线程被写入孤儿行；
- T4 ``tree_write_lock`` Redis 路径 TTL 到期无续租——临界区超过 60s 后
  互斥失效（遗留迁移逐条 INSERT / 慢盘物化可拖到超时）。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.storage import CoreMemoryStore
from agent_base.core.storage import tree as tree_mod
from agent_base.core.storage.models import MessageNode, ThreadIndex
from agent_base.entrypoints.server import create_app
from agent_base.modules.chat.module import ChatModule
from fakes import FakeRedisService, ScriptedChatModel

ALICE = {"X-User-Id": "alice"}


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _node(node_id: str, parent_id: str | None, seq: int, role: str = "human") -> MessageNode:
    return MessageNode(node_id=node_id, thread_id="t", parent_id=parent_id, role=role, seq=seq)


def _frames(raw: str) -> list[dict[str, Any]]:
    return [
        {
            "event": block.split("\n")[0].removeprefix("event: "),
            **json.loads(block.split("\n")[1].removeprefix("data: ")),
        }
        for block in raw.strip().split("\n\n")
    ]


def _invoke(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    response = client.post("/v1/agents/chat/invoke", json=body, headers=ALICE)
    assert response.status_code == 200, response.text
    return next(event for event in _frames(response.text) if event["event"] == "done")


def _tree_runtime(replies: list[AIMessage]) -> AgentRuntime:
    return AgentRuntime(
        settings=_settings(),
        llm=ScriptedChatModel(replies),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
        thread_index=CoreMemoryStore(),
    )


# ─────────────────────────── T1：build_path 断链契约 ───────────────────────────


def test_build_path_broken_chain_raises_tree_error() -> None:
    """T1：父链断裂必须抛 TreeError（docstring 契约），不能 KeyError。"""
    nodes = [_node("root", None, 0), _node("child", "ghost", 1)]
    with pytest.raises(tree_mod.TreeError):
        tree_mod.build_path(nodes, "child")


def test_build_path_missing_leaf_raises_tree_error() -> None:
    """叶子不在节点集合同样 TreeError（既有行为，防回退）。"""
    with pytest.raises(tree_mod.TreeError):
        tree_mod.build_path([_node("root", None, 0)], "ghost")


def test_subtree_ids_cycle_terminates() -> None:
    """T1 附带：subtree_ids 遇环必须终止（直接改库可达的环不得挂死）。"""
    a = _node("a", "b", 0)
    b = _node("b", "a", 1)
    box: dict[str, Any] = {}

    def _run() -> None:
        box["ids"] = tree_mod.subtree_ids([a, b], "a")

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "subtree_ids 在环上死循环"
    assert "a" in box.get("ids", set())


# ─────────────────────────── T2：半活树 ───────────────────────────


def test_restore_half_alive_tree_allows_jump_and_history() -> None:
    """T2：restore 必须连带恢复父链上仍在删除状态的祖先。

    修复前：恢复内层节点留下"父已删、子存活"的半活树——jump 到该节点
    500（build_path KeyError）、GET 历史同样 500、后续 invoke 500 且每次
    重试再留一个孤儿 human 节点。
    """
    runtime = _tree_runtime([AIMessage(content="答一"), AIMessage(content="答二")])
    with TestClient(create_app(runtime=runtime)) as client:
        done = _invoke(client, {"message": "第一问"})
        thread_id = done["thread_id"]
        tree = client.get(f"/v1/agents/chat/threads/{thread_id}/tree", headers=ALICE).json()
        human = next(n for n in tree["nodes"] if n["role"] == "human")
        _invoke(
            client,
            {"message": "第二问", "thread_id": thread_id, "parent_node_id": human["node_id"]},
        )
        tree2 = client.get(f"/v1/agents/chat/threads/{thread_id}/tree", headers=ALICE).json()
        branch_human = next(
            n for n in tree2["nodes"] if n["role"] == "human" and n["parent_id"] == human["node_id"]
        )
        branch_ai = next(
            n
            for n in tree2["nodes"]
            if n["role"] == "assistant" and n["parent_id"] == branch_human["node_id"]
        )
        # 级联删除分支 human（连其 AI 后代）→ 指针回退。
        deleted = client.delete(
            f"/v1/agents/chat/threads/{thread_id}/nodes/{branch_human['node_id']}?cascade=true",
            headers=ALICE,
        )
        assert deleted.status_code == 200, deleted.text
        # 只恢复内层 AI（其父仍在删除状态）——前端对已删除分组的每个节点
        # 都提供恢复入口，这是合法操作序列。
        restored = client.post(
            f"/v1/agents/chat/threads/{thread_id}/nodes/{branch_ai['node_id']}/restore",
            headers=ALICE,
        )
        assert restored.status_code == 200, restored.text
        # jump 到恢复的节点：修复后父链完整（branch_human 已随链恢复）。
        jumped = client.post(
            f"/v1/agents/chat/threads/{thread_id}/jump",
            json={"node_id": branch_ai["node_id"]},
            headers=ALICE,
        )
        assert jumped.status_code == 200, f"半活树 jump 失败：{jumped.status_code} {jumped.text}"
        history = client.get(f"/v1/agents/chat/threads/{thread_id}", headers=ALICE)
        assert history.status_code == 200, f"半活树历史读取失败：{history.status_code}"


# ─────────────────────────── T3：claim 并发删除窗口 ───────────────────────────


def _mysql_env() -> tuple[str, int, str, str]:
    import os

    return (
        os.environ.get("MYSQL_HOST", "127.0.0.1"),
        int(os.environ.get("MYSQL_PORT", "3306")),
        os.environ.get("MYSQL_USER", "root"),
        os.environ.get("MYSQL_PASSWORD", ""),
    )


async def _mysql_core_store(db: str) -> Any:
    import aiomysql

    from agent_base.core.config import Settings
    from agent_base.core.storage import CoreMysqlStore

    host, port, user, password = _mysql_env()
    conn = await aiomysql.connect(
        host=host, port=port, user=user, password=password, autocommit=True
    )
    try:
        async with conn.cursor() as cur:
            await cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
            await cur.execute(f"CREATE DATABASE `{db}` CHARACTER SET utf8mb4")
    finally:
        conn.close()
    return CoreMysqlStore(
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


@pytest.mark.integration
async def test_claim_retries_when_row_vanishes_mid_claim() -> None:
    """T3：认领的 SELECT 读空（并发删除落进 INSERT 与 SELECT 之间）时重试。

    修复前：防御性回退返回调用方 entry 冒充权威行——重试后行应真实在库。
    （原 sqlite 版改写为 MySQL integration，ADR-016。）
    """
    pytest.importorskip("aiomysql")
    try:
        store = await _mysql_core_store("agent_base_tree_t3a_test")
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")
    try:
        entry = ThreadIndex(
            thread_id="chat:t1",
            user_id="alice",
            module="chat",
            title="标题",
            created_at=time.time(),
            updated_at=time.time(),
        )
        original = store._fetch_all
        calls = {"selects": 0}

        async def flaky(sql: str, params: Any) -> list[Any]:
            if "FROM thread_index" in sql:
                calls["selects"] += 1
                if calls["selects"] == 1:
                    # 模拟并发 DELETE /threads 落在 claim 的 INSERT 与 SELECT 之间。
                    await original("DELETE FROM thread_index WHERE thread_id = ?", ("chat:t1",))
                    return []
                return await original(sql, params)
            return await original(sql, params)

        store._fetch_all = flaky  # type: ignore[method-assign]
        claimed = await store.claim_thread_index(entry)
        assert claimed.user_id == "alice"
        # 修复后重试的 INSERT 真实生效：行在库（修复前回退 entry，行已不在）。
        assert await store.get_thread_index("chat:t1") is not None
    finally:
        await store.aclose()
        cleanup = await _mysql_admin()
        try:
            await cleanup_drop(cleanup, "agent_base_tree_t3a_test")
        finally:
            cleanup.close()


@pytest.mark.integration
async def test_claim_raises_when_row_repeatedly_vanishes() -> None:
    """T3：重试后仍读空必须报错，不得静默返回调用方 entry。"""
    pytest.importorskip("aiomysql")
    try:
        store = await _mysql_core_store("agent_base_tree_t3b_test")
    except Exception as exc:
        pytest.skip(f"MySQL 不可用：{exc}")
    try:
        entry = ThreadIndex(
            thread_id="chat:t2",
            user_id="alice",
            module="chat",
            title="标题",
            created_at=time.time(),
            updated_at=time.time(),
        )
        original = store._fetch_all

        async def flaky(sql: str, params: Any) -> list[Any]:
            if "FROM thread_index" in sql:
                await original("DELETE FROM thread_index WHERE thread_id = ?", ("chat:t2",))
                return []
            return await original(sql, params)

        store._fetch_all = flaky  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await store.claim_thread_index(entry)
    finally:
        await store.aclose()
        cleanup = await _mysql_admin()
        try:
            await cleanup_drop(cleanup, "agent_base_tree_t3b_test")
        finally:
            cleanup.close()


async def _mysql_admin() -> Any:
    import aiomysql

    host, port, user, password = _mysql_env()
    return await aiomysql.connect(
        host=host, port=port, user=user, password=password, autocommit=True
    )


async def cleanup_drop(conn: Any, db: str) -> None:
    async with conn.cursor() as cur:
        await cur.execute(f"DROP DATABASE IF EXISTS `{db}`")


# ─────────────────────────── T4：树锁续租 ───────────────────────────


async def test_tree_write_lock_renews_ttl() -> None:
    """T4：临界区超过 TTL 时续租保住互斥（遗留迁移/慢盘物化的真实形态）。

    修复前：锁 60s 过期无续租——第二个写方在第一个写方仍在临界区时进入
    （seq 竞态、半迁移树）。
    """
    now = [100.0]
    fake = FakeRedisService(clock=lambda: now[0])

    async def scenario() -> None:
        cm = tree_mod.tree_write_lock(fake, "chat:t4", renew_interval=0.01)
        await cm.__aenter__()
        # w1 在临界区内；模拟 70s 时间流逝（分步推进，让续租任务有机会
        # 在真实时钟上 tick——与生产同钟面：续租间隔与 TTL 同源）。
        for _ in range(35):
            now[0] += 2  # 每步 2s，共 70s
            await asyncio.sleep(0.01)
        # w2 直接探测锁键：修复后 w1 的续租把过期推到 now+60，set_nx 必败。
        stolen = await fake.set_nx("lock:tree:chat:t4", "w2", ttl_seconds=60)
        assert not stolen, "w1 仍在临界区，锁却被 w2 抢走（TTL 到期无续租）"
        await cm.__aexit__(None, None, None)
        # w1 退出释放后 w2 可获取。
        acquired = await fake.set_nx("lock:tree:chat:t4", "w2", ttl_seconds=60)
        assert acquired, "w1 释放后锁应可被获取"

    await scenario()
