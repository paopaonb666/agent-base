"""java 镜像 parity 项回归锁（第二轮 R1，2026-11-23，账本 parity 系）。

- parity-05：悬挂 ai(tool_calls) 剥除（锁在 test_context_properties.py）；
- parity-11：JSON 请求体无上限——单请求物化 1-2GB 进堆后才轮到字段
  校验（java 侧 security P1 同病），按 Content-Length 预检 413；
- parity-23：list_memories 同时间戳并列无次序键——INSERT OR REPLACE
  重写翻 rowid，检索/分页确定性漂移，memory_id 次序键补齐。
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from tests.test_execution_gaps import _settings  # 复用批 2 的设置工厂


def test_body_size_limit_returns_413() -> None:
    """parity-11：Content-Length 超上限的请求直接 413，不物化进堆。"""
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.entrypoints.server import create_app
    from agent_base.modules.chat.module import ChatModule
    from fakes import ScriptedChatModel

    runtime = AgentRuntime(
        settings=_settings(),
        llm=ScriptedChatModel([AIMessage(content="hi")]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    with TestClient(create_app(runtime=runtime)) as client:
        huge = b'{"message": "' + b"x" * (10 * 1024 * 1024) + b'"}'
        response = client.post(
            "/v1/agents/chat/invoke",
            content=huge,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 413, f"超限请求体未被拒（parity-11）：{response.status_code}"
        # 正常请求不受影响。
        ok = client.post("/v1/agents/chat/invoke", json={"message": "hi"})
        assert ok.status_code == 200, ok.text


async def test_list_memories_tiebreak_is_deterministic(tmp_path: Any) -> None:
    """parity-23：同 updated_at 并列时以 memory_id 决稳——DELETE+重插翻
    rowid 后两次查询返回序一致。"""
    from agent_base_memory.store import SqliteMemoryStore

    store = await SqliteMemoryStore.create(str(tmp_path / "tie.db"))
    try:
        return await _tiebreak_body(store)
    finally:
        # aiosqlite 连接线程是非守护线程：不 aclose 会在会话收尾挂死。
        await store.aclose()


async def _tiebreak_body(store: Any) -> None:
    from agent_base_memory.store.models import MemoryRecord

    base = 1_700_000_000.0
    records = [
        MemoryRecord(
            memory_id=f"m{i}",
            user_id="alice",
            agent_id="chat",
            kind="semantic",
            content=f"记忆{i}",
            salience=0.5,
            updated_at=base,
            created_at=base,
        )
        for i in range(3)
    ]
    for record in records:
        await store.upsert_memory(record)
    first = [r.memory_id for r in await store.list_memories("alice", agent_id=None, limit=10)]
    # DELETE + 重插同一记录：rowid 翻转，无次序键时并列返回序可互换。
    await store._execute("DELETE FROM memories WHERE memory_id = 'm1'", ())
    record_m1 = next(r for r in records if r.memory_id == "m1")
    await store.upsert_memory(record_m1)
    second = [r.memory_id for r in await store.list_memories("alice", agent_id=None, limit=10)]
    assert first == second, f"并列行返回序漂移（parity-23）：{first} vs {second}"
    # 次序键生效：同 updated_at 并列按 memory_id DESC。
    assert first == sorted(first, key=lambda mid: -int(mid[1:])), first
