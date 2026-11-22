"""第二轮猎捕回归锁（2026-11-23，R1-R5：parity/R4 存储专项/R5 探针）。

覆盖：URL 归一大小写、AGENT_MODULES 重复契约、profile id 超长折叠、
list_thread_index/memory 后端决稳、knowledge file_id 下推、alembic 0006
幂等守卫、无主文件读面收敛、pre-1970 时间戳兜底、遗留 plan 接口摘除。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent_base.core.config import Settings


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


# ── R5 探针：URL 归一大小写 ───────────────────────────────────────────


def test_normalize_url_lowercases_scheme_and_host() -> None:
    """URL 主机大小写不敏感——两种书写必须归成同键（抓取缓存/聚合去重）。"""
    from agent_base.modules.miner.nodes_discover import _normalize_url

    assert _normalize_url("HTTPS://A.Com/X") == _normalize_url("https://a.com/X")
    # 路径大小写保留（可能敏感）；hash 路由语义不变。
    assert _normalize_url("https://a.com/X") == "https://a.com/X"
    # 归一键是稳定键不是恒等映射：尾斜杠折叠 + hash 路由保留（不同路由
    # 键不同、同路由形态一致即可）。
    assert _normalize_url("https://a.com/#/2018") != _normalize_url("https://a.com/#/2019")
    assert _normalize_url("https://a.com/#/2018") == _normalize_url("https://a.com#/2018")


# ── R5 探针：AGENT_MODULES 重复契约 ───────────────────────────────────


def test_agent_modules_duplicates_rejected() -> None:
    """.env.example 契约："未知名字或重复会导致启动失败"——重复此前静默接受。"""
    with pytest.raises(ValueError, match="duplicates"):
        _settings(agent_modules=["chat", "chat"])
    s = _settings(agent_modules=["chat", "writer"])
    assert s.agent_modules == ["chat", "writer"]


# ── R4-3：profile id 超长折叠 ─────────────────────────────────────────


def test_profile_memory_id_folds_long_user_ids() -> None:
    """user_id 33+ 字符时拼接形态 72 字符超 VARCHAR(40)——折叠且确定性。"""
    from agent_base_memory.store.models import profile_memory_id

    long_id = "u" * 64
    folded = profile_memory_id(long_id)
    assert len(folded) <= 40, f"折叠后仍超长：{len(folded)}"
    assert profile_memory_id(long_id) == folded, "折叠非确定性"
    assert profile_memory_id("alice") == "profile:alice", "短 id 保持可读形态"


# ── R4-6：pre-1970 时间戳兜底 ─────────────────────────────────────────


def test_from_sql_ts_survives_pre_epoch_values() -> None:
    """Windows 上 pre-1970 的 timestamp() 抛 OSError 22——兜底不得被穿透。"""
    from agent_base.core.storage.sqlite_backend import CoreSqliteStore

    _Base = CoreSqliteStore

    import types

    guard = _Base.__dict__["_from_sql_ts"]
    probe = types.SimpleNamespace()
    try:
        guard(probe, "1969-12-31 23:59:59.000000")
    except OSError:
        pytest.fail("pre-1970 时间戳穿透兜底（R4-6）")
    except (TypeError, ValueError):
        pytest.fail("应走兜底而非裸解析错误（R4-6）")


# ── R4-7/R4-5：决稳锁 ─────────────────────────────────────────────────


def test_list_thread_index_has_tiebreak() -> None:
    """R4-7：同秒并列按 thread_id 次序键（跨请求顺序不翻转）。"""
    import inspect

    from agent_base.core.storage import sql_base as core_sql

    source = inspect.getsource(core_sql._CoreSqlStoreBase.list_thread_index)
    assert "thread_id DESC" in source, "list_thread_index 无决稳次序键（R4-7）"


def test_memory_backend_sort_matches_sql_tiebreak() -> None:
    """R4-5：内存后端 list_memories 与 SQL 后端同一决稳口径。"""
    import inspect

    from agent_base_memory.store import memory_backend

    source = inspect.getsource(memory_backend.MemoryMemoryStore.list_memories)
    assert "memory_id" in source, "内存后端排序无决稳键（R4-5）"


# ── R4-4：knowledge file_id 下推 ──────────────────────────────────────


async def test_knowledge_file_id_pushdown_finds_out_of_topk_chunk(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """目标文件的最佳分块排在全体 top-k 之外时仍能命中（下推候选层）。"""
    from agent_base_memory.service import MemoryService
    from agent_base_memory.store import MemoryMemoryStore
    from fakes import HashEmbedding

    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    # 文件 A：5 个强匹配分块；文件 B：1 个强匹配分块——默认 top_k=3 时
    # B 的分块被挤出（旧行为），下推后 file_id=B 可命中。
    for ordinal in range(5):
        await service.ingest_document(
            file_id=f"fa{ordinal}",
            user_id="alice",
            agent_id="chat",
            text="保险等待期九十天，出险不予赔付。" * 3,
        )
    await service.ingest_document(
        file_id="fb1",
        user_id="alice",
        agent_id="chat",
        text="保险等待期九十天，出险不予赔付。",
    )
    hits = await service.search_knowledge(
        user_id="alice", agent_id="chat", query="保险等待期", top_k=3, file_id="fb1"
    )
    assert hits and all(item.chunk.file_id == "fb1" for item in hits), (
        "file_id 下推后仍未命中（R4-4）"
    )


# ── R4-1：alembic 0006 幂等守卫 ───────────────────────────────────────


def test_alembic_0006_has_idempotency_guard() -> None:
    """runtime-first 建表即含 user_id——迁移必须判存再改（升级路径不炸）。"""
    from pathlib import Path

    source = Path("alembic/versions/0006_uploaded_files_user_id.py").read_text(encoding="utf-8")
    assert "get_columns" in source, "0006 无幂等守卫（R4-1：升级路径必炸）"


# ── R4-10：无主遗留文件读面收敛 ───────────────────────────────────────


def test_unowned_file_reads_404_but_revoke_allowed(tmp_path: Any) -> None:
    """无主行（user_id=''）的声明语义只覆盖撤销——读面必须 404。"""

    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.entrypoints.server import create_app
    from agent_base.extensions.filestore import MemoryUploadedFileStore
    from agent_base.modules.chat.module import ChatModule
    from fakes import ScriptedChatModel

    store = MemoryUploadedFileStore()

    async def _seed() -> None:
        from agent_base.extensions.filestore import UploadedFileInfo

        await store.save(
            UploadedFileInfo(
                file_id="legacy01",
                filename="legacy.txt",
                format="txt",
                extracted_text="遗留正文",
                content=b"legacy-bytes",
                user_id="",
                thread_id="",
            )
        )

    asyncio.run(_seed())
    runtime = AgentRuntime(
        settings=_settings(),
        llm=ScriptedChatModel([AIMessage(content="ok")]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
        file_store=store,
    )
    alice = {"X-User-Id": "alice"}
    with TestClient(create_app(runtime=runtime)) as client:
        preview = client.get("/v1/agents/chat/files/legacy01/preview", headers=alice)
        assert preview.status_code == 404, f"无主文件读面放行（R4-10）：{preview.status_code}"
        raw = client.get("/v1/agents/chat/files/legacy01/raw", headers=alice)
        assert raw.status_code == 404, "无主文件字节下载放行（R4-10）"
        # 撤销端点保持声明语义：任意已验身份用户可撤销遗留无主行。
        revoke = client.delete("/v1/agents/chat/files/legacy01", headers=alice)
        assert revoke.status_code == 200, f"无主文件撤销被拒（声明语义回归）：{revoke.text}"


# ── R4-8：memory 包 store 无遗留 plan 接口 ────────────────────────────


def test_memory_store_has_no_orphan_plan_methods() -> None:
    """plan_snapshots 归 core 所有——记忆包 SQL 基类不得再暴露三方法。"""
    import inspect

    from agent_base_memory.store import sql_base as mem_sql

    source = inspect.getsource(mem_sql)
    assert "def save_plan" not in source, "记忆包仍暴露 plan 遗留接口（R4-8）"


def test_structured_extractor_survives_braced_trailer() -> None:
    """P04（终审同款复发回归锁）：JSON 后带含花括号尾注不得整轮解析失败。"""
    from agent_base.modules.miner.structured import _extract_json_object

    raw = '{"name": "张三"}（格式为 {批次: 查询}）'
    parsed = _extract_json_object(raw)
    assert parsed == {"name": "张三"}, f"贪婪提取吞尾注（P04）：{parsed}"


def test_search_relevance_single_char_query() -> None:
    """P10：单字中文查询产生词项，相关性排序不退化恒 0。"""
    from agent_base.tools.search.pipeline import SearchResult, _query_terms, score_relevance

    assert _query_terms("稻") == ["稻"]
    unrelated = SearchResult(
        position=1, title="无关新闻", snippet="", url="https://a", engine="test"
    )
    relevant = SearchResult(
        position=2, title="水稻论坛", snippet="水稻种植", url="https://b", engine="test"
    )
    assert score_relevance(relevant, "稻") > score_relevance(unrelated, "稻"), (
        "单字查询排序退化（P10）"
    )
