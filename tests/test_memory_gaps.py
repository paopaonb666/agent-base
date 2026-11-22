"""记忆包缺陷猎捕回归锁（批次 3，2026-11-23，账本 W1-W10）。

十条全部来自全新上下文对抗审查的实测验证后转正（审查脚本是 RED 证据）：

- W1 首建摘要只转写尾部窗口却记 covered=全量，中段消息永久缺席摘要；
- W2 embedder 运行时故障（返回 None）不放宽门槛，相关记忆被拒杀；
- W4 回退致 covered > 当前长度 → 摘要停摆、过时摘要持续注入；
- W5 多候选 + 单对象旧格式 → 除候选 0 外全部静默丢弃；
- W6 批量整合检索先于落库，同轮相近候选双 ADD 成重复记忆；
- W7 精排降级当轮不回补宽门槛；
- W8 重摄取 embed 失败静默落无向量分块（旧分块已删）；
- W9 单字中文查询与二元组 token 零交集，关键词路径 100% 失配；
- W10 salience=NaN 落库，该记忆永久缺席召回。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_base.core.config import Settings
from agent_base_memory.service import MemoryService
from agent_base_memory.store import MemoryMemoryStore
from fakes import HashEmbedding, ScriptedChatModel


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


class _BrokenEmbedder(HashEmbedding):
    """类型上不是 NullEmbedding、运行时恒故障的 embedder（W2 形态）。"""

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None


class _FailingReranker:
    """非 Null 类型、运行时降级的精排（W7 形态）。"""

    async def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        return None


def _service(
    llm: Any = None, *, embedder: Any = None, settings: Settings | None = None
) -> MemoryService:
    return MemoryService(
        store=MemoryMemoryStore(),
        embedder=embedder if embedder is not None else HashEmbedding(),
        settings=settings or _settings(),
        llm=llm,
    )


# ── W1/W4：摘要切片口径 ───────────────────────────────────────────────


def _summary_service() -> tuple[MemoryService, ScriptedChatModel]:
    model = ScriptedChatModel([AIMessage(content="摘要") for _ in range(5)])
    service = _service(llm=model)
    return service, model


async def test_first_summary_transcribes_full_history() -> None:
    """W1：无 prior 首建摘要必须全量转写，covered 与内容一致。"""
    service, model = _summary_service()
    msgs = [HumanMessage(content=f"消息{i}关于话题{i}") for i in range(30)]
    ok = await service.pipeline.update_summary(
        user_id="alice",
        agent_id="chat",
        thread_id="t1",
        transcript="（调用方只给了尾部窗口的转写）",
        messages=msgs,
    )
    assert ok
    # LLM 收到的转写必须覆盖第一条消息（修复前只有尾部 24 条）。
    first_input = str(model.received[0])
    assert "消息0" in first_input, "首建摘要丢了中段消息（W1）"
    summary = await service.store.get_summary("alice", "t1")
    assert summary is not None
    assert summary.covered_message_count == 30


async def test_summary_rebaselines_after_rewind() -> None:
    """W4：covered(12) > 当前长度(7) 时重置基线全量重摘，不再停摆。"""
    service, model = _summary_service()
    # 先建 covered=12 的摘要。
    ok = await service.pipeline.update_summary(
        user_id="alice",
        agent_id="chat",
        thread_id="t2",
        transcript="",
        messages=[HumanMessage(content=f"旧消息{i}") for i in range(12)],
    )
    assert ok
    # 线程回退到 7 条（内容已变）。
    new_msgs = [HumanMessage(content=f"新消息{i}") for i in range(7)]
    ok2 = await service.pipeline.update_summary(
        user_id="alice",
        agent_id="chat",
        thread_id="t2",
        transcript="",
        messages=new_msgs,
    )
    assert ok2, "回退后摘要停摆（W4：增量恒 0 < 门槛）"
    summary = await service.store.get_summary("alice", "t2")
    assert summary is not None and summary.covered_message_count == 7
    # 重摘的 prior 必须是"（空）"（旧摘要描述的是被重写的段落）。
    assert "（空）" in str(model.received[-1]), "漂移后未丢弃过时摘要文本"


# ── W2：运行时故障 embedder 放宽门槛 ──────────────────────────────────


async def test_runtime_broken_embedder_relaxes_min_score() -> None:
    """W2：embed 返回 None（端点故障）时按降级路径放宽门槛。"""
    service = _service(embedder=HashEmbedding())
    await service.add_memory(user_id="alice", agent_id="chat", content="用户喜欢喝茶")
    # 与正常服务共享 store：只换 embedder（隔离运行时故障变量）。
    broken = MemoryService(store=service.store, embedder=_BrokenEmbedder(), settings=_settings())
    hits = await broken.search(user_id="alice", agent_id="chat", query="用户喜欢喝茶")
    assert hits, "运行时故障 embedder 的相关记忆被全额门槛拒杀（W2）"


# ── W7：精排降级回补门槛 ──────────────────────────────────────────────


async def test_rerank_degradation_compensates_min_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W7（终审-2 重写）：精排降级当轮回补门槛（撤销精排减半——回补线
    = min_score × 2）。monkeypatch recall_memories 给出受控分数（0.4/0.6，
    回补线 0.5），避免靠构造真实混合分落区间。"""
    import agent_base_memory.service as service_module
    from agent_base_memory.retrieval import ScoredMemory

    service = _service()
    record = await service.add_memory(user_id="alice", agent_id="chat", content="用户喜欢喝茶")

    async def _controlled_recall(*args: Any, **kwargs: Any) -> list[ScoredMemory]:
        # 模拟 recall 阶段输出的两条候选：宽门槛 0.125 下双双通过；回补
        # 线 = min_score × 2 = 0.5（撤销精排减半）——0.4 被滤，0.6 保留。
        return [
            ScoredMemory(record=record, score=0.4, components={"keyword": 0.5}),
            ScoredMemory(record=record, score=0.6, components={"keyword": 0.7}),
        ]

    monkeypatch.setattr(service_module, "recall_memories", _controlled_recall)
    failing = MemoryService(
        store=service.store,
        embedder=HashEmbedding(),
        settings=_settings(),
        reranker=_FailingReranker(),
    )
    hits = await failing.search(user_id="alice", agent_id="chat", query="无关查询占位词")
    scores = [item.score for item in hits]
    assert scores == [pytest.approx(0.6)], (
        f"精排降级当轮未回补门槛（W7）：0.4 弱相关候选被放行 → {scores}"
    )


# ── W5/W6：批量整合 ──────────────────────────────────────────────────


async def test_consolidate_multi_candidate_single_object_falls_back() -> None:
    """W5：多候选 + 单对象旧格式必须走逐候选回退，不得静默丢候选。"""
    service, model = _summary_service()
    pipeline = service.pipeline
    assert pipeline is not None
    from agent_base_memory.pipeline import Candidate

    candidates = [
        Candidate(content="用户在开发记忆系统", kind="semantic"),
        Candidate(content="用户正在开发一个记忆系统", kind="semantic"),
    ]
    called: list[int] = []

    async def _fallback(cands: Any, **kwargs: Any) -> list[tuple[Any, str]]:
        called.append(len(cands))
        return [(c, "ADD") for c in cands]

    pipeline._consolidate_one_by_one = _fallback  # type: ignore[method-assign]
    # 单对象输出（无 index）+ 2 候选 → 按承诺回退。
    model._queue = [AIMessage(content='{"op": "ADD", "content": "用户在开发记忆系统"}')]
    results = await pipeline.consolidate_batch(
        candidates, user_id="alice", agent_id="chat", thread_id="t3"
    )
    assert called == [2], f"多候选单对象未走逐候选回退（W5）：{called}"
    assert len(results) == 2


async def test_consolidate_adds_deduped_against_fresh_store() -> None:
    """W6：ADD 落库前按当前库面重查——相近候选不再双双入库。"""
    service, model = _summary_service()
    pipeline = service.pipeline
    assert pipeline is not None
    from agent_base_memory.pipeline import Candidate

    candidates = [
        Candidate(content="用户在开发记忆系统", kind="semantic"),
        Candidate(content="用户正在开发一个记忆系统", kind="semantic"),
    ]
    # 裁决：两条都 ADD。
    model._queue = [AIMessage(content='[{"index": 0, "op": "ADD"}, {"index": 1, "op": "ADD"}]')]
    await pipeline.consolidate_batch(candidates, user_id="alice", agent_id="chat", thread_id="t4")
    memories = await service.store.list_memories("alice", agent_id="chat", limit=100)
    assert len(memories) == 1, f"同轮相近候选双双落库（W6）：{[m.content for m in memories]}"


# ── W8：重摄取 embed 失败保留旧分块 ───────────────────────────────────


async def test_reingest_with_broken_embedder_preserves_chunks() -> None:
    """W8：embed 失败中止重摄取——旧分块保留，不静默降级。"""
    service = _service()
    await service.ingest_document(
        file_id="f1",
        user_id="alice",
        agent_id="chat",
        thread_id="t",
        text="这是一段足够长的文档内容，" * 20,
    )
    before = await service.store.list_chunks("alice", file_id="f1")
    assert before
    broken = _service(embedder=_BrokenEmbedder())
    result = await broken.ingest_document(
        file_id="f1",
        user_id="alice",
        agent_id="chat",
        thread_id="t",
        text="换一次摄取的内容，" * 20,
    )
    assert result == 0, "embed 失败的重摄取不应落库（W8）"
    after = await service.store.list_chunks("alice", file_id="f1")
    assert len(after) == len(before), "旧分块被删（W8：静默降级）"
    assert all(c.embedding is not None for c in after), "分块向量被清掉（W8）"


# ── W9：单字 CJK 查询可召回 ───────────────────────────────────────────


async def test_single_char_cjk_query_recall_via_bypass() -> None:
    """W9：单字中文查询经子串旁路可召回（doc 侧不发单字 token——首版
    过修让高频字摧毁 BM25 噪音甄别，实测回退改为 BM25 恒零旁路）。"""
    from agent_base_memory.embeddings import NullEmbedding

    service = _service(embedder=NullEmbedding())
    await service.add_memory(user_id="alice", agent_id="chat", content="用户喜欢喝茶")
    hits = await service.search(user_id="alice", agent_id="chat", query="茶")
    assert hits, "单字中文查询零召回（W9）"
    # 旁路不得污染常规噪音过滤：无关查询仍空手。
    noise = await service.search(user_id="alice", agent_id="chat", query="量子")
    assert noise == [], "单字旁路被滥用为噪音通道（W9 修正的守护）"


# ── W10：salience NaN 兜底 ────────────────────────────────────────────


async def test_extract_clamps_nan_salience() -> None:
    """W10：NaN salience 必须兜底 0.5，不得落库毒化检索。"""
    service, model = _summary_service()
    pipeline = service.pipeline
    assert pipeline is not None
    model._queue = [
        AIMessage(content='[{"content": "用户偏好简洁回答", "kind": "semantic", "salience": NaN}]')
    ]
    candidates = await pipeline.extract_candidates("用户偏好简洁回答")
    assert candidates and candidates[0].salience == candidates[0].salience, (
        "NaN salience 未被兜底（W10）"
    )
    assert 0.0 <= candidates[0].salience <= 1.0
