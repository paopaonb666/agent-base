"""记忆服务门面（M6b 起）：入口层与模块只跟它说话。

P0-2 拆分后的形态：门面持有四个子域服务并委托——

- **记忆 CRUD + 检索**（本文件）——写路径（``add_memory`` /
  ``update_memory``）内容落库前尽力向量化；读路径（``search``）走
  混合检索（retrieval.py）；
- **知识库**（``knowledge.py``）——文档分块摄取 / 混合检索 / 撤销；
- **画像**（``profile.py``）——结构化用户画像的读写；
- **失败安全写入**（``audit.py``）——操作审计与版本史的旁路写入。

M6c 的形成管线编排（``capture_turn``）与 M6d 的上下文组装
（``compose_context``）见 orchestrator.py（P0-2 拆分）。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from agent_base.extensions.metrics import MEMORY_METRICS
from agent_base_memory.audit import MemoryAudit, record_version_safe
from agent_base_memory.embeddings import EmbeddingClient, NullEmbedding, build_embedding_client
from agent_base_memory.knowledge import KnowledgeService
from agent_base_memory.orchestrator import (
    CaptureLockRegistry,
    CaptureLocks,
    ContextSnapshotCache,
    MemoryOrchestrator,
    SnapshotCache,
)
from agent_base_memory.pipeline import MemoryPipeline
from agent_base_memory.profile import ProfileService
from agent_base_memory.rerank import NullReranker, Reranker, build_reranker
from agent_base_memory.retrieval import (
    ScoredChunk,
    ScoredMemory,
    recall_memories,
    weights_from_settings,
)
from agent_base_memory.store import (
    KNOWN_MEMORY_KINDS,
    KNOWN_MEMORY_STATUSES,
    MemoryRecord,
    MemoryStore,
    MemoryStoreError,
    MemoryVersion,
    build_memory_store,
    encode_embedding,
    new_memory_id,
)
from agent_base_memory.textkit import (  # noqa: F401  # re-export（历史 API 路径）
    ChunkSpan,
    _join_spans,
    _trim_profile_to_chars,
    chunk_text,
)

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# /health 探针结果缓存（WP4 条目 105）：LB 高频轮询下避免每次打存储/embedding。
HEALTH_PROBE_TTL_SECONDS = 5.0


class MemoryService:
    """记忆系统门面：一个实例服务整个运行时（三种后端一致）。"""

    def __init__(
        self,
        store: MemoryStore,
        embedder: EmbeddingClient,
        settings: Settings,
        llm: Any | None = None,
        fast_llm: Any | None = None,
        reranker: Reranker | None = None,
        locks: CaptureLocks | None = None,
        snapshots: SnapshotCache | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self._settings = settings
        self._health_probe_cache: tuple[float, str] | None = None
        self._search_cache_version = 0
        self._llm = llm
        # 检索精排（ADR-004）：默认按 settings 装配（未启用 → NullReranker）；
        # 参数注入供测试与自定义实现替换。
        self._reranker: Reranker = reranker if reranker is not None else build_reranker(settings)
        # 失败安全旁路写入（审计 + 版本史）。
        self._audit = MemoryAudit(store)
        # 子域服务（P0-2）：门面公开方法签名不变，内部委托。
        self.knowledge = KnowledgeService(
            store, embedder, settings.memory, self._audit, reranker=self._reranker
        )
        self.profile = ProfileService(store, settings.memory)
        # 形成管线（M6c）：仅在拿到对话模型时可用；测试与禁用场景下为 None。
        # fast_llm 是快档侧（组合根装配的限流回退包装），管线内部分派。
        self.pipeline: MemoryPipeline | None = (
            MemoryPipeline(llm, settings, self, fast_llm=fast_llm) if llm is not None else None
        )
        # 编排层（P0-2）：捕获锁与注入快照缓存从对象实例迁出为独立组件。
        # 默认进程内实现；多 worker 部署经参数注入 Redis 实现（ADR-012）。
        self._locks: CaptureLocks = locks if locks is not None else CaptureLockRegistry()
        self._snapshots: SnapshotCache = (
            snapshots if snapshots is not None else ContextSnapshotCache()
        )
        self.orchestrator = MemoryOrchestrator(
            store=store,
            settings=settings.memory,
            pipeline=lambda: self.pipeline,
            profile=self.profile,
            search=self.search,
            locks=self._locks,
            snapshots=self._snapshots,
        )

    async def record_op(
        self,
        *,
        op: str,
        user_id: str = "",
        agent_id: str = "",
        thread_id: str = "",
        detail: dict[str, Any] | None = None,
        status: str = "ok",
        error_text: str = "",
        duration_ms: int = 0,
    ) -> None:
        """写一条操作审计（成功与失败都记录）；审计失败只记日志。"""
        await self._audit.record(
            op=op,
            user_id=user_id,
            agent_id=agent_id,
            thread_id=thread_id,
            detail=detail,
            status=status,
            error_text=error_text,
            duration_ms=duration_ms,
        )

    async def record_ops(self, entries: list[dict[str, Any]]) -> None:
        """批量写操作审计（WP2 条目 14/101）；失败只记日志。"""
        await self._audit.record_many(entries)

    async def purge_audit(self, cutoff: float) -> dict[str, int]:
        """删除 ``created_at < cutoff`` 的记忆审计与版本史（WP2 条目 19）。"""
        ops = await self.store.delete_old_ops(cutoff)
        versions = await self.store.delete_old_versions(cutoff)
        return {"memory_ops": ops, "memory_versions": versions}

    # -- 写路径 -----------------------------------------------------------------
    async def _embed_one(self, text: str) -> list[float] | None:
        vectors = await self.embedder.embed([text])
        if not vectors:
            return None
        return vectors[0]

    def search_cache_version(self) -> int:
        """检索工具缓存版本：任何写入/撤销/管线变更都会递增。"""
        return self._search_cache_version

    def invalidate_search_cache(self) -> None:
        """显式失效检索工具缓存（服务层写入与直接 store 编辑共用）。"""
        self._search_cache_version += 1

    async def add_memory(
        self,
        *,
        user_id: str,
        agent_id: str,
        content: str,
        kind: str = "semantic",
        tags: list[str] | None = None,
        salience: float = 0.5,
        source_thread_id: str = "",
        source_refs: list[str] | None = None,
    ) -> MemoryRecord:
        """写入一条记忆；向量尽力而为（不可用就存纯文本）。"""
        if kind not in KNOWN_MEMORY_KINDS:
            raise MemoryStoreError(
                f"unknown memory kind {kind!r}; expected one of {KNOWN_MEMORY_KINDS}"
            )
        started = time.perf_counter()
        now = time.time()
        embedding = await self._embed_one(content)
        record = MemoryRecord(
            memory_id=new_memory_id(),
            user_id=user_id,
            agent_id=agent_id,
            kind=kind,
            content=content,
            tags=list(tags or []),
            embedding=encode_embedding(embedding) if embedding is not None else None,
            embedding_dim=self.embedder.dims if embedding is not None else None,
            salience=min(max(salience, 0.0), 1.0),
            source_thread_id=source_thread_id,
            source_refs=list(source_refs or []),
            created_at=now,
            updated_at=now,
        )
        await self.store.upsert_memory(record)
        await self._record_version_safe(
            MemoryVersion(
                version_id=new_memory_id(),
                memory_id=record.memory_id,
                user_id=user_id,
                op="create",
                content=content,
                status=record.status,
            )
        )
        MEMORY_METRICS.observe("add", "ok", time.perf_counter() - started)
        self.invalidate_search_cache()
        return record

    async def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        tags: list[str] | None = None,
        salience: float | None = None,
        status: str | None = None,
        version_op: str = "update",
    ) -> MemoryRecord | None:
        """更新一条记忆；内容变化时重新向量化。

        ``version_op``：版本史里记录的操作类型（update / restore），
        供 restore_version 复用本方法并留下正确的操作痕迹。
        """
        existing = await self.store.get_memory(memory_id)
        if existing is None:
            return None
        if status is not None and status not in KNOWN_MEMORY_STATUSES:
            raise MemoryStoreError(
                f"unknown memory status {status!r}; expected one of {KNOWN_MEMORY_STATUSES}"
            )
        started = time.perf_counter()
        new_content = content if content is not None else existing.content
        reembed = content is not None and content != existing.content
        embedding: list[float] | None = await self._embed_one(new_content) if reembed else None
        updated = replace(
            existing,
            content=new_content,
            tags=list(tags) if tags is not None else existing.tags,
            salience=min(max(salience, 0.0), 1.0) if salience is not None else existing.salience,
            status=status if status is not None else existing.status,
            embedding=encode_embedding(embedding) if embedding is not None else existing.embedding,
            embedding_dim=self.embedder.dims if embedding is not None else existing.embedding_dim,
            updated_at=time.time(),
        )
        await self.store.upsert_memory(updated)
        changed = (
            updated.content != existing.content
            or updated.tags != existing.tags
            or updated.salience != existing.salience
            or updated.status != existing.status
        )
        if changed:
            await self._record_version_safe(
                MemoryVersion(
                    version_id=new_memory_id(),
                    memory_id=memory_id,
                    user_id=existing.user_id,
                    op=version_op,
                    content=updated.content,
                    previous_content=existing.content,
                    status=updated.status,
                )
            )
        MEMORY_METRICS.observe("update", "ok", time.perf_counter() - started)
        self.invalidate_search_cache()
        return updated

    async def delete_memory(self, memory_id: str) -> bool:
        started = time.perf_counter()
        # 先取快照：删除后写墓碑版本（内容差分的终点）。
        existing = await self.store.get_memory(memory_id)
        deleted = await self.store.delete_memory(memory_id)
        if deleted and existing is not None:
            await self._record_version_safe(
                MemoryVersion(
                    version_id=new_memory_id(),
                    memory_id=memory_id,
                    user_id=existing.user_id,
                    op="delete",
                    content="",
                    previous_content=existing.content,
                    status=existing.status,
                )
            )
        MEMORY_METRICS.observe("delete", "ok", time.perf_counter() - started)
        if deleted:
            self.invalidate_search_cache()
        return deleted

    # -- 版本史（锐评 #7） ---------------------------------------------------------
    async def _record_version_safe(self, version: MemoryVersion) -> None:
        """版本史写入失败绝不影响主写入路径（与审计同语义）。"""
        await record_version_safe(self.store, version)

    async def list_versions(self, memory_id: str, limit: int = 50) -> list[MemoryVersion]:
        return await self.store.list_versions(memory_id, limit)

    async def restore_version(self, memory_id: str, version_id: str) -> MemoryRecord | None:
        """把记忆内容恢复到指定版本（产生一条 op=restore 的新版本）。

        仅对仍然存在的记忆有效——恢复已删除的记忆需要重建完整记录
        （tags/salience 等），超出本方法语义，返回 None。
        """
        existing = await self.store.get_memory(memory_id)
        if existing is None:
            return None
        version = await self.store.get_version(version_id)
        if version is None or version.memory_id != memory_id or not version.content:
            return None
        return await self.update_memory(memory_id, content=version.content, version_op="restore")

    # -- 读路径 -----------------------------------------------------------------
    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return await self.store.get_memory(memory_id)

    async def list_memories(
        self,
        user_id: str,
        *,
        agent_id: str | None = None,
        include_global: bool = True,
        kinds: list[str] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 50,
        exclude_profile: bool = True,
    ) -> list[MemoryRecord]:
        """浏览列表（管理端点用）：默认排除画像记录——画像有专属页签，
        JSON dump 混进记忆列表是实现细节泄漏。

        ``statuses``：状态过滤；None/空 = 全部状态（管理界面要能看到
        已归档/已废弃的记忆才能人工复核——召回路径仍只用 active）。
        """
        return await self.store.list_memories(
            user_id,
            agent_id=agent_id,
            include_global=include_global,
            kinds=kinds,
            statuses=statuses or (),
            limit=limit,
            exclude_profile=exclude_profile,
        )

    async def embed_queries(self, queries: Sequence[str]) -> list[list[float] | None]:
        """批量取查询向量（WP3 条目 96）：一次 ``embed`` 调用，失败逐项降级 None。"""
        if not queries:
            return []
        embedder = self.embedder if not isinstance(self.embedder, NullEmbedding) else None
        if embedder is None:
            return [None] * len(queries)
        try:
            vectors = await embedder.embed([query or " " for query in queries])
        except Exception:
            return [None] * len(queries)
        if not vectors or len(vectors) != len(queries):
            return [None] * len(queries)
        return [list(vector) if vector is not None else None for vector in vectors]

    async def search_many(
        self,
        *,
        user_id: str,
        agent_id: str | None,
        queries: Sequence[str],
        top_k: int | None = None,
        use_rerank: bool = True,
    ) -> list[list[ScoredMemory]]:
        """批量检索（WP3 条目 96）：查询向量只 embed 一次，再逐条混合检索。"""
        if not queries:
            return []
        embeddings = await self.embed_queries(queries)
        return [
            await self.search(
                user_id=user_id,
                agent_id=agent_id,
                query=query,
                top_k=top_k,
                use_rerank=use_rerank,
                query_embedding=embeddings[index],
                embed_query=False,
            )
            for index, query in enumerate(queries)
        ]

    async def search(
        self,
        *,
        user_id: str,
        agent_id: str | None,
        query: str,
        top_k: int | None = None,
        use_rerank: bool = True,
        query_embedding: list[float] | None = None,
        embed_query: bool = True,
    ) -> list[ScoredMemory]:
        """混合检索（注入路径与搜索端点共用）；精排见 ADR-004。

        ``use_rerank=False`` 供高频/后台路径（整合裁决的相似检索）旁路
        精排保延迟；精排客户端未启用或不可用时自动退化为现状排序。
        ``query_embedding`` 由调用方预取（批量检索复用向量）；``embed_query``
        为 False 时即使向量缺席也不再调用 embedder（降级关键词路径）。
        """
        started = time.perf_counter()
        embedder = self.embedder if not isinstance(self.embedder, NullEmbedding) else None
        active_reranker: Reranker | None = (
            self._reranker if use_rerank and not isinstance(self._reranker, NullReranker) else None
        )
        final_k = top_k or self._settings.memory.recall_top_k
        min_score = self._settings.memory.recall_min_score
        # 运行时健康判定（账本 W2，2026-11-23）：门槛放宽看**本轮是否真
        # 拿到 query embedding**——embedder 类型非 Null 但端点故障/冷却
        # （embed 返回 None）时向量分量缺失，全额门槛会拒杀相关记忆。
        # 预取一次并下传 recall_memories，避免双重 embed 调用。
        if query_embedding is None and embed_query and embedder is not None:
            try:
                vectors = await embedder.embed([query or " "])
                query_embedding = vectors[0] if vectors else None
            except Exception:
                query_embedding = None
        if (embedder is None or query_embedding is None) and min_score > 0:
            # 降级关键词路径：混合分缺向量主力分量（权重 0.4），硬门槛会
            # 误杀老而准的关键词命中（如 14 天前的一条精确匹配只剩 ~0.45）
            # ——阈值放宽一半，宁可多给几条弱序结果也不静默丢相关记忆。
            min_score = min_score / 2
        if active_reranker is not None and min_score > 0:
            # 精排宽召回（ADR-004）：硬门槛会把 rerank 能救回的候选挡在
            # 精排之前——再放宽一半，相关性证据门槛仍由 recall_memories
            # 的双条件保留，噪音由精排阶段压下去。
            min_score = min_score / 2
        # embed_query=False 且没有预取向量时，下游 recall_memories 也不得
        # 再调用 embedder（否则批量检索/整合裁决会逐条重复请求并可能抛错）。
        recall_embedder = embedder if (embed_query or query_embedding is not None) else None
        results = await recall_memories(
            self.store,
            user_id=user_id,
            agent_id=agent_id,
            query=query,
            embedder=recall_embedder,
            query_embedding=query_embedding,
            top_k=final_k * self._settings.memory.rerank_fetch_multiplier
            if active_reranker is not None
            else final_k,
            episodic_ttl_days=self._settings.memory.episodic_ttl_days,
            half_life_days=self._settings.memory.time_decay_half_life_days,
            min_score=min_score,
            weights=self._hybrid_weights(),
        )
        reranked = False
        if active_reranker is not None and len(results) > 1:
            rerank_started = time.perf_counter()
            scores = await active_reranker.rerank(query, [item.record.content for item in results])
            if scores is not None:
                reranked = True
                rescored: list[ScoredMemory] = []
                for item, rerank_score in zip(results, scores, strict=True):
                    components = dict(item.components)
                    # rerank 分是新的主排序键（分域与混合分不同，不做加权
                    # 融合）；混合分降级为次级键留档在 components["hybrid"]。
                    components["rerank"] = rerank_score
                    components["hybrid"] = item.score
                    rescored.append(
                        ScoredMemory(record=item.record, score=rerank_score, components=components)
                    )
                rescored.sort(
                    key=lambda entry: (entry.score, entry.components.get("hybrid", 0.0)),
                    reverse=True,
                )
                results = rescored[:final_k]
            MEMORY_METRICS.observe(
                "rerank",
                "ok" if scores is not None else "degraded",
                time.perf_counter() - rerank_started,
            )
        if active_reranker is not None and not reranked and min_score > 0:
            # 精排降级回补（账本 W7/终审-8，2026-11-23）：宽召回门槛是押注
            # "精排会压噪音"——精排没发生（降级返回 None，或候选数 ≤1 根本
            # 没进精排）就收回一半（回到只放宽一次的水平），按混合分重滤。
            results = [item for item in results if item.score >= min_score * 2]
        if active_reranker is not None and len(results) > final_k:
            # 精排降级（None）或候选数不足触发精排：按混合分原序截回 top_k。
            results = results[:final_k]
        MEMORY_METRICS.observe("search", "ok", time.perf_counter() - started)
        return results

    # -- 知识库（M6e）：委托 knowledge.py ---------------------------------------
    async def ingest_document(
        self,
        *,
        file_id: str,
        user_id: str,
        agent_id: str,
        text: str,
        thread_id: str = "",
    ) -> int:
        """把已解析的文档文本切块 + 向量化后入知识库；返回分块数。

        失败安全：ingest 是上传路径上的旁路任务，任何异常只记审计与
        日志。分块是用户级知识资产（``thread_id`` 仅作出处标注）——
        删除线程不回收分块，知识独立于会话存活。
        """
        result = await self.knowledge.ingest_document(
            file_id=file_id,
            user_id=user_id,
            agent_id=agent_id,
            text=text,
            thread_id=thread_id,
        )
        if result:
            self.invalidate_search_cache()
        return result

    async def search_knowledge(
        self,
        *,
        user_id: str,
        agent_id: str | None,
        query: str,
        top_k: int | None = None,
        use_rerank: bool = True,
        file_id: str | None = None,
    ) -> list[ScoredChunk]:
        """知识库混合检索（向量 + BM25 + 时间衰减 [+ 精排，ADR-004]）。"""
        return await self.knowledge.search_knowledge(
            user_id=user_id,
            agent_id=agent_id,
            query=query,
            top_k=top_k,
            use_rerank=use_rerank,
            file_id=file_id,
        )

    def _hybrid_weights(self) -> dict[str, float]:
        """从 settings 读混合权重（retrieval.weights_from_settings 的门面侧读取）。"""
        return weights_from_settings(self._settings.memory)

    async def revoke_document(self, *, file_id: str, user_id: str) -> int:
        """撤销一份文档的知识库分块（用户级知识资产的显式收回路径，
        修复"传错文件无法撤回"的边界：DELETE /v1/agents/{module}/files/{id}）。
        """
        result = await self.knowledge.revoke_document(file_id=file_id, user_id=user_id)
        if result:
            self.invalidate_search_cache()
        return result

    async def list_file_chunks(
        self, *, user_id: str, file_id: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """一份文档的切片视图（M7 可视化；字段与 HTTP 响应一致）。

        由本服务而不是入口层拼装：``DocChunk`` 的数据形状属于记忆包的
        内部细节，基座只拿到可序列化的 dict。
        """
        chunks = await self.store.list_chunks(
            user_id, file_id=file_id, limit=max(1, min(limit, 2000))
        )
        return [
            {
                "chunk_id": chunk.chunk_id,
                "ordinal": chunk.ordinal,
                "text": chunk.text,
                "offsets": [list(seg) for seg in chunk.offsets] if chunk.offsets else None,
                "char_len": len(chunk.text),
                "has_embedding": chunk.embedding is not None,
                "embedding_dim": chunk.embedding_dim,
            }
            for chunk in chunks
        ]

    async def chunk_counts_by_file(self, user_id: str) -> dict[str, int]:
        """该用户每个文件的切片数（M8 知识库列表的数据面）。"""
        return await self.store.chunk_counts_by_file(user_id)

    # -- 生命周期 -----------------------------------------------------------------
    def capture_ready(self) -> bool:
        """记忆形成管线是否装配完成（未配置 LLM 时为 False）。"""
        return self.pipeline is not None

    async def health_probe(self) -> str:
        """对 /health 的探针（锐评 #19）：存储可读 + embedding 可达。

        存储不可读 = error；embedding 端点不可达 = degraded（检索自动
        降级 BM25，服务仍在但能力受损）。embedding 探测带 TTL 缓存，
        不会被 LB 轮询打爆。
        """
        now = time.monotonic()
        cached = self._health_probe_cache
        if cached is not None and now - cached[0] < HEALTH_PROBE_TTL_SECONDS:
            return cached[1]
        try:
            await self.store.list_ops(limit=1)
        except Exception:
            logger.warning("memory: health probe failed", exc_info=True)
            self._health_probe_cache = (now, "error")
            return "error"
        probe = getattr(self.embedder, "probe", None)
        if probe is not None and await probe() == "error":
            self._health_probe_cache = (now, "degraded")
            return "degraded"
        self._health_probe_cache = (now, "ok")
        return "ok"

    async def backfill_embeddings(self, *, batch: int = 32) -> int:
        """为向量缺失/维度不符的 active 记忆回填 embedding（锐评 #3）。

        更换 embedding 模型/维度后运行（scripts/memory_backfill_embeddings.py）。
        回填保持原 updated_at——这是维护操作，不该刷高召回的时间衰减分。
        embedding 未配置或中途不可用都会安全终止并返回已回填数。
        """
        if self.embedder.dims is None:
            logger.info("memory: 未配置 embedding，回填无事可做")
            return 0
        total = 0
        while True:
            records = await self.store.list_memories_needing_embedding(self.embedder.dims, batch)
            if not records:
                break
            vectors = await self.embedder.embed([record.content for record in records])
            if vectors is None:
                logger.warning("memory: embedding 服务不可用，回填中断（已回填 %s 条）", total)
                break
            await self.store.upsert_memories(
                [
                    replace(
                        record,
                        embedding=encode_embedding(vector),
                        embedding_dim=self.embedder.dims,
                    )
                    for record, vector in zip(records, vectors, strict=True)
                ]
            )
            total += len(records)
            if len(records) < batch:
                break
        # doc_chunks 同样回填：换 embedding 模型后知识库向量失效的修复路径。
        while True:
            chunks = await self.store.list_chunks_needing_embedding(self.embedder.dims, batch)
            if not chunks:
                break
            vectors = await self.embedder.embed([chunk.text for chunk in chunks])
            if vectors is None:
                logger.warning("memory: embedding 服务不可用，分块回填中断（已回填 %s 条）", total)
                break
            await self.store.put_chunks(
                [
                    replace(
                        chunk,
                        embedding=encode_embedding(vector),
                        embedding_dim=self.embedder.dims,
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
            )
            total += len(chunks)
            if len(chunks) < batch:
                break
        logger.info("memory: 向量回填完成，共 %s 条（含知识库分块）", total)
        if total:
            self.invalidate_search_cache()
        return total

    # -- 用户画像（M6c）：委托 profile.py ----------------------------------------
    async def get_profile(self, user_id: str) -> dict[str, Any] | None:
        """读取结构化用户画像（JSON dict）；不存在或畸形返回 None。"""
        return await self.profile.get_profile(user_id)

    async def save_profile(self, user_id: str, profile: dict[str, Any]) -> None:
        """整包保存用户画像（管线合并后的完整 JSON）。

        画像不需要向量——它由上下文组装整体注入而不是按相似度召回，
        跳过 embedding 省一次 API 调用；检索侧已按 id 前缀排除画像。
        """
        await self.profile.save_profile(user_id, profile)
        self.invalidate_search_cache()

    # -- 形成管线编排（M6c）：委托 orchestrator.py -------------------------------
    async def capture_turn(
        self,
        *,
        user_id: str,
        agent_id: str,
        thread_id: str,
        messages: list[Any],
        force: bool = False,
        summary_node: str | None = None,
        prior_summary_nodes: Sequence[str] = (),
        covered_message_count: int | None = None,
    ) -> dict[str, Any] | None:
        """一轮对话结束后的记忆形成（后台调用；绝不抛异常）。

        ``messages`` 是该线程的全部持久化消息（来自 checkpointer 快照）；
        ``force=True`` 旁路 ``MEMORY_CAPTURE_ENABLED`` 门控（夜间批脚本）。
        树模式的摘要键控参数（ADR-013）见 orchestrator.capture_turn。
        """
        result = await self.orchestrator.capture_turn(
            user_id=user_id,
            agent_id=agent_id,
            thread_id=thread_id,
            messages=messages,
            force=force,
            summary_node=summary_node,
            prior_summary_nodes=prior_summary_nodes,
            covered_message_count=covered_message_count,
        )
        if result is not None:
            self.invalidate_search_cache()
        return result

    async def compose_context(self, *, user_id: str, agent_id: str, thread_id: str) -> str | None:
        """线程级**冻结**注入段（M6d + T2.1）：画像 + 记忆块。

        同线程返回逐字节相同的缓存内容（供应商前缀缓存的地基）；逐轮
        变化的查询相关召回走 ``recall_context``，会话摘要走
        ``summary_context``（目录 #19：摘要出 frozen）。任何一步失败都
        降级为"缺那一节"；整体无内容时返回 None。frozen 与查询无关
        （目录 #102：query 参数已删——防后来者误加查询相关内容破坏
        冻结语义）。
        """
        return await self.orchestrator.compose_context(
            user_id=user_id,
            agent_id=agent_id,
            thread_id=thread_id,
        )

    async def summary_context(
        self,
        *,
        user_id: str,
        agent_id: str,
        thread_id: str,
        summary_nodes: Sequence[str] = (),
    ) -> str | None:
        """**贴尾**会话摘要块（目录 #19）：从冻结段挪出的独立注入段。

        ``summary_nodes``（ADR-013）是先近后远的祖先节点候选——取最近
        一个有摘要的祖先；未命中回退线程口径摘要。
        """
        return await self.orchestrator.summary_context(
            user_id=user_id,
            agent_id=agent_id,
            thread_id=thread_id,
            summary_nodes=summary_nodes,
        )

    async def recall_context(self, *, user_id: str, query: str) -> str | None:
        """本轮**召回**注入段（M6d + T2.1）：按查询召回的相关记忆。"""
        return await self.orchestrator.recall_context(user_id=user_id, query=query)

    async def purge_thread(self, thread_id: str) -> None:
        """线程删除的级联清理（滚动摘要 + 知识库分块 + 注入快照；跨会话记忆保留）。"""
        await self.orchestrator.purge_thread(thread_id)
        self.invalidate_search_cache()

    async def purge_nodes(self, node_ids: Sequence[str]) -> int:
        """会话消息树删除的摘要级联（ADR-013）：按节点 id 清 node_summaries。"""
        result = await self.orchestrator.purge_nodes(node_ids)
        if result:
            self.invalidate_search_cache()
        return result

    async def aclose(self) -> None:
        closer = getattr(self.store, "aclose", None)
        if closer is not None:
            await closer()
        embedder_close = getattr(self.embedder, "aclose", None)
        if embedder_close is not None:
            await embedder_close()
        reranker_close = getattr(self._reranker, "aclose", None)
        if reranker_close is not None:
            await reranker_close()


async def build_memory_service(
    settings: Settings,
    llm: Any | None = None,
    fast_llm: Any | None = None,
    *,
    store: MemoryStore | None = None,
    locks: CaptureLocks | None = None,
    snapshots: SnapshotCache | None = None,
    redis: Any = None,
) -> MemoryService | None:
    """按 settings 装配记忆服务；未启用或后端不可用时返回 None。

    ``llm`` 是运行时的对话模型（形成管线复用它）；``fast_llm`` 是快档侧
    （组合根按 ``LLM_FAST_*`` 装配的限流回退包装，管线内部分派——抽取/
    画像/摘要走它，整合裁决按 ``MEMORY_PIPELINE_PROFILE`` 决定）。测试可以
    都不传——检索与手工管理照常工作，仅形成管线缺席。``store`` 允许调用
    方注入已装配的存储（bootstrap 复用同一实例作为 thread_index 数据面）；
    ``locks`` / ``snapshots`` 允许注入共享实现（多 worker 部署的 Redis
    分布式锁与快照缓存，ADR-012）；三者缺省时按进程内实现自建。
    """
    if not settings.memory.enabled:
        logger.info("memory: 记忆系统已禁用（MEMORY_ENABLED=false）")
        return None
    if store is None:
        store = await build_memory_store(settings)
    if store is None:
        return None
    embedder = build_embedding_client(settings, redis=redis)
    return MemoryService(
        store=store,
        embedder=embedder,
        settings=settings,
        llm=llm,
        fast_llm=fast_llm,
        locks=locks,
        snapshots=snapshots,
    )


__all__ = [
    "MemoryService",
    "build_memory_service",
    "chunk_text",
    "new_memory_id",
]
