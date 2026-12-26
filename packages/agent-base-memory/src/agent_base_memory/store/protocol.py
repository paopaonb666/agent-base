"""记忆存储协议（P0-3/P2-3 拆分）：按聚合根拆分的小接口 + 组合接口。

拆分动机：过去的 ``MemoryStore`` 是一个 ~30 方法的大接口——只想用知识库
检索的调用方被迫看到记忆版本史，新后端要一次性实现全部方法，测试桩随
之膨胀。现在每个聚合根一个 ``*Repo`` 协议；``MemoryStore`` 是它们的组合
接口（与拆分前的方法集完全一致），``MemoryService`` 与入口层依赖的仍是
``MemoryStore``。

实现必须保证并发安全。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agent_base_memory.store.models import (
    DocChunk,
    MemoryBlock,
    MemoryOp,
    MemoryRecord,
    MemoryVersion,
    NodeSummary,
    SessionSummary,
)


@runtime_checkable
class MemoryRepo(Protocol):
    """跨会话长期记忆（memories 表）。"""

    async def upsert_memory(self, record: MemoryRecord) -> None: ...

    async def upsert_memories(self, records: Sequence[MemoryRecord]) -> None: ...

    async def get_memory(self, memory_id: str) -> MemoryRecord | None: ...

    async def delete_memory(self, memory_id: str) -> bool: ...

    async def list_memories(
        self,
        user_id: str,
        *,
        agent_id: str | None = None,
        include_global: bool = True,
        kinds: Sequence[str] | None = None,
        statuses: Sequence[str] = ("active",),
        limit: int = 2000,
        exclude_profile: bool = False,
    ) -> list[MemoryRecord]: ...

    async def touch_memories(self, memory_ids: Sequence[str]) -> None: ...

    async def list_memories_needing_embedding(
        self, dims: int, limit: int = 100
    ) -> list[MemoryRecord]: ...


@runtime_checkable
class BlockRepo(Protocol):
    """常驻上下文的记忆块（memory_blocks 表，Letta 式）。"""

    async def upsert_block(self, block: MemoryBlock) -> None: ...

    async def get_block(self, user_id: str, agent_id: str, label: str) -> MemoryBlock | None: ...

    async def list_blocks(self, user_id: str, agent_id: str) -> list[MemoryBlock]: ...

    async def list_blocks_for(self, user_id: str, agent_id: str) -> list[MemoryBlock]: ...

    async def delete_block(self, user_id: str, agent_id: str, label: str) -> bool: ...


@runtime_checkable
class SummaryRepo(Protocol):
    """滚动摘要：线程口径（session_summaries）与树节点口径
    （node_summaries，ADR-013）双表。"""

    async def get_summary(self, user_id: str, thread_id: str) -> SessionSummary | None: ...

    async def upsert_summary(self, summary: SessionSummary) -> None: ...

    async def get_node_summary(self, user_id: str, node_id: str) -> NodeSummary | None: ...

    async def get_node_summaries(
        self, user_id: str, node_ids: Sequence[str]
    ) -> dict[str, NodeSummary]: ...

    async def upsert_node_summary(self, summary: NodeSummary) -> None: ...

    async def purge_nodes(self, node_ids: Sequence[str]) -> int: ...


@runtime_checkable
class KnowledgeRepo(Protocol):
    """文档知识库分块（doc_chunks 表）。"""

    async def put_chunks(self, chunks: Sequence[DocChunk]) -> None: ...

    async def list_chunks(
        self,
        user_id: str,
        *,
        agent_id: str | None = None,
        file_id: str | None = None,
        limit: int = 2000,
    ) -> list[DocChunk]: ...

    async def count_chunks_for_file(self, file_id: str) -> int: ...

    async def chunk_counts_by_file(self, user_id: str) -> dict[str, int]: ...

    async def delete_chunks_for_file(self, file_id: str) -> int: ...

    async def list_chunks_needing_embedding(
        self, dims: int, limit: int = 100
    ) -> list[DocChunk]: ...


@runtime_checkable
class AuditRepo(Protocol):
    """记忆系统操作审计（memory_ops 表）。"""

    async def record_op(self, op: MemoryOp) -> None: ...

    async def record_ops(self, ops: Sequence[MemoryOp]) -> None: ...

    async def list_ops(
        self,
        user_id: str | None = None,
        limit: int = 100,
        *,
        offset: int = 0,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> list[MemoryOp]: ...

    async def delete_old_ops(self, cutoff: float) -> int: ...

    async def delete_old_versions(self, cutoff: float) -> int: ...


@runtime_checkable
class VersionRepo(Protocol):
    """记忆内容版本史（memory_versions 表，锐评 #7）。"""

    async def record_version(self, version: MemoryVersion) -> None: ...

    async def list_versions(self, memory_id: str, limit: int = 50) -> list[MemoryVersion]: ...

    async def get_version(self, version_id: str) -> MemoryVersion | None: ...


class MemoryStore(
    MemoryRepo,
    BlockRepo,
    SummaryRepo,
    KnowledgeRepo,
    AuditRepo,
    VersionRepo,
    Protocol,
):
    """完整存储接口：各聚合根 Repo 的组合（方法集与拆分前一致）。

    另含线程级联清理（``delete_for_thread``）。
    """

    async def delete_for_thread(self, thread_id: str) -> None: ...
