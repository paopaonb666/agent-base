"""进程内字典实现的记忆后端：memory 后端（重启即丢）与测试用。"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace

from agent_base_memory.store.models import (
    KNOWN_MEMORY_KINDS,
    KNOWN_MEMORY_STATUSES,
    PROFILE_ID_PREFIX,
    DocChunk,
    MemoryBlock,
    MemoryOp,
    MemoryRecord,
    MemoryStoreError,
    MemoryVersion,
    NodeSummary,
    SessionSummary,
)


class MemoryMemoryStore:
    """进程内字典实现：memory 后端（重启即丢）与测试用。"""

    def __init__(self) -> None:
        self._memories: dict[str, MemoryRecord] = {}
        self._blocks: dict[tuple[str, str, str], MemoryBlock] = {}
        self._summaries: dict[tuple[str, str], SessionSummary] = {}
        self._node_summaries: dict[tuple[str, str], NodeSummary] = {}
        self._chunks: dict[str, DocChunk] = {}
        # (op, 插入序号) 二元组：同秒并列时按插入顺序稳定排序。
        self._ops: list[tuple[MemoryOp, int]] = []
        self._versions: list[tuple[MemoryVersion, int]] = []
        self._op_counter = 0

    async def upsert_memory(self, record: MemoryRecord) -> None:
        if record.kind not in KNOWN_MEMORY_KINDS:
            raise MemoryStoreError(
                f"unknown memory kind {record.kind!r}; expected one of {KNOWN_MEMORY_KINDS}"
            )
        if record.status not in KNOWN_MEMORY_STATUSES:
            raise MemoryStoreError(
                f"unknown memory status {record.status!r}; expected one of {KNOWN_MEMORY_STATUSES}"
            )
        self._memories[record.memory_id] = record

    async def upsert_memories(self, records: Sequence[MemoryRecord]) -> None:
        for record in records:
            await self.upsert_memory(record)

    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self._memories.get(memory_id)

    async def delete_memory(self, memory_id: str) -> bool:
        return self._memories.pop(memory_id, None) is not None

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
    ) -> list[MemoryRecord]:
        matched = [
            record
            for record in self._memories.values()
            if record.user_id == user_id
            and (not statuses or record.status in statuses)
            and (kinds is None or record.kind in kinds)
            and (not exclude_profile or not record.memory_id.startswith(PROFILE_ID_PREFIX))
            and (
                agent_id is None
                or record.agent_id == agent_id
                or (include_global and record.agent_id == "*")
            )
        ]
        # 决稳（R4-5）：同 updated_at 并列按 memory_id 次序键——与 SQL 后端
        # 同一口径。字典只保插入序：DELETE+重插会翻转并列行的返回序，无
        # 次序键时同一查询跨请求顺序可漂移（parity-23 的内存版）。
        matched.sort(key=lambda r: (r.updated_at, r.memory_id), reverse=True)
        return matched[: max(1, limit)]

    async def touch_memories(self, memory_ids: Sequence[str]) -> None:
        now = time.time()
        for mid in memory_ids:
            record = self._memories.get(mid)
            if record is None:
                continue
            self._memories[mid] = replace(
                record,
                last_accessed_at=now,
                access_count=record.access_count + 1,
            )

    async def list_memories_needing_embedding(
        self, dims: int, limit: int = 100
    ) -> list[MemoryRecord]:
        matched = [
            record
            for record in self._memories.values()
            if record.status == "active"
            and not record.memory_id.startswith(PROFILE_ID_PREFIX)
            and (
                record.embedding is None
                or record.embedding_dim is None
                or record.embedding_dim != dims
            )
        ]
        matched.sort(key=lambda r: (r.updated_at, r.memory_id), reverse=True)
        return matched[: max(1, limit)]

    async def upsert_block(self, block: MemoryBlock) -> None:
        self._blocks[(block.user_id, block.agent_id, block.label)] = block

    async def get_block(self, user_id: str, agent_id: str, label: str) -> MemoryBlock | None:
        return self._blocks.get((user_id, agent_id, label))

    async def list_blocks(self, user_id: str, agent_id: str) -> list[MemoryBlock]:
        blocks = [
            block
            for (uid, aid, _), block in self._blocks.items()
            if uid == user_id and aid == agent_id
        ]
        blocks.sort(key=lambda b: b.label)
        return blocks

    async def list_blocks_for(self, user_id: str, agent_id: str) -> list[MemoryBlock]:
        blocks = [
            block
            for (uid, aid, _), block in self._blocks.items()
            if uid == user_id and aid in ("*", agent_id)
        ]
        blocks.sort(key=lambda b: (0 if b.agent_id == "*" else 1, b.label))
        return blocks

    async def delete_block(self, user_id: str, agent_id: str, label: str) -> bool:
        return self._blocks.pop((user_id, agent_id, label), None) is not None

    async def get_summary(self, user_id: str, thread_id: str) -> SessionSummary | None:
        return self._summaries.get((user_id, thread_id))

    async def upsert_summary(self, summary: SessionSummary) -> None:
        self._summaries[(summary.user_id, summary.thread_id)] = summary

    async def get_node_summary(self, user_id: str, node_id: str) -> NodeSummary | None:
        return self._node_summaries.get((user_id, node_id))

    async def get_node_summaries(
        self, user_id: str, node_ids: Sequence[str]
    ) -> dict[str, NodeSummary]:
        found: dict[str, NodeSummary] = {}
        for node_id in node_ids:
            summary = self._node_summaries.get((user_id, node_id))
            if summary is not None:
                found[node_id] = summary
        return found

    async def upsert_node_summary(self, summary: NodeSummary) -> None:
        self._node_summaries[(summary.user_id, summary.node_id)] = summary

    async def purge_nodes(self, node_ids: Sequence[str]) -> int:
        removed = 0
        for node_id in node_ids:
            for key in [k for k in self._node_summaries if k[1] == node_id]:
                del self._node_summaries[key]
                removed += 1
        return removed

    async def put_chunks(self, chunks: Sequence[DocChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

    async def list_chunks(
        self,
        user_id: str,
        *,
        agent_id: str | None = None,
        file_id: str | None = None,
        limit: int = 2000,
    ) -> list[DocChunk]:
        matched = [
            chunk
            for chunk in self._chunks.values()
            if chunk.user_id == user_id
            and (agent_id is None or chunk.agent_id == agent_id or chunk.agent_id == "*")
            and (file_id is None or chunk.file_id == file_id)
        ]
        matched.sort(key=lambda c: (c.file_id, c.ordinal))
        return matched[: max(1, limit)]

    async def count_chunks_for_file(self, file_id: str) -> int:
        return sum(1 for chunk in self._chunks.values() if chunk.file_id == file_id)

    async def chunk_counts_by_file(self, user_id: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self._chunks.values():
            if chunk.user_id == user_id:
                counts[chunk.file_id] = counts.get(chunk.file_id, 0) + 1
        return counts

    async def delete_chunks_for_file(self, file_id: str) -> int:
        stale = [cid for cid, chunk in self._chunks.items() if chunk.file_id == file_id]
        for cid in stale:
            del self._chunks[cid]
        return len(stale)

    async def delete_for_thread(self, thread_id: str) -> None:
        self._chunks = {
            cid: chunk for cid, chunk in self._chunks.items() if chunk.thread_id != thread_id
        }
        self._summaries = {
            key: summary
            for key, summary in self._summaries.items()
            if summary.thread_id != thread_id
        }

    async def record_op(self, op: MemoryOp) -> None:
        await self.record_ops([op])

    async def record_ops(self, ops: Sequence[MemoryOp]) -> None:
        for op in ops:
            self._op_counter += 1
            self._ops.append((op, self._op_counter))

    async def delete_old_ops(self, cutoff: float) -> int:
        before = len(self._ops)
        self._ops = [(op, seq) for op, seq in self._ops if op.created_at >= cutoff]
        return before - len(self._ops)

    async def delete_old_versions(self, cutoff: float) -> int:
        before = len(self._versions)
        self._versions = [(v, seq) for v, seq in self._versions if v.created_at >= cutoff]
        return before - len(self._versions)

    async def list_ops(
        self,
        user_id: str | None = None,
        limit: int = 100,
        *,
        offset: int = 0,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> list[MemoryOp]:
        pairs = [
            (op, seq)
            for op, seq in self._ops
            if (user_id is None or op.user_id == user_id)
            and (since_ts is None or op.created_at >= since_ts)
            and (until_ts is None or op.created_at <= until_ts)
        ]
        pairs.sort(key=lambda pair: (pair[0].created_at, pair[1]), reverse=True)
        start = max(0, offset)
        return [op for op, _ in pairs[start : start + max(1, limit)]]

    async def record_version(self, version: MemoryVersion) -> None:
        self._op_counter += 1
        self._versions.append((version, self._op_counter))

    async def list_versions(self, memory_id: str, limit: int = 50) -> list[MemoryVersion]:
        pairs = [pair for pair in self._versions if pair[0].memory_id == memory_id]
        pairs.sort(key=lambda pair: (pair[0].created_at, pair[1]), reverse=True)
        return [version for version, _ in pairs[: max(1, limit)]]

    async def get_version(self, version_id: str) -> MemoryVersion | None:
        for version, _ in self._versions:
            if version.version_id == version_id:
                return version
        return None

    async def list_chunks_needing_embedding(self, dims: int, limit: int = 100) -> list[DocChunk]:
        matched = [
            chunk
            for chunk in self._chunks.values()
            if chunk.embedding is None or chunk.embedding_dim is None or chunk.embedding_dim != dims
        ]
        matched.sort(key=lambda chunk: chunk.created_at, reverse=True)
        return matched[: max(1, limit)]
