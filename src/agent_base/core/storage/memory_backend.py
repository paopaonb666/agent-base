"""进程内字典实现的基座存储：memory 后端（重启即丢）与测试用。"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from agent_base.core.storage.models import MessageNode, ThreadIndex


class CoreMemoryStore:
    """进程内字典实现：memory 后端（重启即丢）与测试用。

    消息树与指针的语义跟 SQL 实现对齐：``seq`` 按线程独立分配；
    ``list_nodes`` 按 seq 稳定排序。
    """

    def __init__(self) -> None:
        self._threads: dict[str, ThreadIndex] = {}
        self._plans: dict[str, dict[str, Any]] = {}
        self._nodes: dict[str, dict[str, MessageNode]] = {}
        self._pointers: dict[str, str] = {}
        self._outbox: dict[str, dict[str, Any]] = {}
        self._task_idempotency: dict[str, dict[str, Any]] = {}

    # -- 会话索引（thread_index；S1 线程作用域） --------------------------------
    async def upsert_thread_index(self, entry: ThreadIndex) -> None:
        self._threads[entry.thread_id] = entry

    async def get_thread_index(self, thread_id: str) -> ThreadIndex | None:
        return self._threads.get(thread_id)

    async def list_thread_index(
        self, user_id: str, *, module: str | None = None, limit: int = 50
    ) -> list[ThreadIndex]:
        matched = [
            entry
            for entry in self._threads.values()
            if entry.user_id == user_id and (module is None or entry.module == module)
        ]
        matched.sort(key=lambda entry: entry.updated_at, reverse=True)
        return matched[: max(1, limit)]

    async def delete_thread_index(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)

    async def list_idle_threads(self, older_than: float, limit: int) -> list[str]:
        # 进程内数据随进程消亡，没有需要保留期清理的东西。
        return []

    async def claim_thread_index(self, entry: ThreadIndex) -> ThreadIndex:
        row, _created = await self.claim_or_get_thread_index(entry)
        return row

    async def claim_or_get_thread_index(self, entry: ThreadIndex) -> tuple[ThreadIndex, bool]:
        # get→写之间没有 await：asyncio 单线程事件循环下这段是原子的。
        current = self._threads.get(entry.thread_id)
        if current is None:
            self._threads[entry.thread_id] = entry
            return entry, True
        if current.user_id != entry.user_id:
            return current, False
        refreshed = replace(current, updated_at=entry.updated_at)
        self._threads[entry.thread_id] = refreshed
        return refreshed, False

    # -- 计划快照（plan_snapshots；M10 跨轮延续） --------------------------------
    async def save_plan(
        self,
        *,
        thread_id: str,
        module: str,
        tasks: list[dict[str, Any]],
        cursor: int,
        replans: int,
    ) -> None:
        self._plans[thread_id] = {
            "thread_id": thread_id,
            "module": module,
            "tasks": [dict(task) for task in tasks],
            "cursor": int(cursor),
            "replans": int(replans),
            "updated_at": time.time(),
        }

    async def get_plan(self, thread_id: str) -> dict[str, Any] | None:
        snapshot = self._plans.get(thread_id)
        return dict(snapshot) if snapshot is not None else None

    async def delete_plan(self, thread_id: str) -> None:
        self._plans.pop(thread_id, None)

    # -- 消息树（message_nodes + tree_pointers；ADR-013） ------------------------
    async def next_node_seq(self, thread_id: str) -> int:
        nodes = self._nodes.get(thread_id, {})
        return max((node.seq for node in nodes.values()), default=0) + 1

    async def append_node(self, node: MessageNode) -> None:
        nodes = self._nodes.setdefault(node.thread_id, {})
        seq = node.seq or await self.next_node_seq(node.thread_id)
        nodes[node.node_id] = replace(node, seq=seq)

    async def get_node(self, thread_id: str, node_id: str) -> MessageNode | None:
        return self._nodes.get(thread_id, {}).get(node_id)

    async def list_nodes(
        self,
        thread_id: str,
        *,
        include_deleted: bool = False,
        after_seq: int | None = None,
        limit: int | None = None,
    ) -> list[MessageNode]:
        nodes = self._nodes.get(thread_id, {}).values()
        ordered = sorted(nodes, key=lambda node: node.seq)
        if not include_deleted:
            ordered = [node for node in ordered if not node.deleted]
        if after_seq is not None:
            ordered = [node for node in ordered if node.seq > after_seq]
        if limit is not None:
            ordered = ordered[: max(1, int(limit))]
        return list(ordered)

    async def update_node_meta(
        self,
        thread_id: str,
        node_id: str,
        *,
        label: str | None = None,
        starred: bool | None = None,
        archived: bool | None = None,
    ) -> bool:
        node = self._nodes.get(thread_id, {}).get(node_id)
        if node is None:
            return False
        updated = replace(
            node,
            label=label[:120] if label is not None else node.label,
            starred=bool(starred) if starred is not None else node.starred,
            archived=bool(archived) if archived is not None else node.archived,
        )
        self._nodes[thread_id][node_id] = updated
        return True

    async def set_nodes_deleted(self, thread_id: str, node_ids: list[str], *, deleted: bool) -> int:
        nodes = self._nodes.get(thread_id, {})
        changed = 0
        for node_id in node_ids:
            node = nodes.get(node_id)
            if node is None:
                continue
            nodes[node_id] = replace(node, deleted_at=time.time() if deleted else None)
            changed += 1
        return changed

    async def set_current_node(self, thread_id: str, node_id: str | None) -> bool:
        if node_id is None:
            self._pointers.pop(thread_id, None)
            return True
        self._pointers[thread_id] = node_id
        return True

    async def get_current_node(self, thread_id: str) -> str | None:
        return self._pointers.get(thread_id)

    async def delete_nodes_for_thread(self, thread_id: str) -> None:
        self._nodes.pop(thread_id, None)
        self._pointers.pop(thread_id, None)

    # -- outbox / task_idempotency（WP2 条目 23/24） ---------------------------
    async def insert_outbox_event(self, event_id: str, event_type: str, payload_json: str) -> None:
        self._outbox[event_id] = {
            "event_id": event_id,
            "event_type": event_type,
            "payload_json": payload_json,
            "status": "pending",
            "attempts": 0,
            "created_at": time.time(),
            "published_at": None,
        }

    async def list_pending_outbox_events(self, limit: int = 100) -> list[dict[str, Any]]:
        pending = [dict(item) for item in self._outbox.values() if item["status"] == "pending"]
        pending.sort(key=lambda item: (item["created_at"], item["event_id"]))
        return pending[: max(1, limit)]

    async def count_pending_outbox_events(self) -> int:
        return sum(1 for item in self._outbox.values() if item["status"] == "pending")

    async def mark_outbox_published(self, event_id: str) -> None:
        item = self._outbox.get(event_id)
        if item is not None:
            item["status"] = "published"
            item["published_at"] = time.time()

    async def mark_outbox_failed(self, event_id: str) -> None:
        item = self._outbox.get(event_id)
        if item is not None:
            item["attempts"] = int(item["attempts"]) + 1

    async def claim_task_idempotency(
        self, task_id: str, *, owner_token: str = "", lease_seconds: int = 0
    ) -> bool:
        now = time.time()
        entry = self._task_idempotency.get(task_id)
        if entry is None:
            self._task_idempotency[task_id] = {
                "status": "pending",
                "owner": owner_token,
                "lease_expires_at": now + max(lease_seconds, 0),
            }
            return True
        if (
            owner_token
            and lease_seconds > 0
            and entry["status"] == "pending"
            and float(entry["lease_expires_at"]) <= now
        ):
            entry["owner"] = owner_token
            entry["lease_expires_at"] = now + lease_seconds
            return True
        return False

    async def complete_task_idempotency(
        self, task_id: str, result_ref: str = "", *, owner_token: str = ""
    ) -> None:
        entry = self._task_idempotency.get(task_id)
        if owner_token:
            if entry is not None and entry["status"] == "pending" and entry["owner"] == owner_token:
                entry["status"] = "done"
            return
        if entry is None:
            self._task_idempotency[task_id] = {
                "status": "done",
                "owner": "",
                "lease_expires_at": 0.0,
            }
        else:
            entry["status"] = "done"

    async def release_task_idempotency(self, task_id: str, *, owner_token: str = "") -> None:
        entry = self._task_idempotency.get(task_id)
        if owner_token:
            if entry is not None and entry["status"] == "pending" and entry["owner"] == owner_token:
                self._task_idempotency.pop(task_id, None)
            return
        self._task_idempotency.pop(task_id, None)

    async def get_task_idempotency(self, task_id: str) -> str | None:
        entry = self._task_idempotency.get(task_id)
        return str(entry["status"]) if entry is not None else None

    async def aclose(self) -> None:
        self._threads.clear()
        self._plans.clear()
        self._nodes.clear()
        self._pointers.clear()
        self._outbox.clear()
        self._task_idempotency.clear()
