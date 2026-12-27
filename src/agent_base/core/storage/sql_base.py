"""MySQL 基座存储的 DML 与行编解码（与进程内 memory 后端共享协议）。

SQL 一律用 ``?`` 占位符书写（本项目语句不含字面问号），MySQL 执行前
整体替换为 ``%s``；整行覆盖式写入用 MySQL 的 ``REPLACE INTO``（"删旧
插新"的原子语义）。
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from agent_base.core.storage.models import MessageNode, ThreadIndex


class _CoreSqlStoreBase:
    """MySQL 实现（CoreMysqlStore）专有的 DML。

    所有 SQL 用 ``?`` 占位符书写，执行前整体替换为 ``%s``——本项目语句
    不含字面问号，整体替换是安全的。
    """

    _PLACEHOLDER = "%s"

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s")

    def _insert_ignore_into(self, table: str, columns: tuple[str, ...]) -> str:
        """缺席才插入：``INSERT IGNORE``——冲突时保持原行不动（claim 原语
        的第一步，属主判定交给后面的条件 UPDATE + SELECT）。不用
        ``ON DUPLICATE KEY UPDATE ... WHERE``：MySQL 5.7 不支持这种条件写法。"""
        return (
            f"INSERT IGNORE INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join('%s' for _ in columns)})"
        )

    def _replace_into(self, table: str, columns: tuple[str, ...]) -> str:
        """整行覆盖式 upsert：``REPLACE INTO``——"遇冲突删旧插新"的原子
        语义，要求提供全列值。"""
        return (
            f"REPLACE INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join('%s' for _ in columns)})"
        )

    # -- 连接原语（子类实现） -------------------------------------------------
    async def _execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        raise NotImplementedError

    async def _fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        raise NotImplementedError

    def _to_sql_ts(self, seconds: float) -> Any:
        raise NotImplementedError

    def _from_sql_ts(self, value: Any) -> float:
        raise NotImplementedError

    # -- 会话索引（thread_index；S1 线程作用域） --------------------------------
    _THREAD_COLUMNS = "thread_id, user_id, module, title, created_at, updated_at"

    def _thread_from_row(self, row: tuple[Any, ...]) -> ThreadIndex:
        return ThreadIndex(
            thread_id=row[0],
            user_id=row[1] or "",
            module=row[2] or "",
            title=row[3] or "",
            created_at=self._from_sql_ts(row[4]),
            updated_at=self._from_sql_ts(row[5]),
        )

    async def upsert_thread_index(self, entry: ThreadIndex) -> None:
        await self._execute(
            self._replace_into(
                "thread_index",
                ("thread_id", "user_id", "module", "title", "created_at", "updated_at"),
            ),
            (
                entry.thread_id,
                entry.user_id,
                entry.module,
                entry.title,
                self._to_sql_ts(entry.created_at),
                self._to_sql_ts(entry.updated_at),
            ),
        )

    async def get_thread_index(self, thread_id: str) -> ThreadIndex | None:
        rows = await self._fetch_all(
            f"SELECT {self._THREAD_COLUMNS} FROM thread_index WHERE thread_id = ?",
            (thread_id,),
        )
        return self._thread_from_row(rows[0]) if rows else None

    async def claim_thread_index(self, entry: ThreadIndex) -> ThreadIndex:
        row, _created = await self.claim_or_get_thread_index(entry)
        return row

    async def claim_or_get_thread_index(self, entry: ThreadIndex) -> tuple[ThreadIndex, bool]:
        """原子认领并返回 ``(权威行, 是否本次新建)``（WP2 条目 9/77）。

        合并了调用方原先的 ``get_thread_index`` 预检与 ``claim_thread_index``：
        ``INSERT IGNORE`` 的 rowcount 直接给出 created 标志（1=新插，0=已存在），
        省一次 SELECT 往返；属主永不翻转的语义与 ``claim_thread_index`` 一致。
        """
        # 三条单语句各自原子（_execute/_fetch_all 每语句独立提交）：并发
        # 首发同一线程时 INSERT OR IGNORE 只有一家生效，输家的 UPDATE 匹配
        # 0 行、SELECT 读到赢家的行——属主永远不会被翻转。
        for _attempt in range(2):
            inserted = await self._execute(
                self._insert_ignore_into(
                    "thread_index",
                    ("thread_id", "user_id", "module", "title", "created_at", "updated_at"),
                ),
                (
                    entry.thread_id,
                    entry.user_id,
                    entry.module,
                    entry.title,
                    self._to_sql_ts(entry.created_at),
                    self._to_sql_ts(entry.updated_at),
                ),
            )
            await self._execute(
                "UPDATE thread_index SET updated_at = ? WHERE thread_id = ? AND user_id = ?",
                (self._to_sql_ts(entry.updated_at), entry.thread_id, entry.user_id),
            )
            rows = await self._fetch_all(
                f"SELECT {self._THREAD_COLUMNS} FROM thread_index WHERE thread_id = ?",
                (entry.thread_id,),
            )
            if rows:
                return self._thread_from_row(rows[0]), bool(inserted)
            # SELECT 读空（账本 T3，2026-11-22）：并发删除落在 INSERT 与
            # SELECT 之间——此前防御性回退返回调用方 entry 冒充权威行，
            # 属主校验（claimed.user_id != user_id）被穿透、已删线程被写入
            # 孤儿行。重试一次：行已删则 INSERT OR IGNORE 重新插入（删除后
            # 重发 = 新线程首发的既有语义）；仍空才报错（调用方以 5xx 收场）。
        raise RuntimeError(f"thread_index 行在认领中消失（并发删除窗口）：{entry.thread_id}")

    async def list_thread_index(
        self, user_id: str, *, module: str | None = None, limit: int = 50
    ) -> list[ThreadIndex]:
        sql = f"SELECT {self._THREAD_COLUMNS} FROM thread_index WHERE user_id = ?"
        params: list[Any] = [user_id]
        if module is not None:
            sql += " AND module = ?"
            params.append(module)
        # 决稳（R4-7）：同秒并列按 thread_id 次序键，跨请求顺序不翻转
        # （TIMESTAMP(6) 微秒精度依赖同一设计前提）。
        sql += " ORDER BY updated_at DESC, thread_id DESC LIMIT ?"
        params.append(max(1, limit))
        rows = await self._fetch_all(sql, params)
        return [self._thread_from_row(row) for row in rows]

    async def delete_thread_index(self, thread_id: str) -> None:
        await self._execute("DELETE FROM thread_index WHERE thread_id = ?", (thread_id,))

    async def list_idle_threads(self, older_than: float, limit: int) -> list[str]:
        # 与 claim 的写入同一时间口径（_to_sql_ts 互转），比较不因时区漂移。
        # updated_at 不是该表索引的首列——线程索引是小表（每线程一行），
        # 走全表扫描可接受；候选集由 LIMIT 封顶。
        rows = await self._fetch_all(
            "SELECT thread_id FROM thread_index WHERE updated_at < ?"
            " ORDER BY updated_at, thread_id LIMIT ?",
            (self._to_sql_ts(older_than), max(1, limit)),
        )
        return [str(row[0]) for row in rows]

    # -- 计划快照（plan_snapshots；M10 跨轮延续） -------------------------------
    async def save_plan(
        self,
        *,
        thread_id: str,
        module: str,
        tasks: list[dict[str, Any]],
        cursor: int,
        replans: int,
    ) -> None:
        await self._execute(
            self._replace_into(
                "plan_snapshots",
                # cursor 是 MySQL 8.0.3+ 保留字：反引号。
                ("thread_id", "module", "tasks_json", "`cursor`", "replans", "updated_at"),
            ),
            (
                thread_id,
                module,
                json.dumps(tasks, ensure_ascii=False),
                int(cursor),
                int(replans),
                self._to_sql_ts(time.time()),
            ),
        )

    async def get_plan(self, thread_id: str) -> dict[str, Any] | None:
        rows = await self._fetch_all(
            "SELECT module, tasks_json, `cursor`, replans FROM plan_snapshots WHERE thread_id = ?",
            (thread_id,),
        )
        if not rows:
            return None
        module, tasks_json, cursor, replans = rows[0]
        try:
            tasks = json.loads(tasks_json or "[]")
        except ValueError:
            tasks = []
        return {
            "thread_id": thread_id,
            "module": str(module or ""),
            "tasks": tasks if isinstance(tasks, list) else [],
            "cursor": int(cursor or 0),
            "replans": int(replans or 0),
        }

    async def delete_plan(self, thread_id: str) -> None:
        await self._execute("DELETE FROM plan_snapshots WHERE thread_id = ?", (thread_id,))

    # -- 消息树（message_nodes；ADR-013） ----------------------------------------
    # append-only + 软删除；树形导航/子树计算在 tree.py 的纯函数里做，
    # 存储层只提供按 seq 排序的行集与逐行写。
    _NODE_COLUMNS = (
        "node_id, seq, thread_id, parent_id, msg_id, role, content, content_json, "
        "tool_calls_json, tool_call_id, name, status, attachments_json, "
        "label, starred, archived, created_at, deleted_at"
    )

    def _node_from_row(self, row: tuple[Any, ...]) -> MessageNode:
        return MessageNode(
            node_id=row[0],
            seq=int(row[1] or 0),
            thread_id=row[2],
            parent_id=row[3],
            msg_id=row[4] or "",
            role=row[5],
            content=row[6] or "",
            content_json=int(row[7] or 0),
            tool_calls_json=row[8] or "[]",
            tool_call_id=row[9] or "",
            name=row[10] or "",
            status=row[11] or "",
            attachments_json=row[12] or "[]",
            label=row[13] or "",
            starred=bool(row[14]),
            archived=bool(row[15]),
            created_at=self._from_sql_ts(row[16]),
            deleted_at=self._from_sql_ts(row[17]) if row[17] is not None else None,
        )

    async def next_node_seq(self, thread_id: str) -> int:
        """线程内的下一个节点序号（树锁内调用，天然无竞态）。"""
        rows = await self._fetch_all(
            "SELECT COALESCE(MAX(seq), 0) FROM message_nodes WHERE thread_id = ?",
            (thread_id,),
        )
        return int(rows[0][0] or 0) + 1

    async def append_node(self, node: MessageNode) -> None:
        seq = node.seq or await self.next_node_seq(node.thread_id)
        await self._execute(
            f"INSERT INTO message_nodes ({self._NODE_COLUMNS})"
            f" VALUES ({', '.join('?' for _ in range(18))})",
            (
                node.node_id,
                seq,
                node.thread_id,
                node.parent_id,
                node.msg_id,
                node.role,
                node.content,
                node.content_json,
                node.tool_calls_json,
                node.tool_call_id,
                node.name,
                node.status,
                node.attachments_json,
                node.label,
                int(node.starred),
                int(node.archived),
                self._to_sql_ts(node.created_at),
                self._to_sql_ts(node.deleted_at) if node.deleted_at is not None else None,
            ),
        )

    async def get_node(self, thread_id: str, node_id: str) -> MessageNode | None:
        rows = await self._fetch_all(
            f"SELECT {self._NODE_COLUMNS} FROM message_nodes WHERE thread_id = ? AND node_id = ?",
            (thread_id, node_id),
        )
        return self._node_from_row(rows[0]) if rows else None

    async def list_nodes(
        self,
        thread_id: str,
        *,
        include_deleted: bool = False,
        after_seq: int | None = None,
        limit: int | None = None,
    ) -> list[MessageNode]:
        """按 seq 升序列出节点；``after_seq``/``limit`` 支持分页（WP2 条目 11/81）。"""
        if after_seq is None and limit is None:
            if include_deleted:
                sql = (
                    "SELECT node_id, seq, thread_id, parent_id, msg_id, role, content,"
                    " content_json, tool_calls_json, tool_call_id, name, status,"
                    " attachments_json, label, starred, archived, created_at, deleted_at"
                    " FROM message_nodes WHERE thread_id = ? ORDER BY seq"
                )
            else:
                sql = (
                    "SELECT node_id, seq, thread_id, parent_id, msg_id, role, content,"
                    " content_json, tool_calls_json, tool_call_id, name, status,"
                    " attachments_json, label, starred, archived, created_at, deleted_at"
                    " FROM message_nodes WHERE thread_id = ? AND deleted_at IS NULL"
                    " ORDER BY seq"
                )
            rows = await self._fetch_all(sql, (thread_id,))
            return [self._node_from_row(row) for row in rows]
        sql = (
            "SELECT node_id, seq, thread_id, parent_id, msg_id, role, content, content_json,"
            " tool_calls_json, tool_call_id, name, status, attachments_json, label, starred,"
            " archived, created_at, deleted_at FROM message_nodes WHERE thread_id = ?"
            " AND (? = 1 OR deleted_at IS NULL)"
            " AND (? IS NULL OR seq > ?)"
            " ORDER BY seq LIMIT ?"
        )
        rows = await self._fetch_all(
            sql,
            (
                thread_id,
                1 if include_deleted else 0,
                after_seq,
                after_seq,
                max(1, int(limit)) if limit is not None else 2**63 - 1,
            ),
        )
        return [self._node_from_row(row) for row in rows]

    async def update_node_meta(
        self,
        thread_id: str,
        node_id: str,
        *,
        label: str | None = None,
        starred: bool | None = None,
        archived: bool | None = None,
    ) -> bool:
        """按需更新维护元数据；None 的字段不动。返回是否存在该节点。"""
        sets: list[str] = []
        params: list[Any] = []
        if label is not None:
            sets.append("label = ?")
            params.append(label[:120])
        if starred is not None:
            sets.append("starred = ?")
            params.append(int(starred))
        if archived is not None:
            sets.append("archived = ?")
            params.append(int(archived))
        if not sets:
            return await self.get_node(thread_id, node_id) is not None
        params.extend((thread_id, node_id))
        rowcount = await self._execute(
            f"UPDATE message_nodes SET {', '.join(sets)} WHERE thread_id = ? AND node_id = ?",
            tuple(params),
        )
        return rowcount > 0

    async def set_nodes_deleted(
        self, thread_id: str, node_ids: Sequence[str], *, deleted: bool
    ) -> int:
        """子树软删 / 恢复：deleted=True 打标，False 清标（恢复）。"""
        if not node_ids:
            return 0
        marks = ", ".join("?" for _ in node_ids)
        value = self._to_sql_ts(time.time()) if deleted else None
        return await self._execute(
            f"UPDATE message_nodes SET deleted_at = ? WHERE thread_id = ? AND node_id IN ({marks})",
            (value, thread_id, *node_ids),
        )

    async def set_current_node(self, thread_id: str, node_id: str | None) -> bool:
        """更新会话的活跃叶子指针（tree_pointers 表）；树写操作在锁内
        调用。返回是否写入了指针行。"""
        if node_id is None:
            await self._execute("DELETE FROM tree_pointers WHERE thread_id = ?", (thread_id,))
            return True
        await self._execute(
            self._replace_into("tree_pointers", ("thread_id", "current_node_id", "updated_at")),
            (thread_id, node_id, self._to_sql_ts(time.time())),
        )
        return True

    async def get_current_node(self, thread_id: str) -> str | None:
        rows = await self._fetch_all(
            "SELECT current_node_id FROM tree_pointers WHERE thread_id = ?",
            (thread_id,),
        )
        return str(rows[0][0]) if rows else None

    async def delete_nodes_for_thread(self, thread_id: str) -> None:
        await self._execute("DELETE FROM message_nodes WHERE thread_id = ?", (thread_id,))
        await self._execute("DELETE FROM tree_pointers WHERE thread_id = ?", (thread_id,))

    # -- outbox（WP2 条目 23；WP3 relay 消费） ---------------------------------
    async def insert_outbox_event(self, event_id: str, event_type: str, payload_json: str) -> None:
        await self._execute(
            "INSERT INTO outbox_events"
            " (event_id, event_type, payload_json, status, attempts, created_at)"
            " VALUES (?, ?, ?, 'pending', 0, ?)",
            (event_id, event_type, payload_json, self._to_sql_ts(time.time())),
        )

    async def list_pending_outbox_events(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = await self._fetch_all(
            "SELECT event_id, event_type, payload_json, attempts, created_at FROM outbox_events"
            " WHERE status = 'pending' ORDER BY created_at, event_id LIMIT ?",
            (max(1, limit),),
        )
        return [
            {
                "event_id": row[0],
                "event_type": row[1],
                "payload_json": row[2],
                "attempts": int(row[3] or 0),
                "created_at": self._from_sql_ts(row[4]),
            }
            for row in rows
        ]

    async def count_pending_outbox_events(self) -> int:
        rows = await self._fetch_all("SELECT COUNT(*) FROM outbox_events WHERE status = 'pending'")
        return int(rows[0][0]) if rows else 0

    async def mark_outbox_published(self, event_id: str) -> None:
        await self._execute(
            "UPDATE outbox_events SET status = 'published', published_at = ? WHERE event_id = ?",
            (self._to_sql_ts(time.time()), event_id),
        )

    async def mark_outbox_failed(self, event_id: str) -> None:
        await self._execute(
            "UPDATE outbox_events SET attempts = attempts + ? WHERE event_id = ?",
            (1, event_id),
        )

    # -- task_idempotency（WP2 条目 24；WP3 worker 消费幂等） -------------------
    async def claim_task_idempotency(
        self, task_id: str, *, owner_token: str = "", lease_seconds: int = 0
    ) -> bool:
        now = time.time()
        now_sql = self._to_sql_ts(now)
        inserted = await self._execute(
            self._insert_ignore_into(
                "task_idempotency",
                ("task_id", "status", "result_ref", "created_at", "updated_at"),
            ),
            (task_id, "pending", owner_token, now_sql, now_sql),
        )
        if inserted:
            return True
        if not owner_token or lease_seconds <= 0:
            return False
        # 只接管租约已过期的 pending 行；活跃 worker 的占位保持不变。
        cutoff = self._to_sql_ts(now - lease_seconds)
        taken = await self._execute(
            "UPDATE task_idempotency SET result_ref = ?, updated_at = ?"
            " WHERE task_id = ? AND status = 'pending' AND updated_at < ?",
            (owner_token, now_sql, task_id, cutoff),
        )
        return bool(taken)

    async def complete_task_idempotency(
        self, task_id: str, result_ref: str = "", *, owner_token: str = ""
    ) -> None:
        now_sql = self._to_sql_ts(time.time())
        if owner_token:
            await self._execute(
                "UPDATE task_idempotency SET status = 'done', result_ref = ?, updated_at = ?"
                " WHERE task_id = ? AND status = 'pending' AND result_ref = ?",
                (result_ref[:255], now_sql, task_id, owner_token),
            )
            return
        await self._execute(
            "UPDATE task_idempotency SET status = 'done', result_ref = ?, updated_at = ?"
            " WHERE task_id = ?",
            (result_ref[:255], now_sql, task_id),
        )

    async def release_task_idempotency(self, task_id: str, *, owner_token: str = "") -> None:
        if owner_token:
            await self._execute(
                "DELETE FROM task_idempotency"
                " WHERE task_id = ? AND status = 'pending' AND result_ref = ?",
                (task_id, owner_token),
            )
            return
        await self._execute("DELETE FROM task_idempotency WHERE task_id = ?", (task_id,))

    async def get_task_idempotency(self, task_id: str) -> str | None:
        rows = await self._fetch_all(
            "SELECT status FROM task_idempotency WHERE task_id = ?", (task_id,)
        )
        return str(rows[0][0]) if rows else None
