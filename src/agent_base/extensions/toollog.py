"""工具调用审计记录（M5 可观测）：成功、超时、异常全量落库。

设计要点：

- **唯一事实源在池的收口**：``core/tools._TimeoutTool`` 在 finally 里组装
  ``ToolCallRecord``（name/args/result/结局/时长）交给 recorder；无论
  工具成功、超时还是异常——超时与异常也会被记录——审计不漏一条。
- **写入绝不拖垮对话**：``record()`` 同步、非阻塞，内部各自消化并发
  （memory 加锁、mysql 经事件循环桥接异步写）；写失败只记日志。
- **存储后端跟随 checkpointer**：``memory`` → 进程内环形缓冲（重启即丢，
  与对话语义一致）；``mysql`` → aiomysql 写表（建表 DDL 与 alembic
  ``0002_tool_call_records`` 一致，未跑迁移的库也能自举）。
- **截断防膨胀**：result 4k / args 2k / error 500 字符封顶。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# 字段截断上限（字符）：审计是旁路数据，超长内容进日志/全量输出即可。
RESULT_MAX_CHARS = 4000
ARGS_MAX_CHARS = 2000
ERROR_MAX_CHARS = 500
# memory 后端的进程内环形缓冲上限。
MEMORY_MAX_RECORDS = 1000

_MYSQL_DDL = """
CREATE TABLE IF NOT EXISTS tool_call_records (
  id BIGINT NOT NULL AUTO_INCREMENT,
  call_id VARCHAR(32) NOT NULL DEFAULT '',
  thread_id VARCHAR(190) NOT NULL DEFAULT '',
  module VARCHAR(64) NOT NULL DEFAULT '',
  request_id VARCHAR(64) NOT NULL DEFAULT '',
  tool VARCHAR(128) NOT NULL,
  args_json TEXT,
  result_text TEXT,
  status VARCHAR(16) NOT NULL,
  error_text TEXT,
  duration_ms INT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_tcr_thread (thread_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


@dataclass(frozen=True)
class ToolCallRecord:
    """一条已完结的工具调用记录（成功/超时/异常都产生一条）。"""

    call_id: str
    tool: str
    status: str  # ok | timeout | error
    args_json: str = ""
    result_text: str = ""
    error_text: str = ""
    duration_ms: int = 0
    thread_id: str = ""
    module: str = ""
    request_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool": self.tool,
            "status": self.status,
            "args": _loads_or_raw(self.args_json),
            "result": self.result_text,
            "error": self.error_text or None,
            "duration_ms": self.duration_ms,
            "thread_id": self.thread_id,
            "module": self.module,
            "request_id": self.request_id,
        }


def _loads_or_raw(text: str) -> Any:
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return text


@runtime_checkable
class ToolCallRecorder(Protocol):
    """审计记录器的最小接口；实现必须各自保证线程/并发安全。"""

    def record(self, record: ToolCallRecord) -> None: ...

    async def list_for_thread(
        self,
        thread_id: str,
        limit: int = 100,
        *,
        offset: int = 0,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> list[dict[str, Any]]: ...

    async def count_for_thread(
        self,
        thread_id: str,
        *,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> int: ...

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[dict[str, Any]]: ...

    async def delete_older_than(self, cutoff: float) -> int: ...


class MemoryToolCallRecorder:
    """进程内环形缓冲；memory 后端（重启即丢）与测试用。"""

    def __init__(self) -> None:
        # (record, wall_ts)：wall_ts 供 list_recent 的时间窗过滤。
        self._records: deque[tuple[ToolCallRecord, float]] = deque(maxlen=MEMORY_MAX_RECORDS)
        self._lock = threading.Lock()

    def record(self, record: ToolCallRecord) -> None:
        with self._lock:
            self._records.append((record, time.time()))

    async def list_for_thread(
        self,
        thread_id: str,
        limit: int = 100,
        *,
        offset: int = 0,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            matched = [
                (r, ts)
                for r, ts in self._records
                if r.thread_id == thread_id
                and (since_ts is None or ts >= since_ts)
                and (until_ts is None or ts <= until_ts)
            ]
        end = max(0, len(matched) - max(0, offset))
        start = max(0, end - max(1, limit))
        return [r.as_dict() for r, _ts in matched[start:end]]

    async def count_for_thread(
        self,
        thread_id: str,
        *,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> int:
        with self._lock:
            return sum(
                1
                for r, ts in self._records
                if r.thread_id == thread_id
                and (since_ts is None or ts >= since_ts)
                and (until_ts is None or ts <= until_ts)
            )

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[dict[str, Any]]:
        with self._lock:
            matched = [
                {**r.as_dict(), "created_at": ts} for r, ts in self._records if ts >= since_ts
            ]
        return matched[-limit:]

    async def delete_older_than(self, cutoff: float) -> int:
        with self._lock:
            kept = [(r, ts) for r, ts in self._records if ts >= cutoff]
            removed = len(self._records) - len(kept)
            self._records.clear()
            self._records.extend(kept)
        return removed


class MySqlToolCallRecorder:
    """MySQL 审计表：写请求桥接到装配时的事件循环异步执行（aiomysql）。"""

    def __init__(self, settings: Settings, *, pool: Any = None) -> None:
        self._settings = settings
        self._loop = asyncio.get_running_loop()
        self._table_ready = False
        # 持有 task 引用防止被事件循环 GC（asyncio 官方约定）。
        self._tasks: set[asyncio.Task[None]] = set()
        # 小连接池（审查 P2-8）：此前每条记录一次 TCP+认证握手（高频
        # 工具调用下纯浪费）；池化后写路径与 list_* 复用连接。池懒建；
        # 可注入共享池（WP2 条目 1），未注入时经统一池工厂自建。
        self._pool_handle: Any = pool
        self._owns_pool = pool is None

    def record(self, record: ToolCallRecord) -> None:
        try:
            self._loop.call_soon_threadsafe(self._spawn_write, record)
        except RuntimeError:
            # 装配时的事件循环已关闭（进程退出中）：丢弃并记日志。
            logger.warning("toollog: event loop closed; dropping record for %s", record.tool)

    def _spawn_write(self, record: ToolCallRecord) -> None:
        task = asyncio.create_task(self._write(record))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _acquire_conn(self) -> Any:
        """从小连接池取连接（懒建；审查 P2-8；WP2 统一池工厂）。"""
        if self._pool_handle is None:
            from agent_base.core.storage.mysql_pool import create_pool

            self._pool_handle = await create_pool(self._settings, component="toollog")
            self._owns_pool = True
        return await self._pool_handle.acquire()

    async def aclose(self) -> None:
        """关闭自建池（注入的共享池由运行时统一关闭）。"""
        if self._pool_handle is not None and self._owns_pool:
            from agent_base.core.storage.mysql_pool import close_pool

            await close_pool(self._pool_handle)
            self._pool_handle = None

    async def _write(self, record: ToolCallRecord) -> None:
        conn = None
        try:
            conn = await self._acquire_conn()
            async with conn.cursor() as cur:
                if not self._table_ready:
                    await cur.execute(_MYSQL_DDL)
                    self._table_ready = True
                await cur.execute(
                    "INSERT INTO tool_call_records (call_id, thread_id, module, request_id, tool,"
                    " args_json, result_text, status, error_text, duration_ms)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        record.call_id,
                        record.thread_id,
                        record.module,
                        record.request_id,
                        record.tool,
                        record.args_json,
                        record.result_text,
                        record.status,
                        record.error_text,
                        record.duration_ms,
                    ),
                )
        except Exception:
            logger.exception("toollog: mysql insert failed")
        finally:
            if conn is not None:
                # 归还连接池（acquire 的配对释放；aiomysql 的 release 即
                # 归还，连接保持打开复用——不再每条同步 close）。
                self._pool_handle.release(conn)

    async def list_for_thread(
        self,
        thread_id: str,
        limit: int = 100,
        *,
        offset: int = 0,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        conn = await self._acquire_conn()
        try:
            async with conn.cursor() as cur:
                if offset <= 0 and since_ts is None and until_ts is None:
                    await cur.execute(
                        "SELECT call_id, thread_id, module, request_id, tool, args_json,"
                        " result_text, status, error_text, duration_ms FROM tool_call_records"
                        " WHERE thread_id = %s ORDER BY id DESC LIMIT %s",
                        (thread_id, limit),
                    )
                else:
                    await cur.execute(
                        "SELECT call_id, thread_id, module, request_id, tool, args_json,"
                        " result_text, status, error_text, duration_ms FROM tool_call_records"
                        " WHERE thread_id = %s"
                        " AND (%s IS NULL OR UNIX_TIMESTAMP(created_at) >= %s)"
                        " AND (%s IS NULL OR UNIX_TIMESTAMP(created_at) <= %s)"
                        " ORDER BY id DESC LIMIT %s OFFSET %s",
                        (
                            thread_id,
                            since_ts,
                            since_ts,
                            until_ts,
                            until_ts,
                            limit,
                            max(0, offset),
                        ),
                    )
                rows = await cur.fetchall()
            return [
                {
                    "call_id": r[0],
                    "thread_id": r[1],
                    "module": r[2],
                    "request_id": r[3],
                    "tool": r[4],
                    "args": _loads_or_raw(r[5]),
                    "result": r[6],
                    "status": r[7],
                    "error": r[8] or None,
                    "duration_ms": r[9],
                }
                for r in reversed(rows)
            ]
        finally:
            self._pool_handle.release(conn)

    async def count_for_thread(
        self,
        thread_id: str,
        *,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> int:
        conn = await self._acquire_conn()
        try:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM tool_call_records WHERE thread_id = %s"
                    " AND (%s IS NULL OR UNIX_TIMESTAMP(created_at) >= %s)"
                    " AND (%s IS NULL OR UNIX_TIMESTAMP(created_at) <= %s)",
                    (thread_id, since_ts, since_ts, until_ts, until_ts),
                )
                row = await cur.fetchone()
            return int(row[0]) if row else 0
        finally:
            self._pool_handle.release(conn)

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[dict[str, Any]]:
        conn = await self._acquire_conn()
        try:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT tool, status, error_text, duration_ms, UNIX_TIMESTAMP(created_at)"
                    " FROM tool_call_records"
                    " WHERE created_at >= FROM_UNIXTIME(%s) ORDER BY id DESC LIMIT %s",
                    (since_ts, limit),
                )
                rows = await cur.fetchall()
            return [
                {
                    "tool": r[0],
                    "status": r[1],
                    "error_text": r[2] or "",
                    "duration_ms": r[3] or 0,
                    "created_at": float(r[4] or 0),
                }
                for r in reversed(rows)
            ]
        finally:
            self._pool_handle.release(conn)

    async def delete_older_than(self, cutoff: float) -> int:
        """删除早于 ``cutoff``（epoch 秒）的审计记录（WP2 条目 19）。"""
        conn = await self._acquire_conn()
        try:
            async with conn.cursor() as cur:
                if not self._table_ready:
                    await cur.execute(_MYSQL_DDL)
                    self._table_ready = True
                await cur.execute(
                    "DELETE FROM tool_call_records WHERE created_at < FROM_UNIXTIME(%s)",
                    (cutoff,),
                )
                return int(cur.rowcount or 0)
        finally:
            self._pool_handle.release(conn)


def build_tool_call_recorder(settings: Settings, *, pool: Any = None) -> ToolCallRecorder | None:
    """按 settings 装配审计记录器；总开关关闭或后端未知时返回 None。"""
    if not settings.toolkit.call_log_enabled:
        return None
    backend = settings.checkpointer.backend
    if backend == "memory":
        return MemoryToolCallRecorder()
    if backend == "mysql":
        return MySqlToolCallRecorder(settings, pool=pool)
    logger.warning("toollog: unknown checkpointer backend %r; tool call audit disabled", backend)
    return None


__all__ = [
    "ARGS_MAX_CHARS",
    "ERROR_MAX_CHARS",
    "RESULT_MAX_CHARS",
    "MemoryToolCallRecorder",
    "MySqlToolCallRecorder",
    "ToolCallRecord",
    "ToolCallRecorder",
    "build_tool_call_recorder",
]
