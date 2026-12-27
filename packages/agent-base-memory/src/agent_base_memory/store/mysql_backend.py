"""MySQL 记忆表后端：aiomysql 连接池（锐评 #2——每操作建连在高负载下
开销显著；记忆读写是每轮一到两次的稳定流量，小池即可，池在首次操作时
惰性创建）。"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from agent_base_memory.store.ddl import _MYSQL_DDLS
from agent_base_memory.store.sql_base import _SqlMemoryStoreBase

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)


class MysqlMemoryStore(_SqlMemoryStoreBase):
    """MySQL 记忆表：aiomysql 连接池（锐评 #2——每操作建连在高负载下

    开销显著；记忆读写是每轮一到两次的稳定流量，小池即可，池在首次
    操作时惰性创建。
    """

    _PLACEHOLDER = "%s"
    _OPS_TIEBREAK = "seq DESC"
    _VERSIONS_TIEBREAK = "seq DESC"

    def __init__(self, settings: Settings, *, pool: Any = None) -> None:
        self._settings = settings
        self._pool: Any = pool
        self._owns_pool = pool is None
        self._table_ready = False

    async def _get_pool(self) -> Any:
        if self._pool is None:
            from agent_base.core.storage.mysql_pool import create_pool

            self._pool = await create_pool(self._settings, component="memory")
            self._owns_pool = True
        return self._pool

    async def _ensure_tables(self, cursor: Any) -> None:
        if self._table_ready:
            return
        for ddl in _MYSQL_DDLS:
            await cursor.execute(ddl)
        self._table_ready = True

    async def _execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        from agent_base.core.storage.mysql_pool import run_with_mysql_retry

        async def _op() -> int:
            pool = await self._get_pool()
            async with pool.acquire() as conn, conn.cursor() as cur:
                await self._ensure_tables(cur)
                await cur.execute(self._sql(sql), tuple(params))
                return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

        return await run_with_mysql_retry(_op, write=True)

    async def _fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        from agent_base.core.storage.mysql_pool import run_with_mysql_retry

        async def _op() -> list[tuple[Any, ...]]:
            pool = await self._get_pool()
            async with pool.acquire() as conn, conn.cursor() as cur:
                await self._ensure_tables(cur)
                await cur.execute(self._sql(sql), tuple(params))
                return list(await cur.fetchall())

        return await run_with_mysql_retry(_op)

    async def aclose(self) -> None:
        """归还并关闭自建连接池（注入的共享池由运行时统一关闭）。"""
        if self._pool is not None and self._owns_pool:
            from agent_base.core.storage.mysql_pool import close_pool

            await close_pool(self._pool)
            self._pool = None

    def _to_sql_ts(self, seconds: float) -> Any:
        # 会话时区固定 UTC（mysql_pool init_command）：写入 naive UTC。
        return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(tzinfo=None)

    def _from_sql_ts(self, value: Any) -> float:
        # pre-1970 的值在 Windows 上 timestamp() 抛 OSError 22（R4-6）：
        # 与基座 MySQL 后端同款兜底（当年只锁了 sqlite 路径）。
        try:
            dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except (TypeError, ValueError, OSError):
            logger.warning("mysql memory store: 无法解析时间戳 %r，按当前时间兜底", value)
            return time.time()
