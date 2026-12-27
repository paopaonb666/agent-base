"""MySQL 基座表后端：aiomysql 小连接池（与记忆池相互独立）。"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from agent_base.core.storage.ddl import _MYSQL_DDLS
from agent_base.core.storage.sql_base import _CoreSqlStoreBase

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# 线程索引/计划快照是低频读写（每轮一到两次），小池足够；与记忆池分开
# 是为了让"关掉记忆"的部署不必为记忆流量付费。
_CORE_POOL_SIZE = 2


class CoreMysqlStore(_CoreSqlStoreBase):
    """MySQL 基座表：aiomysql 连接池，首次操作时惰性建池建表。

    ``pool`` 可注入共享池（``AgentRuntime.mysql_pool``）；未注入时经
    ``core.storage.mysql_pool.create_pool`` 自建（默认大小沿用
    ``_CORE_POOL_SIZE``，可由 ``MYSQL_POOL_*`` 覆盖）。
    """

    _PLACEHOLDER = "%s"

    def __init__(self, settings: Settings, *, pool: Any = None) -> None:
        self._settings = settings
        self._pool: Any = pool
        self._owns_pool = pool is None
        self._table_ready = False

    async def _get_pool(self) -> Any:
        if self._pool is None:
            from pymysql.constants import CLIENT  # type: ignore[import-untyped]

            from agent_base.core.storage.mysql_pool import create_pool

            # MySQL 的 UPDATE 默认回报"实际改动的行数"——值没变的更新算 0。
            # update_node_meta 据此判"节点是否存在"：同值再收藏一次会被
            # 误判成不存在（路由 404），set_nodes_deleted 的计数也偏小。
            # FOUND_ROWS 让它回报"匹配到的行数"，与内存后端
            # 同口径（DELETE / INSERT 的行数不受此标志影响）。
            self._pool = await create_pool(
                self._settings, component="core", client_flag=CLIENT.FOUND_ROWS
            )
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
        if self._pool is not None and self._owns_pool:
            from agent_base.core.storage.mysql_pool import close_pool

            await close_pool(self._pool)
            self._pool = None

    def _to_sql_ts(self, seconds: float) -> Any:
        # 会话时区固定 UTC（mysql_pool init_command）：写入 naive UTC。
        return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(tzinfo=None)

    def _from_sql_ts(self, value: Any) -> float:
        # pre-1970 的值在 Windows 上 timestamp() 抛 OSError 22（R4-6）：
        # MySQL 后端同样兜底（sqlite 版当年补过 except OSError，这里是
        # 同一缺陷在 MySQL 路径的复发——当年只锁了 sqlite 路径）。
        try:
            dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except (TypeError, ValueError, OSError):
            logger.warning("mysql core store: 无法解析时间戳 %r，按当前时间兜底", value)
            return time.time()
