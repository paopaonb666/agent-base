"""MySQL 连接池工厂（WP2 条目 1/3/21）：统一建池参数与生命周期。

各组件（core store / toollog / memory / filestore）通过 ``create_pool``
建池；池大小解析优先级：组件级覆盖（``MYSQL_POOL_<COMPONENT>_SIZE``）>
统一上限（``MYSQL_POOL_SIZE``）> 组件既有默认（core 2 / toollog 4 /
memory 5 / filestore 2）。连接参数显式 ``charset="utf8mb4"`` 与
``time_zone="+00:00"``（与 ``_to_sql_ts`` 口径一致）。

共享池：``create_runtime`` 在 mysql 后端下建一个共享池注入各 store
（``AgentRuntime.mysql_pool``），由运行时统一关闭；未注入时各 store
仍可经本工厂惰性自建（测试 / 独立使用场景）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

# 各组件既有默认池大小（MYSQL_POOL_SIZE=0 且无组件级覆盖时沿用）。
DEFAULT_POOL_SIZES: dict[str, int] = {
    "core": 2,
    "toollog": 4,
    "memory": 5,
    "filestore": 2,
}


def resolve_pool_size(settings: Settings, component: str) -> int:
    """解析组件池大小：组件级覆盖 > MYSQL_POOL_SIZE > 组件既有默认。"""
    pool = settings.mysql_pool
    override = {
        "core": pool.core_size,
        "toollog": pool.toollog_size,
        "memory": pool.memory_size,
        "filestore": pool.filestore_size,
    }.get(component, 0)
    if override > 0:
        return override
    if pool.size > 0:
        return pool.size
    if component == "memory":
        # 兼容既有 MEMORY_MYSQL_POOL_SIZE（默认 5）。
        return max(1, settings.memory.mysql_pool_size)
    return DEFAULT_POOL_SIZES.get(component, 2)


def resolve_shared_pool_size(settings: Settings) -> int:
    """统一共享池上限：MYSQL_POOL_SIZE 非 0 时用它，否则为各组件默认之和。"""
    if settings.mysql_pool.size > 0:
        return settings.mysql_pool.size
    return sum(resolve_pool_size(settings, name) for name in DEFAULT_POOL_SIZES)


async def create_pool(
    settings: Settings,
    *,
    component: str,
    maxsize: int | None = None,
    minsize: int | None = None,
    autocommit: bool = True,
    pool_recycle: int = 3600,
    client_flag: int = 0,
) -> Any:
    """按统一参数建 aiomysql 池（惰性调用方负责首次操作时建池）。"""
    import aiomysql  # type: ignore[import-untyped]

    cp = settings.checkpointer
    pool_cfg = settings.mysql_pool
    resolved_max = max(
        1, maxsize if maxsize is not None else resolve_pool_size(settings, component)
    )
    resolved_min = minsize if minsize is not None else min(pool_cfg.min_size, resolved_max)
    kwargs: dict[str, Any] = {
        "host": cp.mysql_host,
        "port": cp.mysql_port,
        "user": cp.mysql_user,
        "password": cp.mysql_password.get_secret_value(),
        "db": cp.mysql_database,
        "minsize": max(0, resolved_min),
        "maxsize": resolved_max,
        "autocommit": autocommit,
        "charset": "utf8mb4",
        # pymysql/aiomysql 没有 time_zone 形参：用 init_command 显式设会话时区
        # （与 _to_sql_ts 的 UTC 口径一致，避免服务器默认时区差异）。
        "init_command": "SET time_zone = '+00:00'",
        "connect_timeout": pool_cfg.connect_timeout_seconds,
        "pool_recycle": pool_recycle,
    }
    if client_flag:
        kwargs["client_flag"] = client_flag
    return await aiomysql.create_pool(**kwargs)


async def close_pool(pool: Any) -> None:
    """关闭池并等待连接回收（幂等；None 安全）。"""
    if pool is None:
        return
    pool.close()
    await pool.wait_closed()


__all__ = [
    "DEFAULT_POOL_SIZES",
    "close_pool",
    "create_pool",
    "resolve_pool_size",
    "resolve_shared_pool_size",
]
