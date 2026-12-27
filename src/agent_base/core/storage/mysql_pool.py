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

import asyncio
from collections.abc import Awaitable, Callable, Sized
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

T = TypeVar("T")

# 瞬时错误码（WP2 条目 22）：死锁 / 锁等待超时 / 连接断开。
_RETRYABLE_MYSQL_ERRNOS: frozenset[int] = frozenset({1213, 1205, 2006, 2013})
_WRITE_RETRYABLE_MYSQL_ERRNOS: frozenset[int] = frozenset({1213, 1205})

# 进程内池登记表：id(pool) -> (组件名, pool)。/metrics 从活跃池采集指标。
_POOLS: dict[int, tuple[str, Any]] = {}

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
    pool = await aiomysql.create_pool(**kwargs)
    _POOLS[id(pool)] = (component, pool)
    return pool


def register_pool(component: str, pool: Any) -> None:
    """登记池供 /metrics 采集（测试替身也可登记）。"""
    _POOLS[id(pool)] = (component, pool)


def unregister_pool(pool: Any) -> None:
    _POOLS.pop(id(pool), None)


def render_pool_metrics() -> str:
    """渲染 ``mysql_pool_*{pool=...}``（WP2 条目 4）；无活跃池输出空串。

    同组件多池按组件聚合（避免 Prometheus 重复 label 集）。
    """
    stats: dict[str, list[int]] = {}
    for component, pool in list(_POOLS.values()):
        if getattr(pool, "closed", False):
            continue
        size = int(getattr(pool, "size", 0) or 0)
        freesize = int(getattr(pool, "freesize", 0) or 0)
        maxsize = int(getattr(pool, "maxsize", 0) or 0)
        waiters = getattr(pool, "_waiters", None)
        if waiters is None:
            waiters = getattr(pool, "waiters", 0)
        if isinstance(waiters, int):
            waiting = waiters
        elif isinstance(waiters, Sized):
            waiting = len(waiters)
        else:
            waiting = 0
        bucket = stats.setdefault(component, [0, 0, 0, 0])
        bucket[0] += size
        bucket[1] += freesize
        bucket[2] += maxsize
        bucket[3] += waiting
    lines: list[str] = []
    for component, (size, freesize, maxsize, waiting) in sorted(stats.items()):
        lines.append(f'mysql_pool_size{{pool="{component}"}} {size}')
        lines.append(f'mysql_pool_freesize{{pool="{component}"}} {freesize}')
        lines.append(f'mysql_pool_used{{pool="{component}"}} {max(0, size - freesize)}')
        lines.append(f'mysql_pool_maxsize{{pool="{component}"}} {maxsize}')
        lines.append(f'mysql_pool_waiters{{pool="{component}"}} {waiting}')
    return ("\n".join(lines) + "\n") if lines else ""


def is_retryable_mysql_error(exc: BaseException, *, write: bool = False) -> bool:
    """判断是否瞬时 MySQL 错误（WP2 条目 22）。"""
    code = exc.args[0] if exc.args else None
    if not isinstance(code, int):
        return False
    return code in (_WRITE_RETRYABLE_MYSQL_ERRNOS if write else _RETRYABLE_MYSQL_ERRNOS)


async def run_with_mysql_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    write: bool = False,
    attempts: int = 3,
    base_delay: float = 0.05,
) -> T:
    """有限重试瞬时 MySQL 错误（指数退避）；非瞬时错误立即抛出。

    写路径只重试死锁/锁等待（事务未提交，重试安全）；连接断开类错误
    只对读路径重试（写可能已在服务端提交，避免重复写）。
    """
    last: BaseException | None = None
    for attempt in range(max(1, attempts)):
        try:
            return await operation()
        except Exception as exc:
            if not is_retryable_mysql_error(exc, write=write) or attempt >= attempts - 1:
                raise
            last = exc
            await asyncio.sleep(base_delay * (2**attempt))
    assert last is not None  # pragma: no cover - 循环内必然 return/raise
    raise last


async def close_pool(pool: Any) -> None:
    """关闭池并等待连接回收（幂等；None 安全）。"""
    if pool is None:
        return
    unregister_pool(pool)
    pool.close()
    await pool.wait_closed()


__all__ = [
    "DEFAULT_POOL_SIZES",
    "close_pool",
    "create_pool",
    "is_retryable_mysql_error",
    "register_pool",
    "render_pool_metrics",
    "resolve_pool_size",
    "resolve_shared_pool_size",
    "run_with_mysql_retry",
    "unregister_pool",
]
