"""WP1 条目 27/28：run lock 分布式化 + 续租的回归锁。

覆盖：
- 进程内口径：互斥 / 释放后可再认领（Redis 缺席回退）；
- 分布式口径：两个调用方共享同一 Redis 时互斥、释放后可再认领；
- 续租：短 TTL 下后台续租延长锁过期时间，长流不被第二个 worker 进入；
- 续租失败（锁已易主）停止续租；
- Redis 故障回退进程内锁；
- ``core/redis_keys.py`` 键命名规范。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent_base.core import redis_keys
from agent_base.entrypoints.server.sse import (
    RUN_LOCK_TTL_SECONDS,
    RunLock,
    RunLockUnavailable,
    acquire_run_lock,
)
from fakes import FakeRedisService


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _BrokenRedis:
    """acquire_lock 抛连接错误的 Redis 替身（故障回退测试）。"""

    def __init__(self) -> None:
        self.release_calls = 0

    async def acquire_lock(self, key: str, **kwargs: Any) -> str | None:
        raise ConnectionError("redis down")

    async def release_lock(self, key: str, token: str) -> bool:
        self.release_calls += 1
        return True


async def test_local_run_lock_exclusion_and_release() -> None:
    """Redis 缺席：进程内互斥，释放后可再认领。"""
    lock = await acquire_run_lock("chat:local-1")
    assert lock is not None
    assert lock.distributed is False
    assert await acquire_run_lock("chat:local-1") is None
    await lock.release()
    again = await acquire_run_lock("chat:local-1")
    assert again is not None
    await again.release()


async def test_distributed_run_lock_exclusion_and_release() -> None:
    """Redis 在场：分布式锁互斥（模拟多 worker 共享同一 Redis）。"""
    redis = FakeRedisService()
    lock = await acquire_run_lock("chat:dist-1", redis=redis)
    assert lock is not None
    assert lock.distributed is True
    assert await redis.get(redis_keys.run_lock("chat:dist-1")) is not None
    # 第二个 worker（同一 Redis）拿不到锁 → 409。
    assert await acquire_run_lock("chat:dist-1", redis=redis) is None
    await lock.release()
    assert await redis.get(redis_keys.run_lock("chat:dist-1")) is None
    again = await acquire_run_lock("chat:dist-1", redis=redis)
    assert again is not None
    await again.release()


async def test_run_lock_renewal_extends_ttl() -> None:
    """短 TTL 下后台续租延长过期时间（长流不被第二个 worker 进入）。"""
    clock = _Clock()
    redis = FakeRedisService(clock=clock)
    lock = await acquire_run_lock("chat:renew-1", redis=redis, ttl_seconds=30, renew_interval=0.02)
    assert lock is not None
    key = redis._k(redis_keys.run_lock("chat:renew-1"))
    assert redis._expiry[key] == pytest.approx(130.0)
    # 时间推进到原 TTL 之后：续租任务应已把过期时间刷新到 clock + 30。
    clock.now = 125.0
    await asyncio.sleep(0.08)
    assert redis._expiry[key] == pytest.approx(155.0)
    assert lock.renewing is True
    # 另一个 worker 仍进不来。
    assert await acquire_run_lock("chat:renew-1", redis=redis) is None
    await lock.release()
    assert lock.renewing is False
    assert await redis.get(redis_keys.run_lock("chat:renew-1")) is None


async def test_run_lock_renewal_stops_when_lock_lost() -> None:
    """锁已易主（续租返回 False）时停止续租，不无限重试。"""
    clock = _Clock()
    redis = FakeRedisService(clock=clock)
    lock = await acquire_run_lock("chat:lost-1", redis=redis, ttl_seconds=30, renew_interval=0.02)
    assert lock is not None
    # 模拟 TTL 过期后锁被删除/接管。
    await redis.delete(redis_keys.run_lock("chat:lost-1"))
    await asyncio.sleep(0.08)
    assert lock.renewing is False
    assert lock.lost.is_set()
    await lock.release()


async def test_run_lock_watchdog_marks_lost_at_ttl_without_renewal() -> None:
    """续租失败时看门狗在 TTL 到点即置 lost，不等待下一个心跳。"""

    class _BrokenRenewRedis(FakeRedisService):
        async def renew_lock(self, key: str, token: str, *, ttl_seconds: int) -> bool:
            raise ConnectionError("redis down")

    redis = _BrokenRenewRedis()
    lock = await acquire_run_lock(
        "chat:watch-1", redis=redis, ttl_seconds=0.05, renew_interval=0.01
    )
    assert lock is not None
    await asyncio.sleep(0.15)
    assert lock.lost.is_set()
    await lock.release()


async def test_run_lock_cancellation_releases_local_gate() -> None:
    """Redis 获取期间被取消时释放本地门，后续请求不会永久 409。"""

    class _CancelledRedis:
        async def acquire_lock(self, key: str, **kwargs: Any) -> str | None:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await acquire_run_lock("chat:cancel-1", redis=_CancelledRedis())  # type: ignore[arg-type]
    lock = await acquire_run_lock("chat:cancel-1")
    assert lock is not None
    await lock.release()


async def test_run_lock_redis_failure_rejects_and_releases_local_gate() -> None:
    """Redis 故障时拒绝请求（不静默降级），并释放已拿到的进程内门。"""
    broken = _BrokenRedis()
    with pytest.raises(RunLockUnavailable):
        await acquire_run_lock("chat:fallback-1", redis=broken)  # type: ignore[arg-type]
    # 本地门已释放：Redis 缺席时可正常认领。
    lock = await acquire_run_lock("chat:fallback-1")
    assert lock is not None
    assert lock.distributed is False
    await lock.release()


async def test_distributed_run_lock_holds_local_gate() -> None:
    """Redis 锁被删除/恢复窗口内，同进程仍由本地门互斥。"""
    redis = FakeRedisService()
    lock = await acquire_run_lock("chat:gate-1", redis=redis)
    assert lock is not None
    await redis.delete(redis_keys.run_lock("chat:gate-1"))
    assert await acquire_run_lock("chat:gate-1", redis=redis) is None
    await lock.release()
    again = await acquire_run_lock("chat:gate-1", redis=redis)
    assert again is not None
    await again.release()


async def test_run_lock_release_is_idempotent() -> None:
    redis = FakeRedisService()
    lock = await acquire_run_lock("chat:idem-1", redis=redis)
    assert lock is not None
    await lock.release()
    await lock.release()
    assert await redis.get(redis_keys.run_lock("chat:idem-1")) is None


def test_run_lock_defaults() -> None:
    assert RUN_LOCK_TTL_SECONDS == 60
    lock = RunLock(thread_id="chat:x")
    assert lock.distributed is False
    assert lock.renewing is False


def test_redis_keys_naming() -> None:
    """条目 38：键命名规范集中定义（与既有调用点格式一致）。"""
    assert redis_keys.nonce("u1", "n1") == "nonce:u1:n1"
    assert redis_keys.run_lock("chat:t1") == "lock:run:chat:t1"
    assert redis_keys.tree_lock("chat:t1") == "lock:tree:chat:t1"
    assert redis_keys.snapshot("u1", "chat", "chat:t1") == "snap:chat:t1/u1/chat"
    assert redis_keys.snapshot("u1", "chat", "chat:t1", "n9") == "snap:chat:t1/u1/chat/n9"
    assert redis_keys.sse_channel("chat:t1") == "sse:chat:t1"
    assert redis_keys.embedding("bge-m3", "abc") == "emb:bge-m3:abc"
    assert redis_keys.rate_limit("invoke", "u1") == "rl:invoke:u1"
    assert redis_keys.idempotency("k1") == "idem:k1"
