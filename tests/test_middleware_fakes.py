"""WP0 条目 137：中间件测试替身（FakeMySQLPool / FakeTaskQueue / FakeRedis）的回归锁。"""

from __future__ import annotations

import pytest

from fakes import FakeMySQLPool, FakeRedis, FakeRedisService, FakeTaskQueue


async def test_fake_mysql_pool_acquire_release_and_metrics() -> None:
    pool = FakeMySQLPool(maxsize=2, minsize=1, name="core")
    assert pool.size == 0
    assert pool.freesize == 0
    assert pool.used == 0
    assert pool.waiters == 0

    pool.results.append([("row-1",), ("row-2",)])
    async with pool.acquire() as conn:
        assert pool.size == 1
        assert pool.used == 1
        assert pool.freesize == 0
        async with conn.cursor() as cur:
            await cur.execute("SELECT %s", (1,))
            rows = await cur.fetchall()
        assert rows == [("row-1",), ("row-2",)]
        await conn.commit()
    assert pool.used == 0
    assert pool.freesize == 1
    assert pool.acquire_count == 1
    assert pool.release_count == 1
    assert pool.commits == 1
    assert pool.executed == [("SELECT %s", (1,))]

    # 第二次 acquire 复用已有连接（size 不增长），直到 maxsize。
    async with pool.acquire() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 2")
        assert await cur.fetchone() is None
    assert pool.size == 1

    pool.close()
    await pool.wait_closed()
    assert pool.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        async with pool.acquire():
            pass


async def test_fake_mysql_pool_await_form_and_rollback() -> None:
    pool = FakeMySQLPool(maxsize=1)
    pool.results.append(("only-row",))
    conn = await pool.acquire()
    cur = await conn.cursor()
    await cur.execute("SELECT 1")
    assert await cur.fetchone() == ("only-row",)
    await conn.rollback()
    assert pool.rollbacks == 1
    await pool.release(conn)
    assert pool.used == 0


async def test_fake_mysql_pool_failure_injection() -> None:
    pool = FakeMySQLPool()
    pool.fail_acquire = ConnectionError("mysql down")
    with pytest.raises(ConnectionError, match="mysql down"):
        async with pool.acquire():
            pass
    pool.fail_acquire = None
    pool.fail_execute = RuntimeError("deadlock")
    async with pool.acquire() as conn, conn.cursor() as cur:
        with pytest.raises(RuntimeError, match="deadlock"):
            await cur.execute("UPDATE t SET x=1")


async def test_fake_task_queue_publish_and_failure() -> None:
    queue = FakeTaskQueue()
    mid = await queue.publish(
        "memory_capture",
        {"thread_id": "t1", "user_id": "u1"},
        headers={"request_id": "r1"},
    )
    assert mid == "fake-1"
    assert queue.task_types == ["memory_capture"]
    assert queue.published[0]["payload"] == {"thread_id": "t1", "user_id": "u1"}
    assert queue.published[0]["headers"] == {"request_id": "r1"}

    queue.fail_publish = ConnectionError("broker down")
    with pytest.raises(ConnectionError, match="broker down"):
        await queue.publish("ingest", {"file_id": "f1"})
    await queue.close()
    assert queue.closed is True


async def test_fake_redis_alias_shares_primitive_semantics() -> None:
    assert FakeRedis is FakeRedisService
    redis = FakeRedis(key_prefix="test:")
    assert await redis.set_nx("nonce:u1", "1", ttl_seconds=60) is True
    assert await redis.set_nx("nonce:u1", "1", ttl_seconds=60) is False
    token = await redis.acquire_lock("lock:run:t1", ttl_seconds=30, acquire_timeout_seconds=0)
    assert token is not None
    assert await redis.renew_lock("lock:run:t1", token, ttl_seconds=30) is True
    assert await redis.release_lock("lock:run:t1", token) is True
    assert await redis.get("nonce:u1") == "1"
