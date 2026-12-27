"""embedding 查询缓存下沉 Redis（WP1 条目 31/39/40/111）。"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Sequence

from agent_base.core import redis_keys
from agent_base.core.config import Settings
from agent_base_memory.embeddings import CachedEmbedding, build_embedding_client
from fakes import FakeRedisService


class _Inner:
    dims: int | None = 2

    def __init__(self, *, delay: float = 0.0) -> None:
        self.calls: list[list[str]] = []
        self.delay = delay

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        self.calls.append(list(texts))
        if self.delay:
            await asyncio.sleep(self.delay)
        return [[0.1, 0.2] for _ in texts]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def test_redis_hit_skips_inner_call_across_workers() -> None:
    redis = FakeRedisService()
    inner1 = _Inner()
    cache1 = CachedEmbedding(inner1, model="m", redis=redis)
    assert await cache1.embed(["hello"]) == [[0.1, 0.2]]
    assert len(inner1.calls) == 1
    key = redis_keys.embedding("m", _digest("hello"))
    assert await redis.get(key) is not None

    # 第二个实例（模拟另一 worker）本地 LRU 为空，命中 Redis 后不再回源。
    inner2 = _Inner()
    cache2 = CachedEmbedding(inner2, model="m", redis=redis)
    assert await cache2.embed(["hello"]) == [[0.1, 0.2]]
    assert inner2.calls == []
    assert cache2.redis_hits == 1
    assert cache2.hits == 1


async def test_redis_write_ttl_has_jitter() -> None:
    redis = FakeRedisService()
    cache = CachedEmbedding(_Inner(), model="m", redis=redis, redis_ttl_seconds=1000.0)
    await cache.embed(["jitter"])
    key = redis._k(redis_keys.embedding("m", _digest("jitter")))
    ttl = redis._expiry[key] - redis._clock()
    assert 900.0 <= ttl <= 1100.0


async def test_redis_failure_falls_back_to_inner() -> None:
    class _BrokenRedis:
        async def get(self, key: str) -> str | None:
            raise RuntimeError("redis down")

        async def set_ex(self, key: str, value: str, *, ttl_seconds: int) -> None:
            raise RuntimeError("redis down")

        async def set_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
            raise RuntimeError("redis down")

        async def delete(self, *keys: str) -> int:
            raise RuntimeError("redis down")

    inner = _Inner()
    cache = CachedEmbedding(inner, model="m", redis=_BrokenRedis())
    assert await cache.embed(["hello"]) == [[0.1, 0.2]]
    assert len(inner.calls) == 1
    assert cache.redis_errors > 0


async def test_redis_lock_error_skips_polling() -> None:
    class _LockErrorRedis:
        def __init__(self) -> None:
            self.get_calls = 0

        async def get(self, key: str) -> str | None:
            self.get_calls += 1
            return None

        async def set_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
            raise RuntimeError("redis down")

        async def set_ex(self, key: str, value: str, *, ttl_seconds: int) -> None:
            raise RuntimeError("redis down")

        async def delete(self, *keys: str) -> int:
            raise RuntimeError("redis down")

    redis = _LockErrorRedis()
    inner = _Inner()
    cache = CachedEmbedding(inner, model="m", redis=redis)
    assert await cache.embed(["hello"]) == [[0.1, 0.2]]
    assert len(inner.calls) == 1
    assert redis.get_calls == 1


async def test_redis_stampede_lock_prevents_duplicate_fetch() -> None:
    redis = FakeRedisService()
    inner1 = _Inner(delay=0.02)
    inner2 = _Inner(delay=0.02)
    cache1 = CachedEmbedding(inner1, model="m", redis=redis)
    cache2 = CachedEmbedding(inner2, model="m", redis=redis)
    results = await asyncio.gather(cache1.embed(["same"]), cache2.embed(["same"]))
    assert results == [[[0.1, 0.2]], [[0.1, 0.2]]]
    assert len(inner1.calls) + len(inner2.calls) == 1


async def test_build_embedding_client_wires_redis() -> None:
    redis = FakeRedisService()
    settings = Settings(
        _env_file=None,
        llm_api_key="sk-test",
        memory_embedding_api_key="sk-" + "embed",
    )
    client = build_embedding_client(settings, redis=redis)
    assert isinstance(client, CachedEmbedding)
    assert client._redis is redis
