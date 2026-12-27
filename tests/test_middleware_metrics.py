"""WP1 指标（条目 35/36/45/47/48）：渲染、封闭枚举与 RedisService 埋点。"""

from __future__ import annotations

from typing import Any

import pytest

from agent_base.core.config import RedisSettings
from agent_base.extensions.metrics import (
    CacheMetrics,
    LockMetrics,
    RedisMetrics,
    ServerMetrics,
)
from agent_base.extensions.redissvc import RedisService


def test_cache_metrics_render_and_closed_set() -> None:
    metrics = CacheMetrics()
    metrics.hit("embedding")
    metrics.miss("embedding")
    metrics.error("snapshot")
    rendered = metrics.render()
    assert 'cache_hits_total{cache="embedding"} 1' in rendered
    assert 'cache_misses_total{cache="embedding"} 1' in rendered
    assert 'cache_errors_total{cache="snapshot"} 1' in rendered
    with pytest.raises(ValueError, match="unknown cache"):
        metrics.hit("unknown")


def test_redis_metrics_render_ok_and_error() -> None:
    metrics = RedisMetrics()
    metrics.observe("get", 0.001, ok=True)
    metrics.observe("get", 0.002, ok=False)
    rendered = metrics.render()
    assert 'redis_commands_total{cmd="get",status="ok"} 1' in rendered
    assert 'redis_commands_total{cmd="get",status="error"} 1' in rendered
    assert 'redis_command_duration_seconds_count{cmd="get"} 2' in rendered
    with pytest.raises(ValueError, match="unknown redis command"):
        metrics.observe("flushall", 0.001)


def test_lock_metrics_render_wait_hold_timeout() -> None:
    metrics = LockMetrics()
    metrics.observe_wait("tree", 0.01)
    metrics.observe_hold("tree", 0.2)
    metrics.timeout("run")
    rendered = metrics.render()
    assert 'lock_wait_seconds_count{lock="tree"} 1' in rendered
    assert 'lock_hold_seconds_count{lock="tree"} 1' in rendered
    assert 'lock_timeouts_total{lock="run"} 1' in rendered
    with pytest.raises(ValueError, match="unknown lock"):
        metrics.timeout("other")


def test_server_metrics_render_and_closed_set() -> None:
    metrics = ServerMetrics()
    metrics.inc("sse_mirror_dropped_total")
    metrics.inc("auth_nonce_replay_total", 2)
    rendered = metrics.render()
    assert "sse_mirror_dropped_total 1" in rendered
    assert "auth_nonce_replay_total 2" in rendered
    with pytest.raises(ValueError, match="unknown server counter"):
        metrics.inc("nope")


class _StubScript:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[Any, Any]] = []

    async def __call__(self, *, keys: Any, args: Any) -> Any:
        self.calls.append((keys, args))
        return self.result


class _StubPipeline:
    def __init__(self) -> None:
        self.ops: list[tuple[str, Any]] = []

    def get(self, key: str) -> _StubPipeline:
        self.ops.append(("get", key))
        return self

    def set(self, key: str, value: str, **kwargs: Any) -> _StubPipeline:
        self.ops.append(("set", (key, value, kwargs)))
        return self

    def delete(self, *keys: str) -> _StubPipeline:
        self.ops.append(("delete", keys))
        return self

    async def execute(self) -> list[Any]:
        return ["v", True]


class _StubClient:
    def __init__(self) -> None:
        self.scripts: list[_StubScript] = []
        self.pipe = _StubPipeline()

    async def get(self, key: str) -> str:
        return "v"

    async def set(self, key: str, value: str, **kwargs: Any) -> bool:
        return True

    async def delete(self, *keys: str) -> int:
        return len(keys)

    async def publish(self, channel: str, message: str) -> int:
        return 1

    def register_script(self, script: str) -> _StubScript:
        stub = _StubScript(1)
        self.scripts.append(stub)
        return stub

    def pipeline(self) -> _StubPipeline:
        return self.pipe


async def test_redis_service_instruments_commands() -> None:
    client = _StubClient()
    service = RedisService(client, settings=RedisSettings())
    assert await service.get("k") == "v"
    await service.set_ex("k", "v", ttl_seconds=5)
    assert await service.set_nx("k", "v", ttl_seconds=5) is True
    assert await service.delete("k") == 1
    assert await service.publish("ch", "msg") == 1
    token = await service.acquire_lock("lock", ttl_seconds=5, acquire_timeout_seconds=0.0)
    assert token is not None
    assert await service.release_lock("lock", token) is True
    assert await service.renew_lock("lock", token, ttl_seconds=5) is True
    assert (
        await service.rate_limit_allow("rl", rate_per_second=1.0, burst=2, now=1.0, ttl_seconds=60)
        is True
    )
    result = await service.pipeline().get("a").set_ex("b", "v", ttl_seconds=5).execute()
    assert result == ["v", True]
    rendered = RedisMetrics().render()  # 独立实例只验证渲染；全局实例见下
    assert rendered == ""
    from agent_base.extensions.metrics import REDIS_METRICS

    global_rendered = REDIS_METRICS.render()
    for cmd in ("get", "set_ex", "set_nx", "delete", "publish", "acquire_lock", "release_lock"):
        assert f'redis_commands_total{{cmd="{cmd}",status="ok"}}' in global_rendered
    assert 'redis_commands_total{cmd="pipeline",status="ok"}' in global_rendered
