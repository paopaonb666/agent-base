"""限流中间件（WP1 条目 29/93）：令牌桶、429 + Retry-After、降级口径。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_base.core.config import Settings
from agent_base.entrypoints.server.middleware import RateLimitMiddleware
from fakes import FakeRedisService


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "llm_api_key": "sk-test",
        "rate_limit_enabled": True,
        "rate_limit_requests_per_minute": 60,
        "rate_limit_burst": 2,
        "rate_limit_fail_open": True,
        "rate_limit_protected_prefixes": ["/v1/agents/"],
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _app(settings: Settings, redis: Any = None, *, auth_backend: Any = None) -> FastAPI:
    app = FastAPI()
    app.state.runtime = SimpleNamespace(settings=settings, redis=redis)
    if auth_backend is not None:
        app.state.auth_backend = auth_backend
    app.add_middleware(RateLimitMiddleware, settings=settings)

    @app.post("/v1/agents/chat/invoke")
    async def invoke() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/v1/agents/chat/threads/{thread_id}")
    async def thread(thread_id: str) -> dict[str, str]:
        return {"id": thread_id}

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    return app


def test_rate_limit_allows_burst_then_429() -> None:
    with TestClient(_app(_settings())) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 200
        assert client.post("/v1/agents/chat/invoke").status_code == 200
        resp = client.post("/v1/agents/chat/invoke")
        assert resp.status_code == 429
        assert resp.headers["Retry-After"] == "1"
        assert "请求过于频繁" in resp.json()["detail"]


def test_rate_limit_only_protects_configured_prefixes() -> None:
    with TestClient(_app(_settings(rate_limit_burst=1))) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 200
        assert client.post("/v1/agents/chat/invoke").status_code == 429
        for _ in range(5):
            assert client.get("/health").status_code == 200


def test_rate_limit_disabled_passthrough() -> None:
    with TestClient(_app(_settings(rate_limit_enabled=False, rate_limit_burst=1))) as client:
        for _ in range(5):
            assert client.post("/v1/agents/chat/invoke").status_code == 200


def test_rate_limit_redis_token_bucket_shared_across_workers() -> None:
    redis = FakeRedisService()
    settings = _settings(rate_limit_burst=1)
    with TestClient(_app(settings, redis)) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 200
        assert client.post("/v1/agents/chat/invoke").status_code == 429
    # 第二个 app 实例（模拟另一 worker）共享同一 Redis 桶：仍被限流。
    with TestClient(_app(settings, redis)) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 429


class _BrokenRedis:
    async def rate_limit_allow(self, *args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("redis down")


def test_rate_limit_redis_error_fail_open() -> None:
    with TestClient(_app(_settings(rate_limit_fail_open=True), _BrokenRedis())) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 200


def test_rate_limit_redis_error_fail_fast() -> None:
    with TestClient(_app(_settings(rate_limit_fail_open=False), _BrokenRedis())) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 429


def test_rate_limit_redis_absent_fail_fast_rejects() -> None:
    with TestClient(_app(_settings(rate_limit_fail_open=False), None)) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 429


def test_rate_limit_buckets_by_user() -> None:
    with TestClient(_app(_settings(rate_limit_burst=1))) as client:
        assert client.post("/v1/agents/chat/invoke", headers={"X-User-Id": "u1"}).status_code == 200
        assert client.post("/v1/agents/chat/invoke", headers={"X-User-Id": "u1"}).status_code == 429
        assert client.post("/v1/agents/chat/invoke", headers={"X-User-Id": "u2"}).status_code == 200


def test_rate_limit_uses_route_template_for_resource_ids() -> None:
    with TestClient(_app(_settings(rate_limit_burst=1))) as client:
        assert client.get("/v1/agents/chat/threads/t1").status_code == 200
        assert client.get("/v1/agents/chat/threads/t2").status_code == 429


def test_rate_limit_uses_auth_backend_identity() -> None:
    class _FixedAuth:
        async def authenticate(self, request: Any, settings: Any) -> str:
            return "alice"

    with TestClient(_app(_settings(rate_limit_burst=1), auth_backend=_FixedAuth())) as client:
        assert client.post("/v1/agents/chat/invoke", headers={"X-User-Id": "u1"}).status_code == 200
        assert client.post("/v1/agents/chat/invoke", headers={"X-User-Id": "u2"}).status_code == 429


def test_rate_limit_redis_ttl_covers_full_refill() -> None:
    class _RecordingRedis:
        def __init__(self) -> None:
            self.ttl_seconds = 0

        async def rate_limit_allow(self, key: str, **kwargs: Any) -> bool:
            self.ttl_seconds = int(kwargs["ttl_seconds"])
            return True

    redis = _RecordingRedis()
    settings = _settings(rate_limit_requests_per_minute=1, rate_limit_burst=10)
    with TestClient(_app(settings, redis)) as client:
        assert client.post("/v1/agents/chat/invoke").status_code == 200
    assert redis.ttl_seconds == 600
