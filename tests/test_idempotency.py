"""幂等键中间件（WP1 条目 30/132）：占位、409 冲突、失败释放、降级。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_base.core.config import Settings
from agent_base.entrypoints.server.middleware import IdempotencyMiddleware
from fakes import FakeRedisService


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "llm_api_key": "sk-test",
        "idempotency_enabled": True,
        "idempotency_ttl_seconds": 60,
        "idempotency_protected_prefixes": ["/v1/agents/"],
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _app(settings: Settings, redis: Any = None, *, status: int = 200) -> tuple[FastAPI, list[int]]:
    calls: list[int] = []
    app = FastAPI()
    app.state.runtime = SimpleNamespace(settings=settings, redis=redis)
    app.add_middleware(IdempotencyMiddleware, settings=settings)

    @app.post("/v1/agents/chat/invoke")
    async def invoke() -> dict[str, int]:
        calls.append(1)
        if status >= 400:
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=status, content={"detail": "boom"})  # type: ignore[return-value]
        return {"ok": len(calls)}

    return app, calls


def test_idempotency_duplicate_key_returns_409() -> None:
    app, calls = _app(_settings())
    with TestClient(app) as client:
        first = client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"})
        assert first.status_code == 200
        second = client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"})
        assert second.status_code == 409
        assert "已完成" in second.json()["detail"]
        assert len(calls) == 1
        third = client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k2"})
        assert third.status_code == 200
        assert len(calls) == 2


def test_idempotency_without_header_passes_through() -> None:
    app, calls = _app(_settings())
    with TestClient(app) as client:
        for _ in range(3):
            assert client.post("/v1/agents/chat/invoke").status_code == 200
        assert len(calls) == 3


def test_idempotency_disabled_passthrough() -> None:
    app, calls = _app(_settings(idempotency_enabled=False))
    with TestClient(app) as client:
        for _ in range(3):
            assert (
                client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
                == 200
            )
        assert len(calls) == 3


def test_idempotency_invalid_key_rejected() -> None:
    app, calls = _app(_settings())
    with TestClient(app) as client:
        resp = client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "bad key!"})
        assert resp.status_code == 400
        assert len(calls) == 0


def test_idempotency_server_error_releases_placeholder() -> None:
    app, calls = _app(_settings(), status=500)
    with TestClient(app) as client:
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 500
        )
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 500
        )
        assert len(calls) == 2


def test_idempotency_redis_shared_across_workers() -> None:
    redis = FakeRedisService()
    settings = _settings()
    app1, calls1 = _app(settings, redis)
    with TestClient(app1) as client:
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 200
        )
    app2, calls2 = _app(settings, redis)
    with TestClient(app2) as client:
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 409
        )
    assert len(calls1) == 1
    assert len(calls2) == 0


class _BrokenRedis:
    async def set_nx(self, *args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("redis down")


def test_idempotency_redis_error_fail_open() -> None:
    app, calls = _app(_settings(), _BrokenRedis())
    with TestClient(app) as client:
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 200
        )
        assert len(calls) == 1


def test_idempotency_keys_are_namespaced_by_authenticated_user() -> None:
    redis = FakeRedisService()
    app, calls = _app(_settings(), redis)
    with TestClient(app) as client:
        assert (
            client.post(
                "/v1/agents/chat/invoke",
                headers={"Idempotency-Key": "k1", "X-User-Id": "u1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/agents/chat/invoke",
                headers={"Idempotency-Key": "k1", "X-User-Id": "u2"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/agents/chat/invoke",
                headers={"Idempotency-Key": "k1", "X-User-Id": "u1"},
            ).status_code
            == 409
        )
    assert len(calls) == 2


def test_idempotency_429_releases_placeholder() -> None:
    app, calls = _app(_settings(), status=429)
    with TestClient(app) as client:
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 429
        )
        assert (
            client.post("/v1/agents/chat/invoke", headers={"Idempotency-Key": "k1"}).status_code
            == 429
        )
    assert len(calls) == 2


async def test_idempotency_expired_owner_cannot_release_new_claim() -> None:
    now = [0.0]
    redis = FakeRedisService(clock=lambda: now[0])
    middleware = IdempotencyMiddleware(None, settings=_settings())
    key = "idem:u1:k1"
    ok, _, first = await middleware._claim(redis, key, "fp", 10)
    assert ok and first is not None
    now[0] = 11.0
    ok, _, second = await middleware._claim(redis, key, "fp", 10)
    assert ok and second is not None and second != first
    await middleware._release(redis, key, first)
    assert await redis.get(key) == second
    await middleware._complete(redis, key, first, "fp", 200, 10)
    assert await redis.get(key) == second
    await middleware._complete(redis, key, second, "fp", 200, 10)
    assert (await redis.get(key) or "").startswith("done:")


def test_idempotency_local_sweep_prunes_expired_but_keeps_active() -> None:
    middleware = IdempotencyMiddleware(None, settings=_settings())
    middleware._local["idem:u1:old"] = ("done:x:200", 1.0)
    middleware._local["idem:u1:active"] = ("pending:t:fp", 100.0)
    middleware._sweep_local(2.0)
    assert "idem:u1:old" not in middleware._local
    assert "idem:u1:active" in middleware._local
