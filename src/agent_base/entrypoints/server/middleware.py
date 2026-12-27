"""HTTP 中间件：限流与幂等键（WP1 条目 29/30/93）。

两者都是纯 ASGI 中间件（与 observability / body_limit 同款，避免
``BaseHTTPMiddleware`` 的额外任务开销），默认关闭（``RATE_LIMIT_ENABLED`` /
``IDEMPOTENCY_ENABLED=false``）：关闭时不挂载、零 Redis 往返。

- 限流：按认证主体 + 路由模板做令牌桶（Redis Lua 原子；Redis 缺席或故障按
  ``RATE_LIMIT_FAIL_OPEN`` 回退进程内或放行）；超限 429 + ``Retry-After``。
- 幂等：受保护路径的写请求带 ``Idempotency-Key`` 时先认证、再按主体命名空间
  ``SET NX EX`` 占位；重复键返回 409（处理中/已完成），完成后按 owner token
  条件写结果指针，5xx/429/异常按 owner token 条件释放占位；Redis 故障
  fail-open 且不写回。
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.routing import Match

from agent_base.core import redis_keys
from agent_base.entrypoints.server.auth import HmacHeaderAuth
from agent_base.extensions.metrics import SERVER_METRICS

logger = logging.getLogger(__name__)

_IDEMPOTENCY_KEY_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_LOCAL_MAX_ENTRIES = 4096


def _header(scope: Any, name: bytes) -> str:
    for key, value in scope.get("headers") or ():
        if key == name:
            return str(value.decode("latin-1"))
    return ""


def _resolve_settings(scope: Any, fallback: Any) -> Any:
    """优先取运行时 settings（lifespan 装配后的真实配置），否则用构造时快照。"""
    app = scope.get("app")
    state = getattr(app, "state", None)
    runtime = getattr(state, "runtime", None)
    settings = getattr(runtime, "settings", None)
    return settings if settings is not None else fallback


def _resolve_redis(scope: Any) -> Any:
    app = scope.get("app")
    state = getattr(app, "state", None)
    runtime = getattr(state, "runtime", None)
    return getattr(runtime, "redis", None)


async def _authenticate(scope: Any, settings: Any) -> str:
    """解析认证主体并缓存到 ASGI scope，供后续中间件与路由依赖复用。

    复用同一结果可避免带 nonce 的 HMAC 请求在中间件与路由各认证一次时
    被第二次误判为重放。
    """
    state = scope.setdefault("state", {})
    cached = state.get("auth_user_id")
    if isinstance(cached, str):
        return cached
    app = scope.get("app")
    backend = getattr(getattr(app, "state", None), "auth_backend", None)
    if backend is None:
        backend = HmacHeaderAuth()
    user_id = str(await backend.authenticate(Request(scope), settings))
    state["auth_user_id"] = user_id
    return user_id


async def _authenticate_or_respond(
    scope: Any, receive: Any, send: Any, settings: Any
) -> str | None:
    try:
        return await _authenticate(scope, settings)
    except HTTPException as exc:
        response = JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers or None,
        )
        await response(scope, receive, send)
        return None


def _route_template(scope: Any) -> str:
    """按实际路由模板归一化路径（替换 thread_id/file_id/node_id 等动态段）。"""
    app = scope.get("app")
    router = getattr(app, "router", None)
    routes = getattr(router, "routes", None) or getattr(app, "routes", ())
    for route in routes or ():
        path = getattr(route, "path", None)
        if not path:
            continue
        try:
            match, _ = route.matches(scope)
        except Exception:
            continue
        if match != Match.NONE:
            return str(path)
    return str(scope.get("path", ""))


class RateLimitMiddleware:
    """令牌桶限流（WP1 条目 29）：Redis 原子桶 + 进程内兜底。"""

    def __init__(self, app: Any, *, settings: Any, metrics: Any = None) -> None:
        self.app = app
        self._settings = settings
        self._metrics = metrics
        self._local: dict[str, tuple[float, float]] = {}

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = _resolve_settings(scope, self._settings)
        cfg = settings.rate_limit
        if not cfg.enabled:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not any(path.startswith(prefix) for prefix in cfg.protected_prefixes):
            await self.app(scope, receive, send)
            return
        user_id = await _authenticate_or_respond(scope, receive, send, settings)
        if user_id is None:
            return
        key = redis_keys.rate_limit(_route_template(scope), user_id)
        if not await self._allow(scope, cfg, key):
            SERVER_METRICS.inc("rate_limit_rejected_total")
            retry_after = max(1, math.ceil(60 / cfg.requests_per_minute))
            response = JSONResponse(
                status_code=429,
                content={"detail": "请求过于频繁，请稍后再试"},
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    async def _allow(self, scope: Any, cfg: Any, key: str) -> bool:
        rate = cfg.requests_per_minute / 60.0
        # 桶 TTL 至少覆盖从空桶回填到满桶的时间，避免过期重置提前恢复 burst。
        ttl_seconds = max(60, math.ceil(cfg.burst / rate)) if rate > 0 else 60
        redis = _resolve_redis(scope)
        if redis is not None:
            try:
                return bool(
                    await redis.rate_limit_allow(
                        key,
                        rate_per_second=rate,
                        burst=cfg.burst,
                        now=time.time(),
                        ttl_seconds=ttl_seconds,
                    )
                )
            except Exception:
                logger.warning(
                    "rate limit: Redis 不可用，按 fail_open=%s 回退", cfg.fail_open, exc_info=True
                )
                SERVER_METRICS.inc("rate_limit_redis_fallback_total")
                if not cfg.fail_open:
                    return False
        elif not cfg.fail_open:
            return False
        return self._allow_local(key, rate=rate, burst=cfg.burst)

    def _allow_local(self, key: str, *, rate: float, burst: int) -> bool:
        now = time.monotonic()
        tokens, ts = self._local.get(key, (float(burst), now))
        tokens = min(float(burst), tokens + max(0.0, now - ts) * rate)
        allowed = tokens >= 1.0
        if allowed:
            tokens -= 1.0
        self._local[key] = (tokens, now)
        if len(self._local) > 4096:
            oldest = min(self._local, key=lambda item: self._local[item][1])
            self._local.pop(oldest, None)
        return allowed


async def _buffer_body(
    receive: Callable[[], Awaitable[dict[str, Any]]],
) -> tuple[bytes, Callable[[], Awaitable[dict[str, Any]]]]:
    """读取并缓存请求体，返回可重放的 receive（幂等指纹需要完整 body）。"""
    chunks: list[bytes] = []
    first_non_request: dict[str, Any] | None = None
    while True:
        message = await receive()
        if message["type"] != "http.request":
            first_non_request = message
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    body = b"".join(chunks)
    sent_body = False
    sent_other = False

    async def replay() -> dict[str, Any]:
        nonlocal sent_body, sent_other
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        if first_non_request is not None and not sent_other:
            sent_other = True
            return first_non_request
        return await receive()

    return body, replay


class IdempotencyMiddleware:
    """``Idempotency-Key`` 幂等占位（WP1 条目 30/132）。"""

    def __init__(self, app: Any, *, settings: Any) -> None:
        self.app = app
        self._settings = settings
        self._local: dict[str, tuple[str, float]] = {}

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = _resolve_settings(scope, self._settings)
        cfg = settings.idempotency
        if not cfg.enabled:
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        if method not in _WRITE_METHODS:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not any(path.startswith(prefix) for prefix in cfg.protected_prefixes):
            await self.app(scope, receive, send)
            return
        raw_key = _header(scope, b"idempotency-key").strip()
        if not raw_key:
            await self.app(scope, receive, send)
            return
        if not _IDEMPOTENCY_KEY_RE.fullmatch(raw_key):
            response = JSONResponse(
                status_code=400,
                content={
                    "detail": (
                        "Idempotency-Key 非法：仅允许字母/数字/点/下划线/冒号/连字符，1-128 字符"
                    )
                },
            )
            await response(scope, receive, send)
            return
        user_id = await _authenticate_or_respond(scope, receive, send, settings)
        if user_id is None:
            return
        body, replay_receive = await _buffer_body(receive)
        fingerprint = hashlib.sha256(f"{method}\n{path}\n".encode() + body).hexdigest()
        key = redis_keys.idempotency(raw_key, user_id=user_id)
        redis = _resolve_redis(scope)
        ttl = cfg.ttl_seconds
        claimed, existing, pending = await self._claim(redis, key, fingerprint, ttl)
        if not claimed:
            SERVER_METRICS.inc("idempotency_conflicts_total")
            detail = (
                "该 Idempotency-Key 已完成，请勿重复提交"
                if existing.startswith("done:")
                else "该 Idempotency-Key 的请求正在处理中"
            )
            response = JSONResponse(status_code=409, content={"detail": detail})
            await response(scope, receive, send)
            return
        status = 0

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        try:
            await self.app(scope, replay_receive, send_wrapper)
        except BaseException:
            await self._release(redis, key, pending)
            raise
        if status >= 500 or status in (0, 429):
            await self._release(redis, key, pending)
        else:
            await self._complete(redis, key, pending, fingerprint, status, ttl)

    async def _claim(
        self, redis: Any, key: str, fingerprint: str, ttl: int
    ) -> tuple[bool, str, str | None]:
        pending = f"pending:{secrets.token_hex(16)}:{fingerprint}"
        if redis is not None:
            try:
                claimed = await redis.set_nx(key, pending, ttl_seconds=ttl)
            except Exception:
                logger.warning("idempotency: Redis 不可用，放行请求", exc_info=True)
                SERVER_METRICS.inc("idempotency_redis_fallback_total")
                return True, "", None
            if claimed:
                return True, "", pending
            try:
                existing = await redis.get(key) or ""
            except Exception:
                existing = ""
            return False, existing, None
        now = time.monotonic()
        self._sweep_local(now)
        entry = self._local.get(key)
        if entry is not None and entry[1] > now:
            return False, entry[0], None
        self._local[key] = (pending, now + ttl)
        return True, "", pending

    async def _complete(
        self,
        redis: Any,
        key: str,
        pending: str | None,
        fingerprint: str,
        status: int,
        ttl: int,
    ) -> None:
        if pending is None:
            return
        value = f"done:{fingerprint}:{status}"
        if redis is not None:
            try:
                updated = await redis.compare_and_set(key, pending, value, ttl_seconds=ttl)
            except Exception:
                logger.warning("idempotency: 结果指针写回失败（TTL 兜底过期）", exc_info=True)
                return
            if not updated:
                logger.warning("idempotency: 占位已过期或易主，跳过结果写回")
            return
        now = time.monotonic()
        self._sweep_local(now)
        entry = self._local.get(key)
        if entry is not None and entry[0] == pending:
            self._local[key] = (value, now + ttl)

    async def _release(self, redis: Any, key: str, pending: str | None) -> None:
        if pending is None:
            return
        if redis is not None:
            try:
                await redis.compare_and_delete(key, pending)
            except Exception:
                logger.warning("idempotency: 占位释放失败（TTL 兜底过期）", exc_info=True)
            return
        now = time.monotonic()
        self._sweep_local(now)
        entry = self._local.get(key)
        if entry is not None and entry[0] == pending:
            self._local.pop(key, None)

    def _sweep_local(self, now: float) -> None:
        """清理过期项；超容量时只淘汰已完成项，不驱逐仍在处理的占位。"""
        expired = [k for k, (_, expires_at) in self._local.items() if expires_at <= now]
        for key in expired:
            self._local.pop(key, None)
        overflow = len(self._local) - _LOCAL_MAX_ENTRIES
        if overflow <= 0:
            return
        done = sorted(
            ((k, v) for k, v in self._local.items() if v[0].startswith("done:")),
            key=lambda item: item[1][1],
        )
        for key, _ in done[:overflow]:
            self._local.pop(key, None)


__all__ = ["IdempotencyMiddleware", "RateLimitMiddleware"]
