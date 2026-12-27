"""FastAPI + SSE 服务入口（H1 拆分后的包形态）。

运行::

    uvicorn agent_base.entrypoints.server:app --reload

对外契约与拆分前的单文件 ``server.py`` 完全一致；内部按关注点分层：

- ``auth``      —— 可插拔身份后端（``AuthBackend`` + 默认 HMAC 头实现）
- ``deps``      —— 路由共享依赖（runtime / 指标 / 统一身份依赖）
- ``serializers`` —— 消息序列化与图片内容嗅探
- ``sse``       —— SSE 生产者 / 心跳 / 事件流 / 记忆形成钩子
- ``background`` —— 后台任务助手（持引用 + 异常落日志，H4）
- ``routes/``   —— agents（对话与线程）/ files / system 三个 ``APIRouter``；
  记忆管理面（/v1/memory）随记忆包迁出，这里按 entry point 挂载；
  路由层只做参数校验、依赖注入与编排，无业务规则

本模块（包根）保留应用装配职责：lifespan、CORS、可观测性中间件，
以及测试依赖的模块级符号（``_event_stream`` / ``_serialize_message`` /
``_probe_model`` 等）。
"""

from __future__ import annotations

import logging
import time
import zlib
from collections.abc import AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent_base import __version__
from agent_base.core.bootstrap import AgentRuntime, create_runtime
from agent_base.core.config import Settings
from agent_base.core.memory_plugin import MemoryPluginError, load_memory_routers
from agent_base.entrypoints.server.auth import REQUEST_ID_RE, AuthBackend, HmacHeaderAuth
from agent_base.entrypoints.server.routes import agents as agents_routes
from agent_base.entrypoints.server.routes import files as files_routes
from agent_base.entrypoints.server.routes import system as system_routes
from agent_base.entrypoints.server.routes.system import _probe_model
from agent_base.entrypoints.server.serializers import (
    IMAGE_EXTENSIONS,
    IMAGE_STORED_FORMATS,
    _extract_text,
    _serialize_message,
    _sniff_image_mime,
)
from agent_base.entrypoints.server.sse import (
    _SSE_HEADERS,
    _decode_custom_event,
    _event_stream,
)
from agent_base.extensions.metrics import Metrics
from agent_base.extensions.observability import (
    get_trace_id,
    log_context,
    new_request_id,
    parse_traceparent,
    request_id,
    setup_logging,
    trace_id,
)

logger = logging.getLogger(__name__)

# 响应压缩（WP4 条目 92）：仅压缩文本类响应且体积 >= 阈值；SSE 明确排除。
_COMPRESSIBLE_TYPES = (
    "application/json",
    "text/plain",
    "text/html",
    "text/css",
    "application/javascript",
    "text/javascript",
    "text/markdown",
)
_COMPRESSION_THRESHOLD = 1024


def _accepts_gzip(header: str) -> bool:
    for part in header.split(","):
        token, _, params = part.strip().partition(";")
        if token.strip().lower() != "gzip":
            continue
        q = 1.0
        for param in params.split(";"):
            key, _, value = param.strip().partition("=")
            if key.strip().lower() == "q":
                try:
                    q = float(value.strip())
                except ValueError:
                    q = 0.0
        if q > 0:
            return True
    return False


class _ResponseCompressionMiddleware:
    """纯 ASGI gzip 压缩（WP4 条目 92）。

    只压缩文本/JSON 类响应且体积 >= 1024 字节；``text/event-stream``
    直接透传（SSE 必须逐事件刷新，压缩会破坏流式语义）。无
    ``Content-Length`` 时先缓冲到阈值再决定，避免压缩小响应。
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        if not _accepts_gzip(headers.get(b"accept-encoding", b"").decode("latin-1")):
            await self.app(scope, receive, send)
            return

        started = False
        compress = False
        buffered: list[bytes] = []
        buffered_size = 0
        compressor: Any = None
        start_message: MutableMapping[str, Any] | None = None
        content_type = ""
        content_length: int | None = None

        def _compressed_headers(message: MutableMapping[str, Any]) -> list[tuple[bytes, bytes]]:
            out: list[tuple[bytes, bytes]] = []
            has_vary = False
            for key, value in message.get("headers") or []:
                lower = key.lower()
                if lower in (b"content-length", b"content-encoding"):
                    continue
                if lower == b"vary":
                    has_vary = True
                    if b"accept-encoding" not in value.lower():
                        value = value + b", Accept-Encoding"
                out.append((key, value))
            if not has_vary:
                out.append((b"vary", b"Accept-Encoding"))
            out.append((b"content-encoding", b"gzip"))
            return out

        async def send_wrapper(message: MutableMapping[str, Any]) -> None:
            nonlocal started, compress, buffered_size, compressor, start_message
            nonlocal content_type, content_length
            if message["type"] == "http.response.start":
                start_message = message
                raw_headers = message.get("headers") or []
                for key, value in raw_headers:
                    lower = key.lower()
                    if lower == b"content-type":
                        content_type = value.decode("latin-1").split(";", 1)[0].strip().lower()
                    elif lower == b"content-length":
                        try:
                            content_length = int(value.decode("latin-1"))
                        except ValueError:
                            content_length = None
                if (
                    content_type not in _COMPRESSIBLE_TYPES
                    or any(k.lower() == b"content-encoding" for k, _ in raw_headers)
                    or message.get("status", 200) in (204, 304)
                ):
                    await send(message)
                    started = True
                    return
                if content_length is not None and content_length < _COMPRESSION_THRESHOLD:
                    await send(message)
                    started = True
                    return
                if content_length is not None:
                    compress = True
                    compressor = zlib.compressobj(6, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
                    await send({**message, "headers": _compressed_headers(message)})
                    started = True
                    return
                # 无 Content-Length：先缓冲，等超过阈值再决定。
                return
            if message["type"] != "http.response.body":
                await send(message)
                return
            body = message.get("body", b"")
            more_body = bool(message.get("more_body", False))
            if compress:
                chunk = compressor.compress(body) if body else b""
                if not more_body:
                    chunk += compressor.flush()
                await send({"type": "http.response.body", "body": chunk, "more_body": more_body})
                return
            if start_message is None:
                await send(message)
                return
            if not started:
                buffered.append(body)
                buffered_size += len(body)
                if buffered_size < _COMPRESSION_THRESHOLD and more_body:
                    return
                if buffered_size >= _COMPRESSION_THRESHOLD:
                    compress = True
                    compressor = zlib.compressobj(6, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
                    await send({**start_message, "headers": _compressed_headers(start_message)})
                    started = True
                    chunk = b"".join(buffered)
                    buffered.clear()
                    out = compressor.compress(chunk)
                    if not more_body:
                        out += compressor.flush()
                    await send({"type": "http.response.body", "body": out, "more_body": more_body})
                    return
                # 未达阈值且响应结束：原样发送（保留最后一条的 more_body）。
                await send(start_message)
                started = True
                last = len(buffered) - 1
                for idx, item in enumerate(buffered):
                    await send(
                        {"type": "http.response.body", "body": item, "more_body": idx < last}
                    )
                buffered.clear()
                return
            await send(message)

        await self.app(scope, receive, send_wrapper)


__all__ = [
    "IMAGE_EXTENSIONS",
    "IMAGE_STORED_FORMATS",
    "REQUEST_ID_RE",
    "SSE_QUEUE_MAXSIZE",
    "_SSE_HEADERS",
    "AuthBackend",
    "HmacHeaderAuth",
    "_decode_custom_event",
    "_event_stream",
    "_extract_text",
    "_probe_model",
    "_serialize_message",
    "_sniff_image_mime",
    "app",
    "create_app",
    "new_request_id",
    "request_id",
    "setup_logging",
]

# 请求体上限（parity-11 / WP2 条目 86）：默认 10MB；上传 50MB、
# invoke/continue/resume 1MB（按端点收紧，避免对话 JSON 载荷过大）。
_MAX_BODY_BYTES = 10 * 1024 * 1024
_UPLOAD_BODY_BYTES = 50 * 1024 * 1024
_INVOKE_BODY_BYTES = 1 * 1024 * 1024


def _body_limit_for(path: str) -> int:
    if path.endswith("/files"):
        return _UPLOAD_BODY_BYTES
    if path.endswith(("/invoke", "/continue", "/resume")):
        return _INVOKE_BODY_BYTES
    return _MAX_BODY_BYTES


def create_app(
    runtime: AgentRuntime | None = None, *, auth_backend: AuthBackend | None = None
) -> FastAPI:
    """构建服务应用；测试注入一个 runtime，生产环境则现场构建。

    ``auth_backend``（P0-5）：可插拔身份后端，缺省 ``HmacHeaderAuth``；
    公网多用户部署可在网关层实现真实鉴权后经此注入，无需改路由。
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        rt = runtime if runtime is not None else await create_runtime()
        # 日志契约（LOG_JSON / request_id 过滤器）在 server 路径同样生效，
        # 而不是只在 CLI——否则生产日志既非结构化也无法端到端追踪（A1）。
        # log_queue（ADR-015）：启用时把外送处理器挂到 root logger 上。
        setup_logging(json_lines=rt.settings.observability.log_json, log_queue=rt.log_queue)
        app.state.runtime = rt

        # nonce 防重放外置（ADR-012）：默认身份后端在 create_app 构造时
        # 拿不到运行时（它在 lifespan 里才装配），这里补绑共享 Redis——
        # 多 worker 下重放指纹跨进程共享；注入自定义 backend 的部署自带
        # 防重放策略，不受影响。
        if rt.redis is not None and isinstance(app.state.auth_backend, HmacHeaderAuth):
            app.state.auth_backend.bind_redis(rt.redis)

        # 事件触发器（ADR-007）：声明解析在装配期完成（非法即启动失败）。
        from agent_base.extensions.scheduler import build_scheduler

        scheduler_obj = build_scheduler(rt.settings, rt)
        if scheduler_obj is not None:
            scheduler_obj.start()
        app.state.scheduler = scheduler_obj

        # D1=A：默认单机单进程——任务队列启用且未显式关闭内嵌 worker 时，
        # 在 API 进程内启动消费者；独立 agent-base-worker 仅作可选扩容。
        embedded_worker = None
        if rt.settings.task_queue.enabled and rt.settings.task_queue.embedded_worker:
            from agent_base.entrypoints.worker import start_embedded_worker

            embedded_worker = start_embedded_worker(rt)
        app.state.task_worker = embedded_worker
        try:
            yield
        finally:
            # H4：优雅关闭必须释放运行时资源（MySQL 池、httpx client、
            # toollog 写线程），否则全部泄漏到进程退出。
            if embedded_worker is not None:
                await embedded_worker.stop()
            if scheduler_obj is not None:
                await scheduler_obj.stop()
            await rt.close()

    app = FastAPI(title="agent-base", version=__version__, lifespan=lifespan)
    metrics = Metrics()
    app.state.metrics = metrics
    app.state.auth_backend = auth_backend if auth_backend is not None else HmacHeaderAuth()

    # CORS：SSE 端点服务于跨域浏览器客户端（agent-base-ui）。中间件会
    # 应答 OPTIONS 预检请求，并在响应上打上 Access-Control-Allow-Origin；
    # 没有它，预检请求会到达路由器并以 405 Method Not Allowed 失败。
    # 来源来自配置（CORS_ORIGINS，默认 localhost:3000）。
    cors_settings = runtime.settings if runtime is not None else Settings()

    # 请求体上限 + 可观测性（perf，2026-12-25）：两个横切面此前都是
    # ``@app.middleware("http")`` 形态——每个请求孵化两层 BaseHTTPMiddleware
    # 任务 + anyio memory stream 往返（profile 实测每请求 ~0.25ms 的纯框架
    # 开销，全部端点买单）。改为纯 ASGI 中间件类：行为逐点对齐旧实现
    # （413 预检、request-id 分配/回显、500 兜底、路由模板指标 label），
    # 栈序不变：observability（外）→ body_limit → CORS（内）。

    class _BodySizeLimitMiddleware:
        """JSON 请求体上限（parity-11）：按 Content-Length 预检 413。

        FastAPI/uvicorn 默认无 body 大小限制——单请求物化 1-2GB 进堆后才
        轮到字段校验，多租户/无鉴权部署是直 OOM 面。chunked 传输无该头，
        本预检不覆盖（R2-05 如实声明：uvicorn/Starlette 无读取上限，网关层
        限流是完整防线），上游字段校验（max_length）兜底典型载荷。
        """

        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return
            content_length: str | None = None
            for key, value in scope.get("headers") or ():
                if key == b"content-length":
                    content_length = value.decode("latin-1")
                    break
            limit = _body_limit_for(scope.get("path", ""))
            if content_length and content_length.isdigit() and int(content_length) > limit:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": f"请求体过大：> {limit} 字节"},
                )
                await response(scope, receive, send)
                return
            await self.app(scope, receive, send)

    class _ObservabilityMiddleware:
        """request-id/trace 传播 + 失败兜底 + 路由模板指标 + 慢请求告警。"""

        def __init__(self, app: Any) -> None:
            self.app = app
            self._metrics = metrics
            self._slow_threshold = cors_settings.observability.slow_request_threshold_seconds

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return
            client_rid = ""
            traceparent = ""
            client_uid = ""
            for key, value in scope.get("headers") or ():
                if key == b"x-request-id":
                    client_rid = value.decode("latin-1")
                elif key == b"traceparent":
                    traceparent = value.decode("latin-1")
                elif key == b"x-user-id":
                    client_uid = value.decode("latin-1")
            rid = client_rid if REQUEST_ID_RE.fullmatch(client_rid) else new_request_id()
            incoming_trace = parse_traceparent(traceparent)
            user_id = client_uid if REQUEST_ID_RE.fullmatch(client_uid) else None
            started = time.perf_counter()
            status = 0
            response_started = False
            content_type = ""

            async def send_wrapper(message: MutableMapping[str, Any]) -> None:
                nonlocal status, response_started, content_type
                if message["type"] == "http.response.start":
                    response_started = True
                    status = message["status"]
                    headers = [
                        (k, v)
                        for k, v in message.get("headers") or []
                        if k not in (b"x-request-id", b"x-trace-id")
                    ]
                    headers.append((b"x-request-id", rid.encode("ascii")))
                    headers.append((b"x-trace-id", get_trace_id().encode("ascii")))
                    for key, value in message.get("headers") or []:
                        if key.lower() == b"content-type":
                            content_type = value.decode("latin-1").split(";", 1)[0].strip().lower()
                            break
                    message = {**message, "headers": headers}
                await send(message)

            with request_id(rid), trace_id(incoming_trace or None), log_context(user_id=user_id):
                try:
                    await self.app(scope, receive, send_wrapper)
                except Exception:
                    if response_started:
                        # 响应已开流（SSE/流式正文途中）：契约上不能再发
                        # 第二个 response.start，向上抛给 ServerErrorMiddleware
                        # 记日志收尾——与旧实现的"中途异常二次 500 必然
                        # RuntimeError"相比是更诚实的语义。
                        raise
                    # 失败路径同样要 trace 头与指标（R2-04）：未处理异常的
                    # 500 恰是排查价值最高的请求。
                    response = JSONResponse(
                        status_code=500, content={"detail": "internal server error"}
                    )
                    await response(scope, receive, send_wrapper)
                # B4/B5 经验：用路由模板打 label，绝不用原始路径——
                # 原始路径（每个 thread id 一条）会让指标基数爆炸。404/405/
                # 413 没有匹配路由，用常量兜底而不是原始路径。
                route = scope.get("route")
                template = getattr(route, "path", None) or "unmatched"
                elapsed = time.perf_counter() - started
                self._metrics.observe(scope.get("method", ""), template, status, elapsed)
                # 慢请求告警（WP4 条目 115）：SSE 长连接不告警。
                if content_type != "text/event-stream" and elapsed >= self._slow_threshold:
                    logger.warning(
                        "slow request: method=%s route=%s status=%s duration_ms=%.1f "
                        "request_id=%s trace_id=%s",
                        scope.get("method", ""),
                        template,
                        status,
                        elapsed * 1000.0,
                        rid,
                        get_trace_id(),
                    )

    # WP1 限流 / 幂等（条目 29/30/93）：默认关闭，开启才挂载；中间件在
    # 请求时从 app.state.runtime 取真实 settings 与 Redis（lifespan 装配）。
    # add_middleware 后注册的在外层：栈序（外→内）为
    # observability → body_limit → CORS → rate_limit → idempotency。
    # CORS 包住限流/幂等，预检 OPTIONS 先由 CORS 应答，400/409/429 也带
    # Access-Control-Allow-Origin；限流在幂等外层，429 不会消耗幂等占位。
    if cors_settings.idempotency.enabled:
        from agent_base.entrypoints.server.middleware import IdempotencyMiddleware

        app.add_middleware(IdempotencyMiddleware, settings=cors_settings)
    if cors_settings.rate_limit.enabled:
        from agent_base.entrypoints.server.middleware import RateLimitMiddleware

        app.add_middleware(RateLimitMiddleware, settings=cors_settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_settings.cors_origins,
        # WP4 条目 91：收紧到实际使用的方法/请求头白名单，避免任意方法/头
        # 被浏览器跨域预检放行；PUT 覆盖文件/记忆更新端点，traceparent
        # 用于 W3C 链路追踪传播。
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "X-Request-ID",
            "X-User-Id",
            "X-User-Sig",
            "X-User-Timestamp",
            "X-User-Nonce",
            "Idempotency-Key",
            "Last-Event-ID",
            "traceparent",
        ],
        # X-Request-ID 是非简单响应头：不 expose 的话浏览器 JS 读不到，
        # 前端无法用它做端到端追踪。
        expose_headers=["X-Request-ID"],
        allow_credentials=False,
    )
    app.add_middleware(_BodySizeLimitMiddleware)
    app.add_middleware(_ObservabilityMiddleware)
    # 压缩最外层：先完成可观测性/指标记录，再对最终响应体做 gzip。
    app.add_middleware(_ResponseCompressionMiddleware)

    app.include_router(agents_routes.router)
    from agent_base.entrypoints.server.routes import tree as tree_routes

    app.include_router(tree_routes.router)
    app.include_router(files_routes.router)
    app.include_router(system_routes.router)
    from agent_base.entrypoints.server.routes import triggers as triggers_routes

    app.include_router(triggers_routes.router)
    # 记忆管理面（/v1/memory）随记忆包发布：经 "agent_base.memory" 的
    # routes entry point 发现，基座源码不 import 它。装了记忆包就挂载
    # ——MEMORY_ENABLED=false 时端点保持 503 的可读语义；只有基座的
    # 部署（无记忆包）才是 404（能力不存在）；若此时 MEMORY_ENABLED=true，
    # startup 的插件发现已先行 fail-fast 给出安装提示。
    try:
        memory_routers = load_memory_routers()
    except MemoryPluginError:
        memory_routers = []
    for router in memory_routers:
        app.include_router(router)
    return app


app = create_app()
