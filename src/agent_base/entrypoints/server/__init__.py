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

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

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
from agent_base.extensions.metrics import COST_METRICS, Metrics
from agent_base.extensions.observability import (
    new_request_id,
    request_id,
    setup_logging,
)

logger = logging.getLogger(__name__)

# 成本账本的周期落库间隔（秒）：进程被杀最多丢这个窗口的明细行，
# 预算门读的是内存聚合值，不受影响。
_COST_FLUSH_INTERVAL_SECONDS = 5.0


async def _flush_cost_ledger_once(ledger: Any, meter: Any = None) -> bool:
    """把一批待写行安全落库（H1 漏账修复的两段式刷盘）。

    流程是 **快照 → 写库 → 确认移除**：写库抛异常时批次留在队列里，下轮
    周期重试——不再像旧的 ``take_pending``（先清空后写）那样一次故障就
    永久丢一批。失败计数暴露给 /metrics，持续增长即存储端故障信号。

    返回是否全部落库成功；``meter`` 缺省用全局单例（测试可注入隔离实例）。
    """
    from agent_base.extensions.costmeter import COST_METER

    m = meter if meter is not None else COST_METER
    rows = m.pending_rows()
    if not rows:
        return True
    try:
        await ledger.insert(rows)
    except Exception:
        COST_METRICS.observe_flush_failure()
        logger.warning(
            "cost: 账本刷盘失败，%d 行保留待重试（存储恢复后自动补齐）",
            len(rows),
            exc_info=True,
        )
        return False
    m.drop_pending(rows)
    return True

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
        setup_logging(json_lines=rt.settings.observability.log_json)
        app.state.runtime = rt

        # nonce 防重放外置（ADR-012）：默认身份后端在 create_app 构造时
        # 拿不到运行时（它在 lifespan 里才装配），这里补绑共享 Redis——
        # 多 worker 下重放指纹跨进程共享；注入自定义 backend 的部署自带
        # 防重放策略，不受影响。
        if rt.redis is not None and isinstance(app.state.auth_backend, HmacHeaderAuth):
            app.state.auth_backend.bind_redis(rt.redis)

        # 事件触发器（ADR-007）：声明解析在装配期完成（非法即启动失败），
        # 循环与关闭仿照成本账本 flush 任务的形态。
        from agent_base.extensions.scheduler import build_scheduler

        scheduler_obj = build_scheduler(rt.settings, rt)
        if scheduler_obj is not None:
            scheduler_obj.start()
        app.state.scheduler = scheduler_obj

        # 成本治理（T4.1/T4.2）：装配账本 + 预算门 + 周期落库。仅在
        # COST_ENABLED=true 时激活；app.state.cost_governor 恒存在（None
        # = 未启用），路由据此跳过预算检查。
        cost = rt.settings.cost
        ledger: Any = None
        flush_task: Any = None
        if cost.enabled:
            from agent_base.extensions.costmeter import (
                COST_METER,
                CostGovernor,
                MemoryCostLedger,
                MysqlCostLedger,
                RedisCostCounters,
                SqliteCostLedger,
                UsageRecord,
            )

            COST_METER.configure(cost.prices_json)
            backend = rt.settings.checkpointer.backend
            if backend == "sqlite":
                ledger = await SqliteCostLedger.create(rt.settings.checkpointer.sqlite_path)
            elif backend == "mysql":
                ledger = MysqlCostLedger(rt.settings)
            else:
                # memory 后端零依赖不持久化：预算累计重启清零（方向安全
                # ——只会少记不会误熔断）。
                ledger = MemoryCostLedger()
            # 跨 worker 计数器（ADR-012）：Redis 在场时预算门读共享累计；
            # 计数器自带 TTL，跨重启保留，无需从账本恢复共享值。
            counters = RedisCostCounters(rt.redis) if rt.redis is not None else None
            # 重启恢复（进程内口径的兜底路径）：账本按日聚合回放进预算
            # 累计（totals_by_day 返回 dict，直接遍历只会拿到 key——这里是
            # 2026-09-20 修复的启动崩溃点：账本一旦有数据，进程重启即
            # ValueError）。
            for day, day_cost in (await ledger.totals_by_day()).items():
                COST_METER.restore_day(day, day_cost)
            app.state.cost_governor = CostGovernor(
                daily_cny=cost.daily_cny,
                monthly_cny=cost.monthly_cny,
                action=cost.action,
                meter=COST_METER,
                counters=counters,
            )

            # Redis 累加失败的积压行：下个 flush 周期连同新行重试（有界，
            # 极端场景丢最老的——方向安全，只会少记不误熔断）。
            counter_backlog: list[UsageRecord] = []

            async def _flush_cost_ledger() -> None:
                nonlocal counter_backlog
                while True:
                    await asyncio.sleep(_COST_FLUSH_INTERVAL_SECONDS)
                    # 两段式刷盘（H1）：快照 → 写库 → 成功才移除，写失败批次
                    # 留队下轮重试（_flush_cost_ledger_once 内聚，失败计数进
                    # /metrics）。
                    rows = COST_METER.pending_rows()
                    ok = await _flush_cost_ledger_once(ledger)
                    # 跨 worker 计数器（ADR-012）：只累计**本轮成功落库**的行
                    # ——留队重试的行不喂计数器，否则存储恢复后同一批行会重
                    # 复累加、虚增共享预算（误熔断方向）；计数器失败进有界积
                    # 压下轮重试（方向安全：只会少记，不会误熔断）。
                    dropped = rows if (ok and rows) else []
                    if counters is not None and (counter_backlog or dropped):
                        attempt = counter_backlog + dropped
                        try:
                            await counters.add(attempt)
                            counter_backlog = []
                        except Exception:
                            counter_backlog = attempt[-10000:]
                            logger.warning(
                                "cost: Redis 计数器累加失败（SQL 账本照写，"
                                "计数差额进入下个 flush 周期重试）",
                                exc_info=True,
                            )

            flush_task = asyncio.create_task(_flush_cost_ledger())
        else:
            app.state.cost_governor = None
        try:
            yield
        finally:
            # H4：优雅关闭必须释放运行时资源（MySQL 池、httpx client、
            # sqlite 连接、toollog 写线程），否则全部泄漏到进程退出。
            if scheduler_obj is not None:
                await scheduler_obj.stop()
            if flush_task is not None:
                flush_task.cancel()
                with suppress(asyncio.CancelledError):
                    await flush_task
            if ledger is not None:
                # 收尾尽力刷一次（H1）：失败不丢队列之外的东西——行保留在
                # COST_METER._pending 里随日志告警，不拖垮 shutdown。
                try:
                    await _flush_cost_ledger_once(ledger)
                except Exception:  # pragma: no cover - _flush_cost_ledger_once 自捕获
                    logger.warning("cost: 关闭刷盘异常（待写行保留）", exc_info=True)
                aclose = getattr(ledger, "aclose", None)
                if aclose is not None:
                    await aclose()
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
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        # X-Request-ID 是非简单响应头：不 expose 的话浏览器 JS 读不到，
        # 前端无法用它做端到端追踪。
        expose_headers=["X-Request-ID"],
        allow_credentials=False,
    )

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next: Any) -> Any:
        client_rid = request.headers.get("X-Request-ID") or ""
        rid = client_rid if REQUEST_ID_RE.fullmatch(client_rid) else new_request_id()
        started = time.perf_counter()
        with request_id(rid):
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        # B4/B5 经验：用路由模板打 label，绝不用原始路径——
        # 原始路径（每个 thread id 一条）会让指标基数爆炸。404/405 没有
        # 匹配路由，用常量兜底而不是原始路径。
        route = request.scope.get("route")
        template = getattr(route, "path", None) or "unmatched"
        metrics.observe(
            request.method, str(template), response.status_code, time.perf_counter() - started
        )
        return response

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
