"""系统端点（H1 拆分）：健康探针、Prometheus 指标、模块清单。"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse

from agent_base.core.bootstrap import SUPERVISOR_MODULE
from agent_base.core.storage.mysql_pool import render_pool_metrics
from agent_base.entrypoints.server.deps import get_current_user, get_runtime, memory_or_none
from agent_base.extensions.metrics import (
    CACHE_METRICS,
    LLM_METRICS,
    LOCK_METRICS,
    MEMORY_METRICS,
    REDIS_METRICS,
    SERVER_METRICS,
    TOOL_METRICS,
)

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# 模型端点探活（/health）：结果缓存，避免每个探活请求都打真实网络。
MODEL_PROBE_TTL_SECONDS = 30.0
MODEL_PROBE_TIMEOUT_SECONDS = 3.0

# 探活结果缓存：{base_url: (monotonic 时间, 结果)}。
_model_probe_cache: dict[str, tuple[float, str]] = {}

router = APIRouter(tags=["system"])


async def _probe_model(settings: Settings) -> str:
    """探测 openai 兼容端点的网络可达性（带 TTL 缓存）。

    只证明"端点在网络层可达"——任何 HTTP 应答（含 401/404）都算 ok；
    配额、鉴权属于业务语义，不由 /health 判定。网络错误/超时 = error。
    （测试经包根 ``server_module._probe_model`` 打桩——路由在调用时
    经模块属性解析，补丁生效。）
    """
    cache_key = settings.llm.base_url
    now = time.monotonic()
    hit = _model_probe_cache.get(cache_key)
    if hit is not None and now - hit[0] < MODEL_PROBE_TTL_SECONDS:
        return hit[1]
    status = "error"
    try:
        async with httpx.AsyncClient(timeout=MODEL_PROBE_TIMEOUT_SECONDS) as client:
            await client.get(
                f"{cache_key.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {settings.llm.api_key.get_secret_value()}"},
            )
        status = "ok"  # 任何 HTTP 应答都证明可达
    except Exception:
        logger.warning("health: model endpoint probe failed for %s", cache_key)
    _model_probe_cache[cache_key] = (now, status)
    return status


@router.get("/v1/modules")
async def list_modules(request: Request) -> dict[str, Any]:
    """列出已注册的模块（供前端配置面板选择，免去试错模块名）。"""
    rt = get_runtime(request)
    modules = [
        {"name": m.name, "description": str(getattr(m, "description", ""))}
        for m in rt.modules.values()
    ]
    modules.append(
        {
            "name": SUPERVISOR_MODULE,
            "description": "多 Agent 协作：把所有已注册模块编排为 sub-agent",
        }
    )
    return {"modules": modules}


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """组件健康；``degraded`` 表示部分失败（A4）。"""
    rt = get_runtime(request)
    components: dict[str, str] = {}
    if rt.checkpointer is None:
        components["checkpointer"] = "unconfigured"
    else:
        try:
            await rt.checkpointer.aget_tuple({"configurable": {"thread_id": "__health__"}})
            components["checkpointer"] = "ok"
        except Exception:
            components["checkpointer"] = "error"
    # MySQL 共享池（WP4 条目 113）：checkpointer 使用 MySQL 时显式探活，
    # 让连接池/数据库故障在 /health 中可见（1s 超时，不阻塞探针）。
    if rt.settings.checkpointer.backend == "mysql":
        if rt.mysql_pool is not None:
            try:

                async def _ping_mysql() -> None:
                    async with rt.mysql_pool.acquire() as conn, conn.cursor() as cur:
                        await cur.execute("SELECT 1")

                await asyncio.wait_for(_ping_mysql(), timeout=1.0)
                components["mysql"] = "ok"
            except Exception:
                components["mysql"] = "error"
        else:
            components["mysql"] = components.get("checkpointer", "error")
    key = rt.settings.llm.api_key.get_secret_value().strip()
    if not key:
        components["model"] = "unconfigured"
    elif not rt.settings.llm.base_url.startswith(("http://", "https://")):
        components["model"] = "misconfigured"
    elif rt.settings.observability.health_probe_model:
        # 真实探活由开关控制（LLM_HEALTH_PROBE_MODEL=true）：探活会打
        # 真实网络，默认关闭——负载均衡器的主动检查通常已覆盖此需求。
        # 经包根属性解析（测试在包根打桩 _probe_model），见其 docstring。
        from agent_base.entrypoints import server as server_pkg

        probe = getattr(server_pkg, "_probe_model", None)
        components["model"] = await (probe or _probe_model)(rt.settings)
    else:
        components["model"] = "ok"
    # 记忆系统（M6）：未启用不是降级（组件缺席即可），启用时探存储。
    memory = memory_or_none(rt)
    if memory is not None:
        components["memory"] = await memory.health_probe()
    # Redis 共享状态服务（ADR-012）：未启用即缺席（同 memory 口径）；
    # 启用时 ping 探活——治理状态共享面损坏要让整体状态变 degraded。
    if rt.redis is not None:
        try:
            await rt.redis.ping()
            components["redis"] = "ok"
        except Exception:
            components["redis"] = "error"
    # 日志外送队列（ADR-015）：未启用即缺席（同 Redis 口径）；启用时最近
    # 一次连接/发布失败 → error → degraded。队列不可达不阻塞请求，HTTP 仍 200。
    if rt.log_queue is not None:
        components["log_queue"] = rt.log_queue.health()
    # 任务队列/事件总线（ADR-017）：启用时探活（连接 + 队列 passive declare）；
    # 不可达报 error → degraded，但不阻塞请求。
    if rt.task_queue is not None:
        try:
            await asyncio.wait_for(rt.task_queue.ping(), timeout=1.0)
            components["rabbitmq"] = "ok"
        except Exception:
            components["rabbitmq"] = "error"
    # 事件触发器（ADR-007）：启用时出现；任务连续失败 → degraded。
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is not None:
        components["scheduler"] = scheduler.health()
    # 工具韧性层（ADR-009）：工具冷却中或全局熔断 → degraded（与
    # scheduler 同口径——部分失效显式可见，而不是静默吞掉）。
    if rt.tool_resilience is not None:
        components["tool_resilience"] = rt.tool_resilience.registry.health()
    status = "ok" if all(v == "ok" for v in components.values()) else "degraded"
    return {"status": status, "components": components}


@router.get("/v1/ops/status")
async def ops_status(
    request: Request,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    """运维只读状态（WP4 条目 117）：队列深度、outbox 积压、缓存/锁指标。

    需要身份鉴权（与其它用户作用域端点一致）；只读、不触发任何写操作。
    """
    rt = get_runtime(request)
    queues: dict[str, Any] = {"enabled": rt.task_queue is not None, "depths": {}}
    if rt.task_queue is not None:
        try:
            depths = await asyncio.wait_for(rt.task_queue.refresh_depths(), timeout=1.0)
            queues["depths"] = {
                name: {"ready": depth.ready, "consumers": depth.consumers}
                for name, depth in depths.items()
            }
        except Exception as exc:
            queues["error"] = f"{type(exc).__name__}: {exc}"
    outbox: dict[str, Any] = {"pending": None}
    store = rt.thread_index
    count_fn = getattr(store, "count_pending_outbox_events", None)
    if count_fn is not None:
        try:
            outbox["pending"] = await count_fn()
        except Exception as exc:
            outbox["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "status": "ok",
        "user_id": user_id,
        "queues": queues,
        "outbox": outbox,
        "cache": CACHE_METRICS.snapshot(),
        "locks": LOCK_METRICS.snapshot(),
        "redis": {"enabled": rt.redis is not None},
        "task_queue": {"enabled": rt.task_queue is not None},
    }


@router.get("/metrics")
async def metrics_endpoint(request: Request) -> PlainTextResponse:
    metrics: Any = request.app.state.metrics
    rt = get_runtime(request)
    # /metrics 鉴权（WP4 条目 119）：METRICS_TOKEN 非空时要求 Bearer 令牌；
    # 未配置保持现状（不鉴权），避免破坏既有部署与测试。
    expected_token = rt.settings.observability.metrics_token.get_secret_value()
    if expected_token:
        header = request.headers.get("authorization", "")
        scheme, _, supplied = header.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            supplied.strip().encode("utf-8"), expected_token.encode("utf-8")
        ):
            return PlainTextResponse(
                "unauthorized",
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
    body = (
        metrics.render()
        + TOOL_METRICS.render_tool_metrics()
        + MEMORY_METRICS.render_memory_metrics()
        + LLM_METRICS.render()
        + CACHE_METRICS.render()
        + REDIS_METRICS.render()
        + LOCK_METRICS.render()
        + SERVER_METRICS.render()
        + render_pool_metrics()
    )
    # 日志外送队列（ADR-015）：启用时追加无 label 计数；队列深度在线程中
    # 采集后渲染缓存值，避免阻塞 AMQP queue_declare 卡住事件循环。
    if rt.log_queue is not None:
        await rt.log_queue.refresh_depth()
        body += rt.log_queue.render_metrics(include_depth=False)
    # 任务队列深度（ADR-017，WP3 条目 64）：启用时刷新并追加 rabbitmq_queue_*。
    if rt.task_queue is not None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(rt.task_queue.refresh_depths(), timeout=1.0)
        body += rt.task_queue.render_metrics()
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")
