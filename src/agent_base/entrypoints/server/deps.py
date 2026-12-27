"""路由层的共享依赖（H1 拆分）：runtime / 指标 / 身份 / 记忆门面。"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from fastapi import HTTPException, Request

from agent_base.core.bootstrap import SUPERVISOR_MODULE, AgentRuntime
from agent_base.core.contracts import MemoryServicePort
from agent_base.entrypoints.server.auth import AuthBackend

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.extensions.metrics import Metrics


def get_runtime(request: Request) -> AgentRuntime:
    """当前请求绑定的运行时（lifespan 装配）。"""
    return cast(AgentRuntime, request.app.state.runtime)


def get_metrics(request: Request) -> Metrics:
    """应用级 HTTP 指标收集器。"""
    return cast("Metrics", request.app.state.metrics)


async def get_current_user(request: Request) -> str:
    """用户作用域身份：经可插拔的 AuthBackend 解析（S1 统一依赖）。

    所有用户作用域端点必须显式声明该依赖——身份解析只有这一条路径。
    0.4 起为 async 依赖（``AuthBackend.authenticate`` 是 async 协议，
    nonce 防重放可经 Redis 跨 worker 共享，ADR-012）。
    """
    cached = getattr(request.state, "auth_user_id", None)
    if isinstance(cached, str):
        return cached
    rt = get_runtime(request)
    backend: AuthBackend = request.app.state.auth_backend
    user_id = str(await backend.authenticate(request, rt.settings))
    request.state.auth_user_id = user_id
    return user_id


def require_memory(rt: AgentRuntime) -> MemoryServicePort:
    """取记忆服务端口；未启用时以 503 给出可读原因。

    路由层只依赖契约（``agent_base.core.contracts.MemoryServicePort``），
    具体实现由记忆发行包提供，基座不 import 它。
    """
    if rt.memory is None:
        raise HTTPException(status_code=503, detail="记忆系统未启用（MEMORY_ENABLED=false）")
    return rt.memory


def memory_or_none(rt: AgentRuntime) -> MemoryServicePort | None:
    """记忆服务端口或 None。"""
    return rt.memory


def known_module(rt: AgentRuntime, module: str) -> bool:
    """invoke 之外的线程端点也必须接受 supervisor 保留名：supervisor 的
    invoke 走 ``runtime.graph`` 的特例路径，能正常产生 checkpointer 记录；
    若 list/history/delete 只认 ``rt.modules``，supervisor 的对话就会
    "能聊但不能列历史、不能删"——前后端语义不一致。
    """
    return module in rt.modules or module == SUPERVISOR_MODULE
