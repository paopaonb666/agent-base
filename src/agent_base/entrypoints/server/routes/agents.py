"""对话与会话线程端点（H1 拆分）：invoke（SSE）、线程列表/历史/删除、工具审计。

S1 线程作用域：每个线程在 ``thread_index`` 表里有属主记录（invoke 时
upsert）。列表端点只返回**当前用户**的线程；历史/删除/工具审计端点
校验属主（404 掩蔽，不泄露线程存在性）。索引存储缺席（后端不可用或
旧版本升级前）时降级为旧行为——全库扫描 + 无属主校验，仅限本地开发。
"""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent_base.core.bootstrap import UnknownModuleError
from agent_base.core.context import ATTACHMENT_CONTEXT_PREFIX
from agent_base.core.storage import ThreadIndex
from agent_base.core.threads import ThreadId
from agent_base.entrypoints.server.deps import (
    get_current_user,
    get_runtime,
    known_module,
    memory_or_none,
)
from agent_base.entrypoints.server.serializers import IMAGE_STORED_FORMATS, _serialize_message
from agent_base.entrypoints.server.sse import (
    _SSE_HEADERS,
    SSE_QUEUE_MAXSIZE,
    _build_capture_hook,
    _event_stream,
    _heartbeat,
    sse_channel,
)
from agent_base.extensions.costmeter import CostBudgetExceeded
from agent_base.extensions.events import AgentEvent, PingEvent, decode_event, encode_sse
from agent_base.extensions.filestore import UploadedFileInfo
from agent_base.extensions.observability import new_request_id

router = APIRouter(prefix="/v1/agents", tags=["agents"])

# 线程列表端点的扫描/数量上限（旧版回退路径仍用）：alist 按 checkpoint
# 粒度迭代（一个线程有多轮 checkpoint），无上限会在大库上退化成全表遍历。
_THREAD_LIST_SCAN_LIMIT = 2000
_THREAD_LIST_TOTAL_LIMIT = 20_000
_THREAD_LIST_LIMIT = 50

# 路径参数形态的 thread_id：与 InvokeRequest.thread_id 同一约束
# （ThreadId 构造会拒绝含分隔符的 raw——非法形态在这里以 422 先行拒绝，
# 而不是落到 500）。
_ThreadPathParam = Annotated[str, Path(max_length=128, pattern=r"^[\w.-]+$")]


class InvokeRequest(BaseModel):
    """一次对话轮。"""

    message: str = Field(min_length=1, max_length=100_000)
    # thread_id 是 checkpointer 的一部分键：限定字符集与长度，避免任意
    # 字符串直接落库/进日志。
    thread_id: str | None = Field(
        default=None, max_length=128, pattern=r"^[\w.-]+$"
    )  # None -> 创建一个新 thread
    # 附件对话（M4b）：本条消息引用的上传文件 id（≤5 个），服务端把解析
    # 文本作为 SystemMessage 注入上下文——用户气泡保持干净。
    attachments: list[str] = Field(default_factory=list, max_length=5)
    # 难度分流（M9）：chat=普通对话；plan=强制走 planner；auto=启发式
    # （消息 >200 字或带附件 → plan，planner 缺席时静默降级 chat）。
    mode: Literal["chat", "plan", "auto"] = "chat"
    # 模型档位（成本治理 T1.2）：main=主力模型；fast=LLM_FAST_* 快档
    # （Tier 1 轻综合）。与 mode 正交——mode 决定图，profile 决定图的
    # 模型。快档未配置时显式 400，不静默降级。
    profile: Literal["main", "fast"] = "main"


class ApprovalDecision(BaseModel):
    """对单个工具调用的审批决策（ADR-005）。"""

    action: Literal["approve", "reject", "modify"]
    # 仅 modify 使用：替换后的完整参数（工具自身 schema 校验兜底）。
    args: dict[str, Any] | None = None


class ResumeRequest(BaseModel):
    """审批恢复：对 approval_request 事件里每个 tool_call_id 给出决策。"""

    decisions: dict[str, ApprovalDecision] = Field(min_length=1)


@router.post("/{module}/threads/{thread_id}/resume")
async def resume_thread(
    module: str,
    thread_id: _ThreadPathParam,
    body: ResumeRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> StreamingResponse:
    """审批门恢复（ADR-005）：携带决策续走暂停的对话流（SSE）。

    线程必须处于待审批暂停态（图快照存在未决 interrupt），否则 409——
    避免把 resume 当成普通输入重放。恢复流与 invoke 流同契约；记忆形成
    钩子同样在正常完成后触发。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    # 审批恢复必须命中原请求模块的图（thread 命名空间属于请求模块——
    # 与 invoke 的决策 5 一致：mode=plan 的轮也挂在请求模块名下）。
    graph = _graph_or_404(rt, module)
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    config: RunnableConfig = {
        "recursion_limit": rt.settings.agent_recursion_limit,
        "configurable": {"thread_id": full_thread_id, "user_id": user_id},
    }
    snapshot = await graph.aget_state(config)
    pending = any(
        getattr(task, "interrupts", None) for task in (snapshot.tasks if snapshot else [])
    )
    if not pending:
        raise HTTPException(status_code=409, detail="该线程没有待决策的审批请求")
    resume_value = {
        call_id: {"action": d.action, "args": d.args} for call_id, d in body.decisions.items()
    }
    memory = memory_or_none(rt)
    on_complete = _build_capture_hook(memory, module, thread_id, graph, config)
    return StreamingResponse(
        _event_stream(
            graph, Command(resume=resume_value), config, thread_id, on_complete, bus=rt.redis
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


def _graph_or_404(rt: Any, module: str) -> Any:
    """按模块取图；未知模块给干净的 404（UnknownModuleError 是 KeyError
    子类，str() 会带引号包装，取 args[0]）。"""
    try:
        return rt.graph(module)
    except UnknownModuleError as exc:
        detail = exc.args[0] if exc.args else "unknown module"
        raise HTTPException(status_code=404, detail=str(detail)) from exc


async def _thread_owner_or_404(rt: Any, module: str, thread_id: str, user_id: str) -> None:
    """线程属主校验（S1）：索引在位时，非属主一律 404 掩蔽。

    历史线程（索引行不存在——升级前的旧数据）同样 404，与审查报告
    S1 的迁移策略一致："旧线程不可访问"。
    """
    index = rt.thread_index
    if index is None:
        return
    entry = await index.get_thread_index(str(ThreadId(module=module, raw=thread_id)))
    if entry is None or entry.user_id != user_id:
        raise HTTPException(status_code=404, detail=f"线程不存在：{thread_id}")


@router.post("/{module}/invoke")
async def invoke(module: str, body: InvokeRequest, request: Request) -> StreamingResponse:
    """一次对话轮：SSE 流输出契约事件（ping/step/delta/sources/done/error）。"""
    rt = get_runtime(request)
    # 预算熔断（T4.2）：在建流之前检查——429 优先于半截 SSE。只挡新的
    # LLM 消耗；非 LLM 端点不经过这里，不受熔断影响。acheck（ADR-012）：
    # 共享计数器在场时读跨 worker 累计。
    governor = getattr(request.app.state, "cost_governor", None)
    if governor is not None:
        try:
            await governor.acheck()
        except CostBudgetExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
    # 难度分流（M9）：mode 只决定调哪张图——thread 前缀、记忆 agent_id、
    # thread_index 属主、附件绑定、记忆形成钩子全部维持请求模块不变
    # （决策 5：图选择与线程命名空间解耦）。
    use_plan = body.mode == "plan" or (
        body.mode == "auto" and (len(body.message) > 200 or bool(body.attachments))
    )
    if use_plan and "planner" not in rt.modules:
        if body.mode == "plan":
            raise HTTPException(
                status_code=503,
                detail="planner 模块未启用（AGENT_MODULES 不含 planner）",
            )
        use_plan = False  # auto：静默降级
    # 模型档位（T1.2）：profile 决定图用哪个模型——快档视图共享
    # checkpointer/memory，线程历史跨档连续；未配置显式 400。
    view = rt.profile_view(body.profile)
    if view is None:
        raise HTTPException(
            status_code=400,
            detail='LLM_FAST_* 未配置：profile="fast" 不可用（配置快速档或使用默认档）',
        )
    graph = _graph_or_404(view, "planner" if use_plan else module)
    user_thread_id = body.thread_id or new_request_id()
    user_id = await get_current_user(request)
    # 按模块划分的 thread id：图共用一个 checkpointer；未划分命名空间
    # 的 id 会把它们的状态混在一起。user_id（M6）进 configurable：
    # 记忆工具经 RunnableConfig 注入读取（M6e）。
    full_thread_id = str(ThreadId(module=module, raw=user_thread_id))
    config: RunnableConfig = {
        "recursion_limit": rt.settings.agent_recursion_limit,
        "configurable": {"thread_id": full_thread_id, "user_id": user_id},
    }
    # 属主预检（S1/P0）：已认证 ≠ 有权访问该线程。invoke 的全部副作用
    # （读记忆、bind_thread、写 checkpoint、记忆抽取）都必须在通过之后。
    # 404 文案与 _thread_owner_or_404 一致，不泄露存在性。
    if rt.thread_index is not None:
        existing = await rt.thread_index.get_thread_index(full_thread_id)
        if existing is not None and existing.user_id != user_id:
            raise HTTPException(status_code=404, detail=f"线程不存在：{user_thread_id}")
    messages_input: list[Any] = []
    # 记忆上下文注入（M6d + T2.1）：冻结段（画像/记忆块/摘要，线程内
    # 快照）在前，召回段（查询相关，逐轮变化）紧随其后、贴着附件与
    # 本轮 human——头部稳定保前缀缓存，尾部变化不伤历史缓存。
    # 任何一段失败都静默降级。
    memory = memory_or_none(rt)
    if memory is not None:
        context_block = await memory.compose_context(
            user_id=user_id,
            agent_id=module,
            thread_id=full_thread_id,
            query=body.message,
        )
        recall_block = await memory.recall_context(user_id=user_id, query=body.message)
        for block in (context_block, recall_block):
            if block:
                messages_input.append(SystemMessage(content=block))
    # 附件（M4b）：解析引用的 file_id → 取记录 → 校验属主（S1：可用的
    # file_id 不能是别人的——IDOR 组合链的入口）→ 绑定线程 → 注入。
    if body.attachments:
        file_store = rt.file_store
        if file_store is None:
            raise HTTPException(status_code=503, detail="附件存储未启用（存储后端不可用）")
        attachment_infos = await file_store.get_many(body.attachments)
        missing = set(body.attachments) - {info.file_id for info in attachment_infos}
        # 附件属主校验（S1）：他人的 file_id 不能注入自己的对话（IDOR
        # 组合链的入口）。缺失与越权同文案同状态码——不给第三方探测
        # file_id 存在性的通道。
        unauthorized = {
            info.file_id for info in attachment_infos if info.user_id not in ("", user_id)
        }
        if missing or unauthorized:
            detail = "，".join(sorted(missing | unauthorized))
            raise HTTPException(
                status_code=400,
                detail=f"附件不存在或无权访问：{detail}；请重新上传",
            )
        await file_store.bind_thread(body.attachments, full_thread_id)
        blocks = []
        image_parts: list[UploadedFileInfo] = []
        for info in attachment_infos:
            if info.format in IMAGE_STORED_FORMATS:
                image_parts.append(info)
                continue
            if info.extracted_text.strip():
                pages = f"{info.pages} 页，" if info.pages else ""
                blocks.append(
                    f"[附件文件：{info.filename}（{info.format}，{pages}"
                    f"{info.text_len} 字符）]\n{info.extracted_text}"
                )
            else:
                note = info.warning or "无法提取文本"
                blocks.append(f"[附件文件：{info.filename}]（{note}）")
        if blocks:
            messages_input.append(
                SystemMessage(
                    content=f"{ATTACHMENT_CONTEXT_PREFIX}，供回答时参考：\n\n" + "\n\n".join(blocks)
                )
            )
        # 图片：多模态 content blocks（vision 模型直接看图）。
        human_content: Any = body.message
        if image_parts:
            content: list[dict[str, Any]] = [{"type": "text", "text": body.message}]
            for img in image_parts:
                encoded = base64.b64encode(img.content).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{img.format};base64,{encoded}"},
                    }
                )
            human_content = content
        attachments_meta = [info.meta() for info in attachment_infos]
        messages_input.append(
            HumanMessage(
                content=human_content,
                additional_kwargs={"attachments": attachments_meta},
            )
        )
    else:
        messages_input.append(HumanMessage(content=body.message))
    # 会话索引原子认领（S1）：缺席则按本用户插入（属主/模块/标题=首条
    # 用户消息前 60 字符），在席且属主一致则仅刷新 updated_at，属主不符
    # 则不改动并以 404 拒绝。预检（invoke 开头）与认领之间属主被并发
    # 改变（删除后被他人首发）由权威行在这里兜底——属主永不翻转。
    if rt.thread_index is not None:
        now = time.time()
        claimed = await rt.thread_index.claim_thread_index(
            ThreadIndex(
                thread_id=full_thread_id,
                user_id=user_id,
                module=module,
                title=body.message[:60],
                created_at=now,
                updated_at=now,
            )
        )
        if claimed.user_id != user_id:
            raise HTTPException(status_code=404, detail=f"线程不存在：{user_thread_id}")
    # 记忆形成（M6c）：轮次正常完成后在后台跑抽取/整合/画像/摘要。
    # 需要形成管线可用（llm 已装配）且记忆系统启用。
    on_complete = _build_capture_hook(memory, module, user_thread_id, graph, config)
    return StreamingResponse(
        _event_stream(
            graph,
            {"messages": messages_input},
            config,
            user_thread_id,
            on_complete,
            bus=rt.redis,
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get("/{module}/threads/{thread_id}/events")
async def observe_thread_events(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> StreamingResponse:
    """线程事件的只读 SSE 镜像（ADR-012；REDIS_ENABLED=true 时可用）。

    订阅 Redis 频道 ``sse:{thread_id}`` 并转发镜像事件：多实例部署下可
    从任一实例观察正在发生（或后续发生）的对话轮——前端在连接漂移后
    重挂、运维旁路观察都走这里。Pub/Sub 是 at-most-once：订阅建立前与
    Redis 抖动期间的事件不补发；主对话流仍是 invoke/resume 请求内闭环，
    镜像缺席不影响正确性。未启用 Redis 时 503（能力未开启，不是故障）。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    redis = rt.redis
    if redis is None:
        raise HTTPException(status_code=503, detail="SSE 事件镜像未启用（REDIS_ENABLED=false）")

    async def _mirror() -> AsyncIterator[str]:
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)

        async def _relay() -> None:
            # 订阅→解码→入队；连接断开（Redis 抖动/关停）时送哨兵结束流
            # ——客户端按 SSE 惯例重连，期间事件不补发（at-most-once）。
            try:
                async for payload in redis.pubsub_messages(sse_channel(thread_id)):
                    event = decode_event(payload)
                    if event is not None:
                        await queue.put(event)
            finally:
                while True:
                    try:
                        queue.put_nowait(None)
                        break
                    except asyncio.QueueFull:
                        await asyncio.sleep(0.05)

        relay = asyncio.create_task(_relay())
        heartbeat = asyncio.create_task(_heartbeat(queue))
        try:
            # 立即发出存活信号：订阅在 Redis 侧生效前客户端就知道流已打开。
            yield encode_sse(PingEvent())
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield encode_sse(event)
        finally:
            for task in (relay, heartbeat):
                task.cancel()
            await asyncio.gather(relay, heartbeat, return_exceptions=True)

    return StreamingResponse(_mirror(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.get("/{module}/threads")
async def list_threads(
    module: str, request: Request, user_id: str = Depends(get_current_user)
) -> dict[str, Any]:
    """列出**当前用户**在某模块命名空间下的线程（S1 作用域修复）。

    索引在位时直接查 ``thread_index``（属主过滤，无全表扫描）；缺席时
    降级为旧版 checkpointer 扫描（仅本地开发语义）。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    index = rt.thread_index
    if index is not None:
        entries = await index.list_thread_index(user_id, module=module, limit=_THREAD_LIST_LIMIT)

        def _user_part(thread_id: str) -> str:
            # 索引行总是命名空间形态；异常行（历史数据）整串回退。
            parsed = ThreadId.try_parse(thread_id)
            return parsed.raw if parsed is not None else thread_id

        return {
            "threads": [
                {
                    "thread_id": _user_part(entry.thread_id),
                    "module": entry.module or module,
                    "title": entry.title or entry.thread_id,
                    "updated_at": int(entry.updated_at * 1000),
                }
                for entry in entries
            ]
        }
    if rt.checkpointer is None:
        return {"threads": []}
    prefix = f"{module}:"
    threads: dict[str, dict[str, Any]] = {}
    scanned = 0
    total = 0
    async for tp in rt.checkpointer.alist(None):
        # 扫描预算只计目标模块的 checkpoint：否则繁忙模块的行会耗尽
        # 预算，让目标模块在大库里返回空列表。总行数上限兜底，避免
        # 无界遍历。
        total += 1
        if total > _THREAD_LIST_TOTAL_LIMIT:
            break
        full_id = tp.config["configurable"].get("thread_id", "")
        if not full_id.startswith(prefix):
            continue
        scanned += 1
        if scanned > _THREAD_LIST_SCAN_LIMIT:
            break
        short_id = full_id[len(prefix) :]
        if short_id in threads or not short_id:
            continue
        messages = tp.checkpoint.get("channel_values", {}).get("messages", [])
        title = next(
            (str(m.content)[:60] for m in messages if getattr(m, "type", "") == "human"),
            short_id,
        )
        try:
            updated_at = int(
                datetime.fromisoformat(str(tp.checkpoint.get("ts", ""))).timestamp() * 1000
            )
        except ValueError:
            updated_at = 0
        threads[short_id] = {
            "thread_id": short_id,
            "module": module,
            "title": title,
            "updated_at": updated_at,
        }
        if len(threads) >= _THREAD_LIST_LIMIT:
            break
    ordered = sorted(threads.values(), key=lambda t: t["updated_at"], reverse=True)
    return {"threads": ordered}


@router.get("/{module}/threads/{thread_id}")
async def get_thread_history(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    """返回某会话已持久化的消息历史（供前端恢复会话显示）。"""
    rt = get_runtime(request)
    graph = _graph_or_404(rt, module)
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    # thread id 按模块划分命名空间，与 invoke 端点保持一致。
    config: RunnableConfig = {
        "configurable": {"thread_id": str(ThreadId(module=module, raw=thread_id))}
    }
    snapshot = await graph.aget_state(config)
    raw_messages = (snapshot.values or {}).get("messages", []) if snapshot else []
    messages = [
        serialized
        for serialized in (_serialize_message(m) for m in raw_messages)
        if serialized is not None
    ]
    return {"thread_id": thread_id, "module": module, "messages": messages}


@router.get("/{module}/threads/{thread_id}/tool-calls")
async def list_tool_calls(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
    limit: int = 100,
) -> dict[str, Any]:
    """返回某会话的工具调用审计记录（按时间升序，最新在末尾）。"""
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    recorder = rt.tool_recorder
    if recorder is None:
        return {"tool_calls": []}
    records = await recorder.list_for_thread(
        str(ThreadId(module=module, raw=thread_id)), limit=max(1, min(limit, 500))
    )
    return {"tool_calls": records}


@router.get("/{module}/threads/{thread_id}/plan")
async def get_thread_plan(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    """只读计划状态（M9；M10 起读快照表）。

    plan 快照存在 ``plan_snapshots`` 表（planner 图每个状态变更点
    upsert）——**chat 轮穿插不再重置计划**（chat 图的 checkpoint 只含
    messages 通道，但表独立于图状态存活）。线程命名空间属于请求模块
    （决策 5：invoke 的 thread 永远是 ``{module}:{thread_id}``）。表缺席
    （存储后端不可用）时回退读 planner 图状态；线程从未跑过 plan 时
    返回空默认值。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    if "planner" not in rt.modules:
        raise HTTPException(status_code=503, detail="planner 模块未启用，无计划状态可读")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    if rt.plan_store is not None:
        stored = await rt.plan_store.get_plan(full_thread_id)
        if stored is not None:
            return {
                "thread_id": thread_id,
                "module": stored.get("module") or module,
                "tasks": stored.get("tasks") or [],
                "cursor": int(stored.get("cursor") or 0),
                "replans": int(stored.get("replans") or 0),
            }
    planner_graph = rt.graph("planner")
    config: RunnableConfig = {"configurable": {"thread_id": full_thread_id}}
    snapshot = await planner_graph.aget_state(config)
    values = (snapshot.values or {}) if snapshot else {}
    return {
        "thread_id": thread_id,
        "module": module,
        "tasks": values.get("tasks") or [],
        "cursor": values.get("cursor") or 0,
        "replans": values.get("replans") or 0,
    }


@router.delete("/{module}/threads/{thread_id}")
async def delete_thread(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    """删除某模块命名空间下的一个已持久化线程（仅属主）。"""
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    if rt.checkpointer is None:
        return {"deleted": False, "reason": "checkpointer unconfigured"}
    # adelete_thread 接收原始 thread_id 字符串；与 invoke/get 一致地
    # 使用 module:thread_id 命名空间。
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    await rt.checkpointer.adelete_thread(full_thread_id)
    if rt.file_store is not None:
        await rt.file_store.delete_for_thread(full_thread_id)
    if rt.thread_index is not None:
        # 索引行随线程消亡（store.delete_for_thread 也会清，这里显式
        # 覆盖 memory 未启用、purge_thread 不可用的部署形态）；计划
        # 快照同属线程作用域数据面（M10）。
        await rt.thread_index.delete_thread_index(full_thread_id)
        await rt.thread_index.delete_plan(full_thread_id)
    memory = memory_or_none(rt)
    if memory is not None:
        # 记忆级联（M6）：清该线程的滚动摘要与知识库分块；跨会话
        # 记忆刻意保留（出处仍在 source_thread_id）。
        await memory.purge_thread(full_thread_id)
    return {"deleted": True}
