"""对话与会话线程端点（H1 拆分）：invoke（SSE）、线程列表/历史/删除、工具审计。

S1 线程作用域：每个线程在 ``thread_index`` 表里有属主记录（invoke 时
upsert）。列表端点只返回**当前用户**的线程；历史/删除/工具审计端点
校验属主（404 掩蔽，不泄露线程存在性）。索引存储缺席（后端不可用或
旧版本升级前）时降级为旧行为——全库扫描 + 无属主校验，仅限本地开发。
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import replace
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent_base.core.bootstrap import UnknownModuleError
from agent_base.core.context import ATTACHMENT_CONTEXT_PREFIX
from agent_base.core.storage import ThreadIndex
from agent_base.core.storage import tree as tree_mod
from agent_base.core.storage.tree import TreeBusyError, tree_write_lock
from agent_base.core.task_routing import is_long_task
from agent_base.core.threads import ThreadId, purge_thread_data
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
    RunLockUnavailable,
    _build_capture_hook,
    _event_stream,
    _heartbeat,
    acquire_run_lock,
    sse_channel,
)
from agent_base.extensions.events import AgentEvent, PingEvent, decode_event, encode_sse
from agent_base.extensions.filestore import UploadedFileInfo
from agent_base.extensions.observability import new_request_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/agents", tags=["agents"])


async def _claim_run_lock(rt: Any, full_thread_id: str) -> Any:
    """认领线程运行权：忙 409；Redis 运行锁不可用 503（不静默降级）。"""
    try:
        lock = await acquire_run_lock(full_thread_id, redis=rt.redis)
    except RunLockUnavailable as exc:
        raise HTTPException(status_code=503, detail="运行锁服务不可用，请稍后重试") from exc
    if lock is None:
        raise HTTPException(status_code=409, detail="该线程已有任务在运行中，请等待完成后再试")
    return lock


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

    # regenerate 模式（ADR-013）忽略本字段（重发既有 human 节点的原文），
    # 因此放宽到空串、由 handler 按模式显式校验——pydantic 的 min_length
    # 无法按模式豁免（前端重新生成发空串，真实 E2E 踩过 422）。
    message: str = Field(default="", max_length=100_000)
    # thread_id 是 checkpointer 的一部分键：限定字符集与长度，避免任意
    # 字符串直接落库/进日志。
    thread_id: str | None = Field(
        default=None, max_length=128, pattern=r"^[\w.-]+$"
    )  # None -> 创建一个新 thread
    # 消息树分岔（ADR-013）：新消息挂在哪个节点之下。缺省挂在当前活跃
    # 叶子后（正常续聊）；指定某个历史节点即"从此分岔"。
    parent_node_id: str | None = Field(default=None, max_length=32)
    # 重新生成（ADR-013）：不追加新的 human 节点，在 parent_node_id（一
    # 条既有 human 消息）之下重新跑一轮，产生新的 AI 兄弟分支。
    regenerate: bool = False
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
    # 决策覆盖率校验（审查 P1-3）：interrupt 载荷里的**每个**待审批
    # tool_call_id 都必须有决策——部分决策随 resume 恢复时，未覆盖的
    # 调用会「缺省放行」执行（与审批门的存在目的相反）。多余决策同样
    # 拒绝（防误批未知调用）。执行器侧另有缺省拒绝兜底（graphs.py）。
    pending_call_ids: set[str] = set()
    for task in snapshot.tasks if snapshot else []:
        for interrupt in getattr(task, "interrupts", None) or []:
            value = getattr(interrupt, "value", None)
            if isinstance(value, dict):
                for item in value.get("pending") or []:
                    if isinstance(item, dict) and item.get("tool_call_id"):
                        pending_call_ids.add(str(item["tool_call_id"]))
    missing = sorted(pending_call_ids - set(body.decisions))
    if pending_call_ids and missing:
        raise HTTPException(
            status_code=422,
            detail=f"审批决策未覆盖全部待审批调用：缺少 {missing}",
        )
    extra = sorted(set(body.decisions) - pending_call_ids)
    if pending_call_ids and extra:
        raise HTTPException(
            status_code=422,
            detail=f"审批决策包含未待审批的调用：{extra}",
        )
    for call_id, d in body.decisions.items():
        if d.action == "modify" and d.args is None:
            raise HTTPException(
                status_code=422,
                detail=f"调用 {call_id} 的 modify 决策缺少新参数（args）",
            )
    resume_value = {
        call_id: {"action": d.action, "args": d.args} for call_id, d in body.decisions.items()
    }
    memory = memory_or_none(rt)
    # 树回写（ADR-013）：恢复轮的尾部挂在中断轮的 human 节点之下——
    # 回写按消息 id 判重，中断时已落树的前缀自动跳过；锚点缺失（指针
    # 漂移/树被并发改动）时回写自弃，下轮物化自愈。
    turn_node_id = await _interrupt_turn_anchor(rt, full_thread_id)
    on_complete = _build_capture_hook(
        memory,
        module,
        thread_id,
        graph,
        config,
        tree_store=rt.thread_index,
        full_thread_id=full_thread_id,
        turn_node_id=turn_node_id,
        redis=rt.redis,
        task_queue=rt.task_queue,
    )
    # 同线程运行互斥（修订）：恢复流与前一个在途流互斥。决策校验不落
    # 写、放在认领之前——认领点与流启动之间无 await，败方拿到干净的 409。
    run_lock = await _claim_run_lock(rt, full_thread_id)
    return StreamingResponse(
        _event_stream(
            graph,
            Command(resume=resume_value),
            config,
            thread_id,
            on_complete,
            bus=rt.redis,
            run_lock=run_lock,
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


async def _interrupt_turn_anchor(rt: Any, full_thread_id: str) -> str | None:
    """审批恢复轮的树回写锚点：指针节点向上最近的 human 节点（中断轮
    的用户消息）。树不在位或路径断裂时返回 None（回写自弃）。"""
    store = rt.thread_index
    if store is None:
        return None
    nodes = await store.list_nodes(full_thread_id)
    pointer = await store.get_current_node(full_thread_id)
    if not pointer:
        return nodes[-1].node_id if nodes and getattr(nodes[-1], "role", "") == "human" else None
    try:
        path = tree_mod.build_path(nodes, pointer)
    except tree_mod.TreeError:
        return None
    for node in reversed(path):
        if node.role == "human":
            return node.node_id
    return None


def _graph_or_404(rt: Any, module: str) -> Any:
    """按模块取图；未知模块给干净的 404（UnknownModuleError 是 KeyError
    子类，str() 会带引号包装，取 args[0]）。"""
    try:
        return rt.graph(module)
    except UnknownModuleError as exc:
        detail = exc.args[0] if exc.args else "unknown module"
        raise HTTPException(status_code=404, detail=str(detail)) from exc


@router.post("/{module}/threads/{thread_id}/continue")
async def continue_thread(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> StreamingResponse:
    """断点续跑（ADR-014）：不追加任何输入，从最后 checkpoint 继续。

    面向 miner 这类长任务管线：流中断 / 进程重启后，``astream(None)``
    从最后完成的 super-step 重放未完成节点；miner 的 extract 节点幂等
    （跳过已 done 候选），续跑不重复消耗。与 resume（审批门）的分工：
    resume 要求 pending interrupt，409 拒绝普通续跑；continue 恰好相反
    ——线程必须有已落盘的状态，但没有"待决策"语义要求。已自然跑完
    （无 pending 节点）的线程 continue 是空转，直接 done，无害。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    graph = _graph_or_404(rt, module)
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    config: RunnableConfig = {
        "recursion_limit": rt.settings.agent_recursion_limit,
        "configurable": {"thread_id": full_thread_id, "user_id": user_id},
    }
    snapshot = await graph.aget_state(config)
    if snapshot is None or not (snapshot.values or {}):
        # 未知线程在部分 checkpointer 上返回空快照而非 None。
        raise HTTPException(status_code=404, detail="该线程没有可续跑的状态")
    memory = memory_or_none(rt)
    # 续跑轮没有新 human 消息（turn_node_id=None）：记忆形成照常后台跑，
    # 树回写按消息 id 判重、自弃锚点缺失——语义与 resume 的回写一致。
    on_complete = _build_capture_hook(
        memory,
        module,
        thread_id,
        graph,
        config,
        tree_store=rt.thread_index,
        full_thread_id=full_thread_id,
        turn_node_id=None,
        redis=rt.redis,
        task_queue=rt.task_queue,
    )
    # 同线程运行互斥（修订）：续跑流与在途流互斥（快照校验不落写，
    # 放在认领之前；认领点与流启动之间无 await）。
    run_lock = await _claim_run_lock(rt, full_thread_id)
    return StreamingResponse(
        _event_stream(graph, None, config, thread_id, on_complete, bus=rt.redis, run_lock=run_lock),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


async def _resolve_tree_parent(
    store: Any,
    full_thread_id: str,
    nodes: list[Any],
    parent_node_id: str | None,
    *,
    require_role: str | None = None,
) -> Any:
    """解析新消息的挂载父节点：显式指定即"从此分岔"（校验存在性与角
    色），缺省为当前活跃叶子（指针优先，退化为 seq 最大的存活节点——
    树按 seq 单调追加，最大 seq 即最新消息）。空树返回 None（新根）。

    regenerate 模式（require_role="human"）且缺省解析落在非 human 节点
    （首轮完成后指针在 AI 叶子上——前端自然的 ``{"regenerate": true}``
    不带 parent_node_id）：向上找最近的人类节点作为挂载点（审查 P2-7
    ——此前必然 400 且报错文案指向默认解析结果，没有任何"必填"提示）；
    找不到才 400 说明。resume 侧 ``_interrupt_turn_anchor`` 同款范本。
    """
    if parent_node_id is None:
        pointer = await store.get_current_node(full_thread_id)
        if pointer:
            node = next((n for n in nodes if n.node_id == pointer and not n.deleted), None)
            if node is not None:
                if require_role is None or node.role == require_role:
                    return node
                if require_role == "human":
                    return _nearest_human_above(nodes, node)
        fallback = nodes[-1] if nodes else None
        if fallback is not None and require_role == "human" and fallback.role != "human":
            return _nearest_human_above(nodes, fallback)
        return fallback
    node = next((n for n in nodes if n.node_id == parent_node_id), None)
    if node is None or node.deleted:
        raise HTTPException(status_code=404, detail=f"分岔节点不存在：{parent_node_id}")
    if require_role is not None and node.role != require_role:
        raise HTTPException(
            status_code=400,
            detail=f"重新生成的挂载点必须是用户消息（节点 {parent_node_id} 不是）",
        )
    return node


def _nearest_human_above(nodes: list[Any], from_node: Any) -> Any:
    """沿 parent 链向上找最近的人类节点（regenerate 挂载点兜底）；找不到
    返回 None（调用方给"会话还没有用户消息"语义的 400）。"""
    by_id = {n.node_id: n for n in nodes}
    cursor = from_node.parent_id
    while cursor is not None:
        node = by_id.get(cursor)
        if node is None or node.deleted:
            break
        if node.role == "human":
            return node
        cursor = node.parent_id
    return None


async def _rollback_fresh_claim(rt: Any, claimed_fresh: bool, full_thread_id: str) -> None:
    """树写入失败时回滚本次新插的索引行（账本 C7）：失败请求不得留下
    "幽灵线程"（GET /threads 立即可见）。刷新型认领（既有线程的属主行）
    不回滚。回滚自身失败静默——索引行可在下次认领时被刷新自愈。"""
    if not claimed_fresh or rt.thread_index is None:
        return
    with contextlib.suppress(Exception):
        await rt.thread_index.delete_thread_index(full_thread_id)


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
    # 难度分流（M9）+ 长任务路由（ADR-014 决策 9）：mode 只决定调哪张
    # 图——thread 前缀、记忆 agent_id、thread_index 属主、附件绑定、记忆
    # 形成钩子全部维持请求模块不变（决策 5：图选择与线程命名空间解耦）。
    # 优先级（auto）：挖掘意图 > 长消息启发 plan > 普通对话。挖掘判定是
    # 规则（core/task_routing），miner 缺席或 TASK_ROUTING_ENABLED=false
    # 时静默回落原启发链；mode="chat" 显式绕过一切分流。
    routing_text = body.message
    # regenerate 语义（账本 C9）：本轮消息与附件都取自树上的既有 human 节点
    # ——请求携带的 message 已被忽略（ADR-013），attachments 同口径忽略，
    # 否则新附件全文会被注入一个"重发旧轮"的上下文。去重（账本 C8）在
    # 附件处理前完成：get_many 按请求序逐 id 取出，重复 id 会重复注入。
    effective_attachments: list[str] = (
        [] if body.regenerate else list(dict.fromkeys(body.attachments))
    )
    if body.regenerate and not routing_text.strip():
        # 重发既有 human 节点（ADR-013）：消息为空，路由要看**原文**——
        # 否则重发一个挖掘轮会掉回 chat 图、产出对话式回答而非管线重放
        # （账本 C5）。原文节点解析与 _resolve_tree_parent 同款：显式
        # parent 优先（须是 human），缺省沿指针取叶再向上找最近 human；
        # 多模态节点的 content 是 JSON dump，必须经 node_text 提取文本段
        # ——直接把 JSON 串喂给路由正则会扫到 base64 blob（账本 C6）。
        store = rt.thread_index
        if store is not None:
            try:
                full = str(ThreadId(module=module, raw=body.thread_id or ""))
                nodes = await store.list_nodes(full)
                target = None
                if body.parent_node_id:
                    target = next(
                        (
                            n
                            for n in nodes
                            if n.node_id == body.parent_node_id and n.role == "human"
                        ),
                        None,
                    )
                elif nodes:
                    pointer = await store.get_current_node(full)
                    leaf = (
                        next((n for n in nodes if n.node_id == pointer and not n.deleted), None)
                        if pointer
                        else None
                    ) or nodes[-1]
                    target = leaf if leaf.role == "human" else _nearest_human_above(nodes, leaf)
                if target is not None:
                    routing_text = tree_mod.node_text(target)
            except Exception:
                routing_text = ""
    use_mining = (
        body.mode == "auto" and "miner" in rt.modules and is_long_task(routing_text, rt.settings)
    )
    use_plan = body.mode == "plan" or (
        body.mode == "auto"
        and not use_mining
        and (len(routing_text) > 200 or bool(effective_attachments))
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
    graph = _graph_or_404(view, "miner" if use_mining else "planner" if use_plan else module)
    if not body.message.strip() and not body.regenerate:
        raise HTTPException(status_code=400, detail="消息不能为空")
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
    messages_input: list[Any] = []
    # 记忆上下文注入（M6d + T2.1）：冻结段（画像/记忆块/摘要，线程内
    # 快照）在前，召回段（查询相关，逐轮变化）紧随其后、贴着附件与
    # 本轮 human——头部稳定保前缀缓存，尾部变化不伤历史缓存。
    # 任何一段失败都静默降级。
    memory = memory_or_none(rt)
    # ── 消息树（ADR-013）：树模式的分岔语义与执行物化 ──────────────────
    # 树在位（thread_index 即基座存储）时：新 human 消息先落树（客户端
    # 断开也不丢消息）、指针推进；物化把父链写进 checkpointer（切分支
    # 后的 state 重写）；turn 结束后的回写由捕获钩子完成。
    store = rt.thread_index
    turn_node_id: str | None = None
    summary_nodes: list[str] = []
    # 本轮祖先链（目录 #101）：物化与摘要候选共用一次 build_path 结果。
    ancestor_path: list[Any] = []
    human_message: HumanMessage | None = None
    # 附件块先持后插（目录 #14 修复）：不再提前 append 到消息序列头部——
    # 旧顺序 [attachment, frozen, recall, human] 会让 build_model_input 的
    # 贴尾回溯在 frozen 处停止，附件块被当历史注入副本整体剔除（模型根
    # 本看不到附件）。附件改为在记忆块之后、human 之前插入，生产顺序变
    # 为 [frozen, recall, attachment, human]——回溯自 human 收集
    # [attachment, recall] 连续段后停在 frozen，两块都保留，frozen 照常
    # 提升到输入头部。
    attachment_message: SystemMessage | None = None
    if effective_attachments:
        file_store = rt.file_store
        if file_store is None:
            raise HTTPException(status_code=503, detail="附件存储未启用（存储后端不可用）")
        # 列裁剪（WP2 条目 16/85）：文本附件只取 extracted_text（不传 content
        # BLOB）；图片需要原始字节做多模态注入，再按需补取 full。
        attachment_infos = await file_store.get_many(effective_attachments, mode="text")
        image_ids = [
            info.file_id for info in attachment_infos if info.format in IMAGE_STORED_FORMATS
        ]
        if image_ids:
            full_infos = {
                info.file_id: info for info in await file_store.get_many(image_ids, mode="full")
            }
            attachment_infos = [full_infos.get(info.file_id, info) for info in attachment_infos]
        missing = set(effective_attachments) - {info.file_id for info in attachment_infos}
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
        # bind_thread 挪到认领成功之后（账本 C4）：绑定发生在 404 之前会
        # 给失败请求留下跨线程副作用——bob 对 alice 线程 invoke 404 后文件
        # 已被绑到 alice 线程，alice 删线程即级联删除 bob 的文件。
        attachments_meta = [info.meta() for info in attachment_infos]
        blocks = []
        image_parts: list[UploadedFileInfo] = []
        for info in attachment_infos:
            if info.format in IMAGE_STORED_FORMATS:
                image_parts.append(info)
                continue
            if info.extracted_text.strip():
                # 头部只留文件名与格式（目录 #15）：页数/字符数对模型价值
                # 极低，逐文件 ~15 字符的注入成本白付。
                marker = ""
                if info.truncated and info.text_len > len(info.extracted_text):
                    # 截断告知（账本 解析-05）：截断对模型完全静默时，模型
                    # 会基于残缺正文自信作答。
                    marker = (
                        f"\n[注意：正文已截断至 {len(info.extracted_text)} 字符，"
                        f"原始共 {info.text_len} 字符]"
                    )
                blocks.append(
                    f"[附件文件：{info.filename}（{info.format}）]\n{info.extracted_text}{marker}"
                )
            else:
                note = info.warning or "无法提取文本"
                blocks.append(f"[附件文件：{info.filename}]（{note}）")
        if blocks:
            attachment_message = SystemMessage(
                content=f"{ATTACHMENT_CONTEXT_PREFIX}，供回答时参考：\n\n" + "\n\n".join(blocks)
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
        human_message = HumanMessage(
            content=human_content,
            additional_kwargs={"attachments": attachments_meta},
        )
    else:
        human_message = HumanMessage(content=body.message)
    # 消息 id 必须在落树前就位（ADR-013）：树的 msg_id 判重、物化重建、
    # checkpointer 消息身份全靠它——id 缺席时 langgraph 入 state 才另发
    # 新 id，树与 state 就对不上了（human 会被重复落树）。
    if not human_message.id:
        human_message.id = tree_mod.new_node_id()
    # 同线程运行互斥（修订）：认领/树写/图执行必须整体互斥——并发 invoke
    # 会交错写同一 checkpointer 线程（事件混流、checkpoint 互相覆盖）。
    # 认领点在一切可抛校验之后（此前的 400/503 不会泄露锁）；锁由
    # _event_stream 在流终结时释放，中途异常在下方 except 释放后重抛。
    run_lock = await _claim_run_lock(rt, full_thread_id)
    try:
        # 审批互斥（账本 C3）：pending interrupt 在席时普通 invoke 不得开新轮
        # ——物化会覆盖丢弃审批、state 留下悬空 ai(tool_calls)（该分支此后
        # 每轮 400）。与 resume 的 409 对称；放在 run lock 之后检查（同线程
        # 互斥已成立，无并发窗口）。代价：每轮一次快照读（与捕获钩子的
        # aget_state 同量级，可接受）。
        snapshot = await graph.aget_state(config)
        if any(getattr(task, "interrupts", None) for task in (snapshot.tasks if snapshot else [])):
            raise HTTPException(
                status_code=409,
                detail="该线程有待审批请求，请先通过 /resume 提交决策",
            )
        # 会话索引原子认领（S1）——先于树写入（审查 P1-1：认领在树落库之后
        # 的并发窗口里，跨用户首发的败方 404 时其 human 节点与指针已写进胜
        # 方线程，message_nodes 无 user_id 列事后无法鉴别）：缺席则按本用户
        # 插入（属主/模块/标题=首条用户消息前 60 字符），在席且属主一致则仅
        # 刷新 updated_at，属主不符则不改动并以 404 拒绝。属主权威行先落定，
        # 树写入只发生在认领成功的路径上。预检（invoke 开头）与认领之间属主
        # 被并发改变（删除后被他人首发）由权威行在这里兜底——属主永不翻转。
        # （树分支的 existing/replace 式 upsert 由认领取代：树落节点前后没有
        # 其他索引写入方，认领一次性完成插入或刷新。）
        claimed_fresh = False
        if rt.thread_index is not None:
            now = time.time()
            entry = ThreadIndex(
                thread_id=full_thread_id,
                user_id=user_id,
                module=module,
                title=body.message[:60],
                created_at=now,
                updated_at=now,
            )
            # 新插 vs 刷新的区分（账本 C7）：WP2 条目 9/77 合并为一次
            # claim_or_get_thread_index（INSERT IGNORE 的 rowcount 直接给
            # created 标志，省一次预检 SELECT）；旧 fake 无此方法时回退两步。
            claim_or_get = getattr(rt.thread_index, "claim_or_get_thread_index", None)
            if claim_or_get is not None:
                claimed, claimed_fresh = await claim_or_get(entry)
            else:
                preexisting = await rt.thread_index.get_thread_index(full_thread_id)
                claimed = await rt.thread_index.claim_thread_index(entry)
                claimed_fresh = preexisting is None
            if claimed.user_id != user_id:
                raise HTTPException(status_code=404, detail=f"线程不存在：{user_thread_id}")
        if store is not None:
            # 树写临界区（ADR-013）：落 human 节点 + 推指针。Redis 在场用
            # 分布式锁，缺席退化进程内锁（本地开发 / 测试语义）。
            try:
                async with tree_write_lock(rt.redis, full_thread_id):
                    nodes = await tree_mod.ensure_thread_tree(store, graph, config, full_thread_id)
                    if body.regenerate:
                        # 重新生成：不追加 human，在既有 human 节点下重跑——
                        # 输入消息从节点重建（id 与节点 msg_id 一致，checkpointer
                        # 里的消息身份稳定）。
                        parent_node = await _resolve_tree_parent(
                            store, full_thread_id, nodes, body.parent_node_id, require_role="human"
                        )
                        if parent_node is None:
                            raise HTTPException(
                                status_code=400, detail="会话还没有消息，无法重新生成"
                            )
                        human_message = tree_mod.node_to_message(parent_node)
                    else:
                        parent_node = await _resolve_tree_parent(
                            store, full_thread_id, nodes, body.parent_node_id
                        )
                        seq = await store.next_node_seq(full_thread_id)
                        human_node = tree_mod.message_to_node(
                            human_message,
                            thread_id=full_thread_id,
                            parent_id=parent_node.node_id if parent_node is not None else None,
                            seq=seq,
                        )
                        assert human_node is not None  # human 消息恒可入树
                        if human_message.id:
                            human_node = replace(human_node, msg_id=str(human_message.id))
                        await store.append_node(human_node)
                        nodes.append(human_node)  # 锁内的路径构建需要它（避免重读）
                        turn_node_id = human_node.node_id
                        parent_node = human_node
                    await store.set_current_node(
                        full_thread_id,
                        turn_node_id or (parent_node.node_id if parent_node is not None else None),
                    )
                    # 物化父链（root→parent）——挪进树锁（审查 P2-5）：物化是
                    # REMOVE_ALL+全量替换的 state 写，锁外执行时并发 invoke 的
                    # 物化会插在本轮物化与 astream 之间，把本轮 LLM 输入换成
                    # 对方的祖先链（同分支 human 重复、跨分支上下文错支——
                    # 本轮即时污染，不是下轮可自愈的缓存脏写）。
                    if parent_node is not None:
                        # 祖先链只算一次（目录 #101）：物化与摘要候选共用
                        # 同一 build_path 结果（复制粘贴两遍是维护陷阱——
                        # 两份将来改出不一致就是 bug）。
                        ancestor_path = tree_mod.build_path(nodes, parent_node.node_id)[:-1]
                        await tree_mod.materialize_branch(graph, config, ancestor_path)
            except TreeBusyError as exc:
                await _rollback_fresh_claim(rt, claimed_fresh, full_thread_id)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except BaseException:
                # 树写失败（400 空树 regenerate / 物化异常等）回滚本次新插的
                # 索引行（账本 C7）：幽灵线程不得出现在 GET /threads 列表。
                # 刷新型认领（既有线程）不回滚——属主行不动。
                await _rollback_fresh_claim(rt, claimed_fresh, full_thread_id)
                raise
            # 摘要候选（先近后远）：冻结段的会话摘要按"当前分支最近的祖先
            # 摘要"取——分支各自的摘要独立演进。
            summary_nodes = list(reversed([node.node_id for node in ancestor_path]))
        # 附件绑定（账本 C4 + 流式-4）：认领成功**且**树写成功后才落到本
        # 线程——树写失败路径连绑定一并免掉，文件不会绑到幽灵线程
        # （索引行已回滚，孤儿清理与级联删除都够不着它）。
        if rt.file_store is not None and effective_attachments:
            await rt.file_store.bind_thread(effective_attachments, full_thread_id)
        messages_input.append(human_message)
        # 会话索引原子认领已前移到树写入之前（见上方：属主权威行先落定，
        # 树写入只发生在认领成功的路径上——审查 P1-1 的顺序修复）。
        if memory is not None:
            # 三段记忆上下文并行组装（WP2 条目 78）：互不依赖，失败各自
            # 降级 None；注入顺序保持 frozen → summary → recall 不变。
            gathered = await asyncio.gather(
                memory.compose_context(
                    user_id=user_id,
                    agent_id=module,
                    thread_id=full_thread_id,
                ),
                memory.summary_context(
                    user_id=user_id,
                    agent_id=module,
                    thread_id=full_thread_id,
                    summary_nodes=summary_nodes,
                ),
                memory.recall_context(user_id=user_id, query=body.message),
                return_exceptions=True,
            )
            memory_blocks: list[str | None] = []
            for result in gathered:
                if isinstance(result, BaseException):
                    logger.warning("memory: 上下文段组装异常（本轮跳过该段）", exc_info=result)
                    memory_blocks.append(None)
                else:
                    memory_blocks.append(result)
            context_block, summary_block, recall_block = memory_blocks
            for block in (context_block, summary_block, recall_block):
                if block:
                    messages_input.insert(-1, SystemMessage(content=block))
        # 附件块最后插入（目录 #14）：落位在记忆块之后、human 之前——
        # 旧位置（序列头部）会被贴尾回溯的 frozen 停止点遮挡，附件全文
        # 被当历史副本剔除（解析与注入成本全白花）。无记忆时附件紧贴
        # human，回溯照常收集。
        if attachment_message is not None:
            messages_input.insert(-1, attachment_message)
    except BaseException:
        await run_lock.release()
        raise
    # 会话索引写入已前移为原子认领（见上方：claim 在树写临界区之前一次
    # 性完成插入或刷新——树分支的 get→upsert 两步形态在此不再保留，退回
    # 即丢掉属主永不翻转的原子性保证，审查 F4）。
    # 记忆形成（M6c + ADR-013）：轮次正常完成后在后台跑树回写与
    # 抽取/整合/画像/摘要。需要形成管线可用（llm 已装配）或树在位。
    on_complete = _build_capture_hook(
        memory,
        module,
        user_thread_id,
        graph,
        config,
        tree_store=rt.thread_index,
        full_thread_id=full_thread_id,
        turn_node_id=turn_node_id,
        redis=rt.redis,
        task_queue=rt.task_queue,
    )
    return StreamingResponse(
        _event_stream(
            graph,
            {"messages": messages_input},
            config,
            user_thread_id,
            on_complete,
            bus=rt.redis,
            run_lock=run_lock,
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

    async def _mirror() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)

        async def _relay() -> None:
            # 订阅→解码→入队；连接断开（Redis 抖动/关停）时送哨兵结束流
            # ——客户端按 SSE 惯例重连，期间事件不补发（at-most-once）。
            # 订阅生成器持引用并显式 aclose（审查 P2-2）：依赖 GC 触发
            # asyncgen finalizer 会让 pubsub 订阅与池连接滞留到下个回收
            # 周期——pool_max_connections=20 下反复重连可能瞬时耗尽池。
            agen = redis.pubsub_messages(sse_channel(thread_id))
            try:
                async for payload in agen:
                    event = decode_event(payload)
                    if event is not None:
                        await queue.put(event)
            finally:
                with contextlib.suppress(Exception):
                    await agen.aclose()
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
    after_seq: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int | None, Query(ge=1, le=1000)] = None,
) -> dict[str, Any]:
    """返回某会话沿当前活跃分支的消息历史（供前端恢复会话显示）。

    树在位（ADR-013）时从 ``message_nodes`` 沿活跃指针读——树是会话的
    唯一事实源，每条消息带 ``node_id``（前端树交互的锚点）；遗留线程
    首次访问时从 checkpointer 幂等迁移。树缺席（存储后端不可用）时
    降级为旧版 checkpointer 快照读取（本地开发语义）。
    """
    rt = get_runtime(request)
    graph = _graph_or_404(rt, module)
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    # thread id 按模块划分命名空间，与 invoke 端点保持一致。
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    config: RunnableConfig = {"configurable": {"thread_id": full_thread_id}}
    store = rt.thread_index
    if store is not None:
        # ensure_thread_tree 是"见空即迁移"的写操作（审查 P1-2）：必须在树
        # 写锁内调用——与 tree.py 的 _load_tree 同款纪律（"调用方必须已持
        # 有会话树写锁，否则两个并发首访会各迁移一条根链"）。前端恢复会话
        # 与树面板并发拉取（或双标签页）即可触发双根链。
        try:
            async with tree_write_lock(rt.redis, full_thread_id):
                nodes = await tree_mod.ensure_thread_tree(store, graph, config, full_thread_id)
                pointer = await store.get_current_node(full_thread_id)
        except TreeBusyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        path: list[Any] = []
        if pointer:
            try:
                path = tree_mod.build_path(nodes, pointer)
            except tree_mod.TreeError:
                path = []
        next_cursor: int | None = None
        if after_seq is not None:
            path = [node for node in path if node.seq > after_seq]
        if limit is not None:
            page_size = max(1, limit)
            if len(path) > page_size:
                next_cursor = int(path[page_size - 1].seq)
                path = path[:page_size]
        messages = [
            serialized
            for serialized in (tree_mod.serialize_history_node(node) for node in path)
            if serialized is not None
        ]
        response: dict[str, Any] = {
            "thread_id": thread_id,
            "module": module,
            "messages": messages,
        }
        if limit is not None:
            response["next_cursor"] = next_cursor
        return response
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
    offset: int = 0,
    since: float | None = None,
    until: float | None = None,
) -> dict[str, Any]:
    """返回某会话的工具调用审计记录（按时间升序，最新在末尾）。

    支持 ``offset`` 分页与 ``since``/``until``（unix 秒）时间窗；
    响应附 ``total`` 与 ``next_offset``（无更多时为 null）。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
    if since is not None and until is not None and until < since:
        raise HTTPException(status_code=400, detail="until must be >= since")
    await _thread_owner_or_404(rt, module, thread_id, user_id)
    recorder = rt.tool_recorder
    if recorder is None:
        return {"tool_calls": []}
    full_thread_id = str(ThreadId(module=module, raw=thread_id))
    page_limit = max(1, min(limit, 500))
    page_offset = max(0, offset)
    count_fn = getattr(recorder, "count_for_thread", None)
    total = (
        await count_fn(full_thread_id, since_ts=since, until_ts=until)
        if count_fn is not None
        else None
    )
    records = await recorder.list_for_thread(
        full_thread_id,
        limit=page_limit,
        offset=page_offset,
        since_ts=since,
        until_ts=until,
    )
    if total is not None:
        next_offset = page_offset + page_limit if page_offset + page_limit < total else None
    else:
        next_offset = page_offset + page_limit if len(records) >= page_limit else None
    return {"tool_calls": records, "total": total, "next_offset": next_offset}


@router.get("/{module}/threads/{thread_id}/plan")
async def get_thread_plan(
    module: str,
    thread_id: _ThreadPathParam,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> dict[str, Any]:
    """只读计划状态（M9；M10 起读快照表）。

    plan 快照存在 ``plan_snapshots`` 表（planner/miner 图在每个状态变更
    点 upsert）——**chat 轮穿插不再重置计划**（chat 图的 checkpoint 只
    含 messages 通道，但表独立于图状态存活）。线程命名空间属于请求模块
    （决策 5：invoke 的 thread 永远是 ``{module}:{thread_id}``）。表缺席
    且 planner 在位时回退读 planner 图状态；两者皆无 503。快照读取不
    要求 planner 在位——miner-only 部署的挖掘进度同样从表读（修订：
    此前的 503 门把 miner 线程的进度查询全部拦死）。
    """
    rt = get_runtime(request)
    if not known_module(rt, module):
        raise HTTPException(status_code=404, detail=f"unknown module {module!r}")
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
    if "planner" in rt.modules:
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
    raise HTTPException(status_code=503, detail="无计划快照且 planner 模块未启用，无计划状态可读")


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
    try:
        await purge_thread_data(rt, full_thread_id)
    except TreeBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"deleted": True}
