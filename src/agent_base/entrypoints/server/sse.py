"""SSE 流式契约的生产端（H1 拆分）：生产者 / 心跳 / 事件流 / 记忆形成钩子。

取消传播：客户端断开会取消生产者任务，从而取消正在进行的 ``astream``
与随之而来的 LLM 请求——token 消耗随即停止，而不是在后台跑完。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator, Coroutine
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agent_base.core import redis_keys
from agent_base.core.context import is_injected_system
from agent_base.core.contracts import MemoryServicePort
from agent_base.core.memory_scope import set_memory_scope
from agent_base.core.storage import tree as tree_mod
from agent_base.core.storage.tree import TreeBusyError
from agent_base.core.threads import ThreadId
from agent_base.entrypoints.server.background import spawn_background
from agent_base.entrypoints.server.serializers import _extract_text
from agent_base.extensions.events import (
    AgentEvent,
    ApprovalRequest,
    ApprovalRequestEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    PingEvent,
    PlanEvent,
    SourcesEvent,
    StepEvent,
    ToolCallEvent,
    encode_sse,
)
from agent_base.extensions.metrics import LOCK_METRICS, SERVER_METRICS
from agent_base.extensions.observability import get_request_id, get_trace_id

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.extensions.redissvc import RedisService

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 15.0

# SSE 事件队列上限：慢客户端（半开连接、不读数据）停止消费时，生产者在
# 队列满后阻塞等待——内存有界，背压自然传导到 LLM 流。ping 允许丢弃。
SSE_QUEUE_MAXSIZE = 256

# SSE 镜像队列上限（每流一个）：生产者只做 put_nowait、不等待 Redis；
# 队列满（Redis 慢/不可用）时丢弃并计数——镜像本就是 at-most-once 的
# best-effort 旁路，绝不能反向阻塞或拖垮主对话流（ADR-012）。
SSE_MIRROR_QUEUE_MAXSIZE = 256

# 镜像队列满丢弃告警的限频步长：第 1 次与之后每 N 次丢弃记一条 warning。
SSE_MIRROR_DROP_WARN_EVERY = 100


def sse_channel(thread_id: str) -> str:
    """线程的 SSE 镜像频道名（ADR-012；键前缀由 RedisService 统一拼接）。"""
    return redis_keys.sse_channel(thread_id)


# 同线程运行互斥（WP1 条目 27/28）：一个线程同时只允许一个图执行流——
# 并发 invoke/continue/resume 会交错写同一 checkpointer 线程（事件混流、
# checkpoint 互相覆盖）。Redis 在场时用分布式锁 ``lock:run:{thread_id}``
# （SET NX PX + token + Lua 安全释放 + 后台续租），多 worker 下同样互斥；
# Redis 缺席或故障时回退进程内锁（单进程语义不变）。
# 键带循环 id：asyncio.Lock 绑定创建它的循环，跨循环复用会抛
# "bound to a different event loop"（tree._process_lock_for 同款纪律）。
_RUN_LOCKS: dict[tuple[int, str], asyncio.Lock] = {}

# 运行锁 TTL 与续租间隔（秒）：长流式对话超过 TTL 时由后台任务续租。
RUN_LOCK_TTL_SECONDS = 60
RUN_LOCK_RENEW_INTERVAL_SECONDS = RUN_LOCK_TTL_SECONDS / 3


def _run_lock_for(full_thread_id: str) -> asyncio.Lock:
    loop_key = id(asyncio.get_running_loop())
    return _RUN_LOCKS.setdefault((loop_key, full_thread_id), asyncio.Lock())


def _cleanup_run_lock(lock: asyncio.Lock) -> None:
    """无主锁清理（账本 流式-9）：_RUN_LOCKS 条目随线程数无界累积。

    解锁后无等待者即回收——release 与 pop 之间无 await，单循环内原子；
    等待者可能持有同一对象引用，仅在零等待时移除。
    """
    for key, candidate in list(_RUN_LOCKS.items()):
        if (
            candidate is lock
            and not candidate.locked()
            and not getattr(candidate, "_waiters", None)
        ):
            _RUN_LOCKS.pop(key, None)
            break


class RunLockUnavailable(RuntimeError):
    """Redis 运行锁不可用，无法建立跨 worker 互斥（调用方应拒绝请求）。"""


class RunLock:
    """线程运行权锁：进程内 ``asyncio.Lock`` 或 Redis 分布式锁（带续租）。

    调用方只依赖 ``await release()``；``_event_stream`` 在 finally 释放，
    断连/异常路径都覆盖。分布式锁同时持有进程内门（防止 Redis 故障/恢复
    窗口内同进程并发），续租任务与租约看门狗在释放时取消；续租返回 False
    （锁已易主）或租约到期未续租时置 ``lost`` 事件，通知流中止受保护图执行。
    """

    def __init__(
        self,
        *,
        thread_id: str,
        local_lock: asyncio.Lock | None = None,
        redis: RedisService | None = None,
        token: str | None = None,
        ttl_seconds: int = RUN_LOCK_TTL_SECONDS,
        renew_interval: float | None = None,
    ) -> None:
        self.thread_id = thread_id
        self._local_lock = local_lock
        self._redis = redis
        self._token = token
        self._ttl_seconds = ttl_seconds
        self._renew_interval = renew_interval
        self._renewer: asyncio.Task[Any] | None = None
        self._watchdog: asyncio.Task[Any] | None = None
        self._released = False
        self._acquired_at = time.monotonic()
        self._lost = asyncio.Event()
        self._last_renewed_at = time.monotonic()

    @property
    def distributed(self) -> bool:
        """是否持有 Redis 分布式锁（False = 进程内锁）。"""
        return self._redis is not None and self._token is not None

    @property
    def renewing(self) -> bool:
        """续租任务是否仍在运行（测试/诊断用）。"""
        return self._renewer is not None and not self._renewer.done()

    @property
    def lost(self) -> asyncio.Event:
        """租约丢失事件：置位后受保护图必须中止。"""
        return self._lost

    async def wait_lost(self) -> None:
        await self._lost.wait()

    def start_renewal(self) -> None:
        """启动后台续租（仅分布式锁；进程内锁无 TTL 概念）。"""
        if not self.distributed or self._renewer is not None:
            return
        interval = (
            self._renew_interval if self._renew_interval is not None else self._ttl_seconds / 3
        )
        self._renewer = asyncio.create_task(
            self._renew_loop(interval), name=f"run-lock-renew:{self.thread_id}"
        )
        self._watchdog = asyncio.create_task(
            self._watchdog_loop(), name=f"run-lock-watch:{self.thread_id}"
        )

    async def _watchdog_loop(self) -> None:
        """独立于续租心跳的租约到期看门狗：到点未续租立即置 lost。"""
        while not self._released and not self._lost.is_set():
            deadline = self._last_renewed_at + self._ttl_seconds
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
                continue
            if self._released or self._lost.is_set():
                return
            if time.monotonic() >= self._last_renewed_at + self._ttl_seconds:
                logger.warning("run lock: 租约到期未续租，判定丢失（thread=%s）", self.thread_id)
                self._lost.set()
                return

    async def _renew_loop(self, interval: float) -> None:
        assert self._redis is not None and self._token is not None
        key = redis_keys.run_lock(self.thread_id)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._redis.renew_lock(
                    key, self._token, ttl_seconds=self._ttl_seconds
                )
            except Exception:
                # 瞬时 Redis 异常不杀续租任务（与 tree_write_lock 同口径）：
                # 下个心跳重试；但异常持续超过 TTL 时租约已过期，必须置 lost。
                if time.monotonic() - self._last_renewed_at >= self._ttl_seconds:
                    logger.warning(
                        "run lock: 续租持续失败超过 TTL，租约已失效（thread=%s）",
                        self.thread_id,
                    )
                    self._lost.set()
                    return
                logger.warning("run lock: 续租请求失败（下个心跳重试）", exc_info=True)
                continue
            if not renewed:
                logger.warning("run lock: 锁已易主，停止续租（thread=%s）", self.thread_id)
                self._lost.set()
                return
            self._last_renewed_at = time.monotonic()

    async def release(self) -> None:
        """释放运行权（幂等）：取消续租任务，再释放 Redis 锁或进程内锁。"""
        if self._released:
            return
        self._released = True
        for task in (self._renewer, self._watchdog):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._renewer = None
        self._watchdog = None
        if self.distributed:
            assert self._redis is not None and self._token is not None
            try:
                await self._redis.release_lock(redis_keys.run_lock(self.thread_id), self._token)
            except Exception:
                logger.warning("run lock: 释放失败（TTL 兜底过期）", exc_info=True)
        if self._local_lock is not None:
            self._local_lock.release()
            _cleanup_run_lock(self._local_lock)
        LOCK_METRICS.observe_hold("run", time.monotonic() - self._acquired_at)


async def acquire_run_lock(
    full_thread_id: str,
    *,
    redis: RedisService | None = None,
    ttl_seconds: int = RUN_LOCK_TTL_SECONDS,
    renew_interval: float | None = None,
) -> RunLock | None:
    """非阻塞认领线程的运行权；已被持有（流在跑）返回 None → 调用方 409。

    Redis 在场时用分布式锁（``lock:run:{thread_id}``，非阻塞 SET NX PX，
    后台续租），并始终持有进程内门；Redis 获取失败抛 ``RunLockUnavailable``
    （不静默降级）。返回的锁由 ``_event_stream`` 在 finally
    ``await release()``——断连/异常路径都覆盖。
    """
    started = time.monotonic()
    local = _run_lock_for(full_thread_id)
    if local.locked():
        LOCK_METRICS.timeout("run")
        return None
    await local.acquire()
    if redis is not None:
        key = redis_keys.run_lock(full_thread_id)
        try:
            token = await redis.acquire_lock(
                key, ttl_seconds=ttl_seconds, acquire_timeout_seconds=0.0
            )
        except asyncio.CancelledError:
            local.release()
            _cleanup_run_lock(local)
            raise
        except Exception as exc:
            local.release()
            _cleanup_run_lock(local)
            logger.warning(
                "run lock: Redis 不可用，拒绝请求（thread=%s）",
                full_thread_id,
                exc_info=True,
            )
            raise RunLockUnavailable(f"run lock unavailable for {full_thread_id}") from exc
        if token is None:
            local.release()
            _cleanup_run_lock(local)
            LOCK_METRICS.timeout("run")
            return None
        LOCK_METRICS.observe_wait("run", time.monotonic() - started)
        lock = RunLock(
            thread_id=full_thread_id,
            local_lock=local,
            redis=redis,
            token=token,
            ttl_seconds=ttl_seconds,
            renew_interval=renew_interval,
        )
        lock.start_renewal()
        return lock
    LOCK_METRICS.observe_wait("run", time.monotonic() - started)
    return RunLock(thread_id=full_thread_id, local_lock=local)


class _SseMirror:
    """单流的 SSE 镜像发布器（ADR-012）：无阻塞入队 + 单消费者保序发布。

    每个流一个实例，持一条有界队列。``submit`` 只做 ``put_nowait``（满则
    丢弃并计数，绝不阻塞主流）；``start`` 起的消费者任务按 FIFO 顺序逐条
    ``await bus.publish``——单条失败只记 warning，后续事件照常发送。
    """

    def __init__(
        self,
        bus: RedisService,
        channel: str,
        *,
        maxsize: int = SSE_MIRROR_QUEUE_MAXSIZE,
    ) -> None:
        self._bus = bus
        self._channel = channel
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        self._task: asyncio.Task[Any] | None = None
        self.dropped = 0

    @property
    def task(self) -> asyncio.Task[Any] | None:
        return self._task

    def start(self) -> asyncio.Task[Any]:
        """启动单消费者（经 spawn_background：强引用登记 + 异常落日志）。"""
        if self._task is None:
            self._task = spawn_background(self._run(), name="sse-mirror")
        return self._task

    def submit(self, payload: str) -> None:
        """镜像入队（非阻塞）；队列满说明 Redis 跟不上，丢弃并计数。"""
        try:
            self._queue.put_nowait(payload)
        except asyncio.QueueFull:
            self.dropped += 1
            SERVER_METRICS.inc("sse_mirror_dropped_total")
            if self.dropped == 1 or self.dropped % SSE_MIRROR_DROP_WARN_EVERY == 0:
                logger.warning(
                    "sse: 镜像队列已满，已丢弃 %d 条镜像事件（at-most-once，不影响本地流）",
                    self.dropped,
                )

    async def _run(self) -> None:
        while True:
            payload = await self._queue.get()
            try:
                await self._bus.publish(self._channel, payload)
            except Exception:
                logger.warning("sse: 事件镜像发布失败（不影响本地流）", exc_info=True)


async def _emit(
    queue: asyncio.Queue[AgentEvent | None],
    event: AgentEvent,
    mirror: _SseMirror | None = None,
) -> None:
    """事件进本地队列（主链路，唯一事实源），并 best-effort 投递到镜像队列。

    镜像（ADR-012）只在有界队列里 ``put_nowait``，由每流的单消费者顺序
    ``publish``——主流绝不内联等待 Redis 往返。Pub/Sub 是 at-most-once：
    镜像入队或发布失败都不影响本连接的对话流。
    """
    await queue.put(event)
    if mirror is not None:
        mirror.submit(event.model_dump_json())


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")


def _safe_error_text(exc: BaseException) -> str:
    """给客户端的错误摘要：类型名 + 消息，URL 脱敏、长度封顶。

    收 BaseException（账本 流式-2）：SystemExit/KeyboardInterrupt 也走
    error 帧，不能在观测/脱敏层就把它们拒之门外。

    原始 ``str(exc)`` 可能携带内部端点、文件路径等部署细节；完整堆栈
    已经带着 request_id 进了服务端日志，客户端只需要可行动的摘要。
    """
    text = _URL_RE.sub("<redacted-url>", f"{type(exc).__name__}: {exc}")
    return text[:300]


def _decode_custom_event(payload: Any) -> AgentEvent | None:
    """把模块/工具经 custom stream 发来的载荷校验成契约事件。

    模块与前端之间的每一个事件都必须经过封闭的 Pydantic 模型（M3.5
    的安全前提：坏掉/恶意的模块不能把未校验数据直接透给浏览器）。
    未知类型或畸形载荷被丢弃并记日志——事件是尽力而为的旁路信号，
    绝不让它打断对话流。
    """
    if not isinstance(payload, dict):
        logger.warning("sse: dropping non-dict custom event: %r", type(payload).__name__)
        return None
    kind = payload.get("type")
    try:
        if kind == "step":
            return StepEvent.model_validate(payload)
        if kind == "sources":
            return SourcesEvent.model_validate(payload)
        if kind == "tool_call":
            return ToolCallEvent.model_validate(payload)
        if kind == "plan":
            return PlanEvent.model_validate(payload)
    except ValueError as exc:
        logger.warning("sse: dropping malformed %r event: %s", kind, exc)
        return None
    logger.warning("sse: dropping unknown custom event type: %r", kind)
    return None


def _decode_interrupt_event(interrupts: Any, user_thread_id: str) -> ApprovalRequestEvent | None:
    """把 LangGraph 的 ``__interrupt__`` 更新翻译成审批请求事件（ADR-005）。

    目前唯一的 interrupt 源是审批门（载荷形如 ``{"pending": [...]}``）；
    未知载荷形状记日志丢弃——未来新增 interrupt 源时在此分派。审批事件
    之后 ``_produce`` 会照常发出 done：本轮的语义是"暂停待审批"，
    客户端凭 thread_id + tool_call_id 调 resume 端点续流。
    """
    for entry in interrupts if isinstance(interrupts, (list, tuple)) else ():
        value = getattr(entry, "value", None)
        if not isinstance(value, dict):
            continue
        pending = value.get("pending")
        if not isinstance(pending, list):
            continue
        try:
            requests = [ApprovalRequest.model_validate(item) for item in pending]
        except ValueError as exc:
            logger.warning("sse: dropping malformed approval interrupt: %s", exc)
            return None
        return ApprovalRequestEvent(thread_id=user_thread_id, requests=requests)
    logger.warning("sse: dropping unknown interrupt payload: %r", interrupts)
    return None


def _task_queue_supports(task_queue: Any, task_type: str) -> bool:
    supports = getattr(task_queue, "supports", None)
    return True if supports is None else bool(supports(task_type))


def _build_capture_hook(
    runtime_memory: MemoryServicePort | None,
    module: str,
    user_thread_id: str,
    graph: Any,
    config: RunnableConfig,
    *,
    tree_store: Any = None,
    full_thread_id: str = "",
    turn_node_id: str | None = None,
    redis: Any = None,
    task_queue: Any = None,
) -> Coroutine[Any, Any, None] | None:
    """构造轮次完成后的回调（M6c + ADR-013）；两条管线都不可用时 None。

    回调做两件事（都失败安全，互不影响）：

    - **树回写**（tree_store 在场时）：从 checkpointer 快照取本轮完整
      消息，按消息 id 把新增的 AI/tool 消息追加回消息树（幂等——审批
      恢复轮与中断轮的重叠自动跳过），指针推进到本轮真实叶子。回写是
      **树写操作，必须在会话树写锁内执行**——否则与并发的 invoke 落
      节点/维护操作在 ``next_node_seq`` 上竞态，seq 重复会打乱树结构；
      锁等待超时被内层兜底捕获，本轮回写自弃、下轮物化自愈；
    - **记忆形成**（管线可用时）：同一次快照交给 ``capture_turn``，
      树模式下摘要键控到本轮叶子节点、先近后远地继承祖先摘要。

    返回的是**已创建的协程对象**：仅当本轮正常完成（含审批暂停）时才
    由 ``_produce`` 经 ``spawn_background`` 调度——流异常/客户端断开
    路径下它从未 await（H4）；此时树少一轮尾巴，下轮物化自愈。
    """
    memory = runtime_memory
    memory_ready = memory is not None and memory.capture_ready()
    if not memory_ready and tree_store is None:
        return None

    async def _capture() -> None:
        try:
            snapshot = await graph.aget_state(config)
            messages = (snapshot.values or {}).get("messages", []) if snapshot else []
            if not messages:
                return
            checkpoint_id = ""
            checkpoint_ns = ""
            snapshot_config = getattr(snapshot, "config", None)
            if isinstance(snapshot_config, dict):
                configurable = snapshot_config.get("configurable") or {}
                if isinstance(configurable, dict):
                    checkpoint_id = str(configurable.get("checkpoint_id") or "")
                    checkpoint_ns = str(configurable.get("checkpoint_ns") or "")
            raw_user = (config.get("configurable") or {}).get("user_id")
            user_id = raw_user if isinstance(raw_user, str) and raw_user else "default"
            leaf_node_id = turn_node_id
            prior_nodes: list[str] = []
            covered: int | None = None
            if tree_store is not None:
                try:
                    async with tree_mod.tree_write_lock(redis, full_thread_id):
                        leaf_node_id = await tree_mod.append_turn_tail(
                            tree_store, full_thread_id, messages, after_node_id=turn_node_id
                        )
                        # 树上下文（叶子祖先链）只服务记忆摘要的"先近后远"
                        # 查找序——记忆管线缺席时整段是纯浪费（perf，2026-12-25）：
                        # 每轮多一次全量节点读 + build_path，全部结果无人消费。
                        if leaf_node_id is not None and memory is not None and memory_ready:
                            context = await tree_mod.tree_turn_context(
                                tree_store, full_thread_id, leaf_node_id
                            )
                            prior_nodes = list(context.get("ancestors") or [])
                            covered = len([m for m in messages if not is_injected_system(m)])
                except TreeBusyError:
                    logger.warning("tree: 会话树写锁等待超时，本轮回写自弃（下轮物化自愈）")
                    leaf_node_id = turn_node_id
            if memory is not None and memory_ready:
                full_tid = str(ThreadId(module=module, raw=user_thread_id))
                if task_queue is not None and _task_queue_supports(task_queue, "memory_capture"):
                    try:
                        await task_queue.publish(
                            "memory_capture",
                            {
                                "user_id": user_id,
                                "agent_id": module,
                                "thread_id": full_tid,
                                "turn_node_id": leaf_node_id,
                                "checkpoint_id": checkpoint_id,
                                "checkpoint_ns": checkpoint_ns,
                                "covered": covered,
                            },
                            headers={
                                "request_id": get_request_id(),
                                "trace_id": get_trace_id(),
                            },
                        )
                        return
                    except Exception:
                        logger.warning("memory: capture 入队失败，回退进程内执行", exc_info=True)
                await memory.capture_turn(
                    user_id=user_id,
                    agent_id=module,
                    thread_id=full_tid,
                    messages=messages,
                    summary_node=leaf_node_id,
                    prior_summary_nodes=prior_nodes,
                    covered_message_count=covered,
                )
        except Exception:
            logger.warning("memory: 后台记忆形成失败（不影响对话）", exc_info=True)

    return _capture()


async def _produce(
    queue: asyncio.Queue[AgentEvent | None],
    graph: Any,
    input_value: Any,
    config: RunnableConfig,
    user_thread_id: str,
    on_complete: Coroutine[Any, Any, None] | None = None,
    mirror: _SseMirror | None = None,
) -> None:
    """把图事件推入队列；用哨兵值终止。

    ``input_value``：新轮是 ``{"messages": [...]}``；审批恢复（ADR-005）
    是 ``Command(resume=...)``——两者对 ``astream`` 是同一种输入。

    ``on_complete``（M6c）：轮次正常完成后触发的后台回调（记忆形成管
    线）。经 ``spawn_background`` 独立调度（持强引用、异常落日志）——
    不阻塞哨兵送达，客户端中途断开或本轮出错时不会被调用。

    ``mirror``（ADR-012）：Redis 在场时每个契约事件经镜像队列顺序发布到
    ``sse:{thread_id}`` 频道（best-effort、不阻塞主流，见 ``_emit``）。

    记忆作用域（M6e）：在这里设置 ContextVar——图节点与工具都运行在
    本任务上下文里，记忆工具据此拿到 user/thread（工具池的
    ``_TimeoutTool`` 现已转发 RunnableConfig，ContextVar 是双保险）。
    """
    _configurable = config.get("configurable") or {}
    _raw_user = _configurable.get("user_id")
    set_memory_scope(
        _raw_user if isinstance(_raw_user, str) and _raw_user else "default",
        str(_configurable.get("thread_id") or ""),
    )
    running: set[str] = set()
    try:
        stream: Any = graph.astream(
            input_value,
            config,
            # custom：工具通过 get_stream_writer 发的 UI 事件（M3.5）——
            # 联网搜索的进度步骤与来源引用由此到达前端。
            stream_mode=["messages", "updates", "custom"],
        )
        async for mode, payload in stream:
            if mode == "messages":
                chunk, metadata = payload
                node = str(metadata.get("langgraph_node") or "")
                if node and node not in running:
                    running.add(node)
                    await _emit(queue, StepEvent(name=node, status="running"), mirror)
                # supervisor 模板（react agent）的模型节点是非流式调用，
                # 回复以完整 AIMessage（非逐 token 的 AIMessageChunk）经
                # messages 模式的节点输出路径到达——必须一并接收，否则
                # supervisor 对话一个 delta 都发不出去（前端只能靠事后
                # 对账补内容，短回复会整条丢失）。chunk 是 AIMessage 的
                # 子类；同一消息的完整发射已被按 id 去重，不会双发。
                if isinstance(chunk, AIMessage) and chunk.content:
                    await _emit(queue, DeltaEvent(content=_extract_text(chunk.content)), mirror)
            elif mode == "custom":
                event = _decode_custom_event(payload)
                if event is not None:
                    await _emit(queue, event, mirror)
            elif mode == "updates":
                # 审批门（ADR-005）：__interrupt__ 更新翻译为契约事件；
                # 其余 __ 前缀键（如 __end__）照旧跳过。
                interrupts = payload.get("__interrupt__") if isinstance(payload, dict) else None
                if interrupts:
                    approval = _decode_interrupt_event(interrupts, user_thread_id)
                    if approval is not None:
                        await _emit(queue, approval, mirror)
                for node in payload:
                    if str(node).startswith("__"):
                        continue
                    await _emit(queue, StepEvent(name=str(node), status="completed"), mirror)
        await _emit(queue, DoneEvent(thread_id=user_thread_id), mirror)
        if on_complete is not None:
            # 独立任务：随后的哨兵与 finally 取消都不影响它跑完。
            spawn_background(on_complete, name="memory-capture")
    except asyncio.CancelledError:
        raise  # 客户端断开的正常取消语义：finally 收尾。
    except BaseException as exc:
        # SystemExit/KeyboardInterrupt 也给 error 帧并按取消语义收尾（账本
        # 流式-2）：裸 except Exception 放行后客户端无 error/done 帧，且
        # BaseException 从任务重抛会杀死事件循环。工具里 sys.exit() 可达。
        logger.exception("sse: stream failed (base exception)")
        # error 帧同样走 _emit 双写（账本 流式-3）：观察端点/跨实例镜像
        # 必须能感知本轮已死，而不是戛然而止。
        await _emit(queue, ErrorEvent(message=_safe_error_text(exc)), mirror)
    finally:
        # 哨兵送达：正常终结时消费者会排空队列。取消路径（客户端断开）
        # 消费端已死、队列可能满——等待必须有界（账本 流式-1：此前无界
        # 自旋，取消只投递一次，sleep 不再抛 CancelledError，循环永不
        # 退出 → gather 不返回 → run lock 永不释放）。有界后放弃投递：
        # 客户端已断开，丢弃哨兵无害。
        for _ in range(120):  # ~6s 上界
            try:
                queue.put_nowait(None)
                break
            except asyncio.QueueFull:
                await asyncio.sleep(0.05)


async def _heartbeat(queue: asyncio.Queue[AgentEvent | None]) -> None:
    """每隔一段时间发出一个 ping，让空闲的流保持打开。

    ping 是可丢弃的保活信号：队列满（慢客户端背压）时直接丢，
    不与关键事件争抢容量。
    """
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(PingEvent())


async def _event_stream(
    graph: Any,
    input_value: Any,
    config: RunnableConfig,
    user_thread_id: str,
    on_complete: Coroutine[Any, Any, None] | None = None,
    bus: RedisService | None = None,
    run_lock: RunLock | None = None,
) -> AsyncIterator[str]:
    """一次对话轮（或审批恢复轮）的 SSE 帧（契约事件，已编码）。

    ``bus``（ADR-012）：Redis 在场时每个事件经每流一个的镜像队列交给
    单消费者顺序发布到 ``sse:{thread_id}`` 频道——本地队列仍是本连接
    的唯一事实源，镜像仅供跨实例观察端点订阅，且不内联等待 Redis。

    ``run_lock``（运行互斥）：调用方经 ``acquire_run_lock`` 认领的线程
    运行权，在 finally 释放（取消/异常路径都覆盖）——释放前先等内部
    任务（生产者、心跳、镜像消费者）终结，避免下一个流与尚在收尾的
    本流交叠。
    """
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    mirror: _SseMirror | None = None
    if bus is not None:
        mirror = _SseMirror(bus, sse_channel(user_thread_id))
        mirror.start()
    producer = spawn_background(
        _produce(queue, graph, input_value, config, user_thread_id, on_complete, mirror),
        name="sse-producer",
    )
    heartbeat = asyncio.create_task(_heartbeat(queue))
    lease_watch: asyncio.Task[Any] | None = None
    if run_lock is not None and run_lock.distributed:

        async def _watch_lease() -> None:
            await run_lock.wait_lost()
            producer.cancel()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(ErrorEvent(message="运行锁已失效，本轮已中止"))

        lease_watch = asyncio.create_task(_watch_lease(), name="sse-lease-watch")
    try:
        # 立即发出存活信号，让客户端（和代理）在第一个模型 token
        # 到达之前就知道流已打开。
        yield encode_sse(PingEvent())
        while True:
            event = await queue.get()
            if event is None:
                break
            yield encode_sse(event)
    finally:
        # 客户端断开会走到这里：取消内部任务，使正在进行的 LLM 请求
        # 中止（token 消耗停止）；镜像消费者一并取消（at-most-once：
        # 未发布的残余镜像随流终结丢弃，绝不拖住 run lock 释放）。
        for task in (producer, heartbeat):
            task.cancel()
        internal: list[asyncio.Task[Any]] = [producer, heartbeat]
        if lease_watch is not None:
            lease_watch.cancel()
            internal.append(lease_watch)
        if mirror is not None and mirror.task is not None:
            mirror.task.cancel()
            internal.append(mirror.task)
        # 二次取消防护（R3-2）：uvicorn 关停/anyio 双重取消域会在本 await
        # 上再投一次 CancelledError——裸 gather 被击穿后 release 永不执行，
        # 线程 run lock 永久泄漏（此后一直 409）。shield + 抑制：任何取消
        # 序都先走到 release。图执行已被取消，先释放是安全的（producer
        # 残余只是有界哨兵自旋）。
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(asyncio.gather(*internal, return_exceptions=True))
        if run_lock is not None:
            await run_lock.release()
