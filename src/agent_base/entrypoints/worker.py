"""RabbitMQ 任务 worker 进程入口（ADR-017，WP3 条目 59–63）。

运行::

    agent-base-worker                 # 消费全部任务队列
    agent-base-worker --once 1        # 处理 1 条后退出（冒烟/测试）
    agent-base-worker --queues tasks.ingest,tasks.retention

设计要点：

- **任务注册表**：``TASK_HANDLERS`` 按 task_type 分派；未知类型进 DLQ。
- **消费幂等**：消费前用 ``message_id`` 在 ``task_idempotency`` 表
  ``INSERT IGNORE`` 占位；已完成直接 ack，失败释放占位允许重投。
- **超时**：每个任务 ``asyncio.wait_for(task_timeout_seconds)``；超时按
  失败处理（重试/死信）。
- **重试/死信**：失败后按 ``retry_delays_seconds`` 投递到 TTL 重试队列
  （attempt+1）；超过 ``max_attempts`` 用 ``nack(requeue=False)`` 经 DLX
  进死信队列。
- **优雅停机**：SIGINT/SIGTERM 置停止事件并关闭消费源；未 ack 消息由
  broker 重投。
- **消息只带引用**：handler 回查 checkpointer / filestore 重建输入。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import logging
import signal
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig

from agent_base.core.bootstrap import AgentRuntime, create_runtime
from agent_base.core.config import Settings
from agent_base.core.storage.tree import tree_turn_context
from agent_base.extensions.observability import log_context, request_id, trace_id
from agent_base.extensions.scheduler import (
    JOB_RUNNERS,
    run_audit_retention,
    run_thread_retention,
)
from agent_base.extensions.taskqueue import (
    TASK_TYPES,
    TaskMessage,
    TaskQueueError,
    build_task_source,
    task_queue_for,
)

logger = logging.getLogger("agent_base.worker")

TaskHandler = Callable[[AgentRuntime, dict[str, Any]], Awaitable[Any]]
TASK_HANDLERS: dict[str, TaskHandler] = {}

# 单轮 fetch 等待上限（秒）；也是优雅停机的最坏响应延迟。
FETCH_TIMEOUT_SECONDS = 2.0
# 断线重连退避上限（秒）。
RECONNECT_MAX_SECONDS = 30.0
# scheduler 任务在 worker 侧的 Redis 全局锁 TTL（秒）。
SCHEDULER_LOCK_TTL_SECONDS = 300
# in_progress 重复投递的退避起点/上限（秒）：避免立即 nack 造成热循环。
IN_PROGRESS_BACKOFF_START_SECONDS = 1.0
IN_PROGRESS_BACKOFF_MAX_SECONDS = 30.0


def _supports_owner_kwargs(fn: Any) -> bool:
    """检查存储方法是否接受 owner_token 关键字（兼容旧测试替身）。"""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "owner_token" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def register_task_handler(task_type: str, handler: TaskHandler) -> None:
    """注册任务处理器（重复注册直接覆盖，便于测试替换）。"""
    TASK_HANDLERS[task_type] = handler


class TaskSource(Protocol):
    """worker 消费源协议（``RabbitMqTaskSource`` 与测试替身同形）。"""

    async def open(self) -> None: ...

    async def fetch(self, timeout: float) -> list[TaskMessage]: ...

    async def ack(self, message: TaskMessage) -> None: ...

    async def nack(self, message: TaskMessage, *, requeue: bool = False) -> None: ...

    async def retry(self, message: TaskMessage, delay_seconds: int) -> None: ...

    async def close(self) -> None: ...


# ─────────────────────────── 任务处理器 ───────────────────────────


async def handle_memory_capture(rt: AgentRuntime, payload: dict[str, Any]) -> dict[str, Any]:
    """回查 checkpointer 消息并调用 ``memory.capture_turn``。"""
    memory = rt.memory
    if memory is None:
        return {"skipped": "memory_unavailable"}
    thread_id = str(payload.get("thread_id") or "")
    if not thread_id:
        raise ValueError("memory_capture payload missing thread_id")
    user_id = str(payload.get("user_id") or "default")
    agent_id = str(payload.get("agent_id") or "")
    turn_node_id = payload.get("turn_node_id")
    covered = payload.get("covered")
    messages: list[Any] = []
    checkpoint_id = payload.get("checkpoint_id")
    checkpoint_ns = payload.get("checkpoint_ns")
    if rt.checkpointer is not None:
        query_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        if checkpoint_id:
            query_config["configurable"]["checkpoint_id"] = str(checkpoint_id)
        if checkpoint_ns:
            query_config["configurable"]["checkpoint_ns"] = str(checkpoint_ns)
        checkpoint_tuple = await rt.checkpointer.aget_tuple(query_config)
        if checkpoint_tuple is None and checkpoint_id:
            return {"skipped": "checkpoint_missing"}
        if checkpoint_tuple is not None:
            messages = list(
                checkpoint_tuple.checkpoint.get("channel_values", {}).get("messages", [])
            )
    if not messages:
        return {"skipped": "no_messages"}
    prior_nodes: list[str] = []
    if rt.thread_index is not None and turn_node_id:
        with contextlib.suppress(Exception):
            context = await tree_turn_context(rt.thread_index, thread_id, str(turn_node_id))
            prior_nodes = list(context.get("ancestors") or [])
    result = await memory.capture_turn(
        user_id=user_id,
        agent_id=agent_id,
        thread_id=thread_id,
        messages=messages,
        summary_node=str(turn_node_id) if turn_node_id else None,
        prior_summary_nodes=prior_nodes,
        covered_message_count=int(covered) if covered is not None else None,
    )
    return {"captured": True, "detail": result}


async def handle_ingest(rt: AgentRuntime, payload: dict[str, Any]) -> dict[str, Any]:
    """回查文件文本并调用 ``memory.ingest_document``。"""
    memory = rt.memory
    file_store = rt.file_store
    if memory is None or file_store is None:
        return {"skipped": "storage_unavailable"}
    file_id = str(payload.get("file_id") or "")
    if not file_id:
        raise ValueError("ingest payload missing file_id")
    infos = await file_store.get_many([file_id], mode="text")
    if not infos or not infos[0].extracted_text.strip():
        return {"skipped": "no_text"}
    info = infos[0]
    chunks = await memory.ingest_document(
        file_id=file_id,
        user_id=str(payload.get("user_id") or info.user_id or "default"),
        agent_id=str(payload.get("agent_id") or info.module or ""),
        text=info.extracted_text,
        thread_id=str(payload.get("thread_id") or ""),
    )
    if not chunks or int(chunks) <= 0:
        raise RuntimeError("ingest returned no chunks (embedder unavailable or empty document)")
    return {"chunks": int(chunks)}


async def handle_scheduler(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
    """执行调度任务：Redis 全局锁去重后调用 ``JOB_RUNNERS``。"""
    job_name = str(payload.get("job_name") or "")
    job_type = str(payload.get("job_type") or "")
    params = payload.get("params")
    if not isinstance(params, dict):
        params = {}
    runner = JOB_RUNNERS.get(job_type)
    if runner is None:
        raise ValueError(f"unknown scheduler job type {job_type!r}")
    lock_key = f"lock:scheduler:{job_name or job_type}"
    token: str | None = None
    if rt.redis is not None:
        token = await rt.redis.acquire_lock(
            lock_key,
            ttl_seconds=SCHEDULER_LOCK_TTL_SECONDS,
            acquire_timeout_seconds=0.0,
        )
        if token is None:
            return {"skipped": "locked"}
    try:
        return await runner(rt, params)
    finally:
        if token is not None and rt.redis is not None:
            with contextlib.suppress(Exception):
                await rt.redis.release_lock(lock_key, token)


async def handle_retention(rt: AgentRuntime, payload: dict[str, Any]) -> Any:
    """执行保留期/孤儿清理任务。"""
    action = str(payload.get("action") or "purge_orphans")
    params = payload.get("params")
    if not isinstance(params, dict):
        params = {}
    if action == "purge_orphans":
        if rt.file_store is None:
            return {"skipped": "file_store_unavailable"}
        removed = await rt.file_store.purge_orphans()
        return {"removed": removed}
    if action == "thread_retention":
        return await run_thread_retention(rt, force_dry_run=bool(params.get("dry_run", False)))
    if action == "audit_retention":
        return await run_audit_retention(rt, force_dry_run=bool(params.get("dry_run", False)))
    raise ValueError(f"unknown retention action {action!r}")


register_task_handler("memory_capture", handle_memory_capture)
register_task_handler("ingest", handle_ingest)
register_task_handler("scheduler", handle_scheduler)
register_task_handler("retention", handle_retention)


# ─────────────────────────── Worker ───────────────────────────


class TaskWorker:
    """任务消费循环：取消息 → 幂等占位 → 执行（超时）→ ack/重试/死信。"""

    def __init__(
        self,
        runtime: AgentRuntime,
        source: TaskSource,
        *,
        handlers: dict[str, TaskHandler] | None = None,
        max_attempts: int | None = None,
        timeout_seconds: float | None = None,
        retry_delays: Sequence[int] | None = None,
        fetch_timeout: float = FETCH_TIMEOUT_SECONDS,
        reconnect_max_seconds: float = RECONNECT_MAX_SECONDS,
        in_progress_backoff_start: float = IN_PROGRESS_BACKOFF_START_SECONDS,
        in_progress_backoff_max: float = IN_PROGRESS_BACKOFF_MAX_SECONDS,
    ) -> None:
        self._rt = runtime
        self._source = source
        self._handlers = handlers if handlers is not None else TASK_HANDLERS
        settings = runtime.settings.task_queue
        self._max_attempts = max_attempts if max_attempts is not None else settings.max_attempts
        self._timeout = (
            timeout_seconds if timeout_seconds is not None else settings.task_timeout_seconds
        )
        self._retry_delays = list(
            retry_delays if retry_delays is not None else settings.retry_delays_seconds
        )
        self._fetch_timeout = fetch_timeout
        self._reconnect_max = reconnect_max_seconds
        self._in_progress_backoff_start = max(0.0, in_progress_backoff_start)
        self._in_progress_backoff_max = max(0.0, in_progress_backoff_max)
        self._in_progress_attempts: dict[str, int] = {}
        self._stop = asyncio.Event()

    def stop(self) -> None:
        """请求优雅停机（当前消息处理完后退出循环）。"""
        self._stop.set()

    async def _claim_idempotency(
        self, message_id: str, owner_token: str, lease_seconds: int
    ) -> str:
        """占位消费幂等；返回 claimed / done / in_progress / unsupported。

        活跃 pending 占位不抢占；只有租约过期的 pending 行才允许接管。
        """
        store = self._rt.thread_index
        claim = getattr(store, "claim_task_idempotency", None)
        if store is None or claim is None:
            return "unsupported"
        if _supports_owner_kwargs(claim):
            claimed = bool(
                await claim(message_id, owner_token=owner_token, lease_seconds=lease_seconds)
            )
        else:
            claimed = bool(await claim(message_id))
        if claimed:
            return "claimed"
        get_status = getattr(store, "get_task_idempotency", None)
        status = await get_status(message_id) if get_status is not None else None
        if status == "done":
            return "done"
        return "in_progress"

    async def _complete_idempotency(self, message_id: str, result: Any, owner_token: str) -> None:
        store = self._rt.thread_index
        complete = getattr(store, "complete_task_idempotency", None)
        if complete is None:
            return
        if _supports_owner_kwargs(complete):
            await complete(message_id, str(result)[:255], owner_token=owner_token)
        else:
            await complete(message_id, str(result)[:255])

    async def _release_idempotency(self, message_id: str, owner_token: str) -> None:
        store = self._rt.thread_index
        release = getattr(store, "release_task_idempotency", None)
        if release is None:
            return
        with contextlib.suppress(Exception):
            if _supports_owner_kwargs(release):
                await release(message_id, owner_token=owner_token)
            else:
                await release(message_id)

    async def handle(self, message: TaskMessage) -> str:
        """处理一条任务；返回 ok / duplicate / in_progress / retried / dead_lettered。"""
        handler = self._handlers.get(message.task_type)
        if handler is None:
            logger.warning("task-worker: 未知任务类型 %r，转入死信", message.task_type)
            await self._source.nack(message, requeue=False)
            return "dead_lettered"
        owner_token = uuid.uuid4().hex
        lease_seconds = max(int(self._timeout) + 60, 60)
        claim_state = await self._claim_idempotency(message.message_id, owner_token, lease_seconds)
        if claim_state == "done":
            self._in_progress_attempts.pop(message.message_id, None)
            await self._source.ack(message)
            return "duplicate"
        if claim_state == "in_progress":
            attempt = self._in_progress_attempts.get(message.message_id, 0) + 1
            self._in_progress_attempts[message.message_id] = attempt
            if len(self._in_progress_attempts) > 1024:
                self._in_progress_attempts.pop(next(iter(self._in_progress_attempts)), None)
            delay = min(
                self._in_progress_backoff_start * (2 ** (attempt - 1)),
                self._in_progress_backoff_max,
            )
            if delay > 0:
                await asyncio.sleep(delay)
            await self._source.nack(message, requeue=True)
            return "in_progress"
        try:
            headers = message.headers or {}
            with (
                request_id(str(headers.get("request_id") or "") or None),
                trace_id(str(headers.get("trace_id") or "") or None),
                log_context(
                    thread_id=str(message.payload.get("thread_id") or "") or None,
                    user_id=str(message.payload.get("user_id") or "") or None,
                ),
            ):
                result = await asyncio.wait_for(
                    handler(self._rt, message.payload), timeout=self._timeout
                )
        except Exception as exc:
            self._in_progress_attempts.pop(message.message_id, None)
            await self._release_idempotency(message.message_id, owner_token)
            logger.warning(
                "task-worker: 任务 %s（%s）失败：%s: %s",
                message.task_type,
                message.message_id,
                type(exc).__name__,
                exc,
            )
            if message.attempt + 1 >= self._max_attempts:
                await self._source.nack(message, requeue=False)
                return "dead_lettered"
            delay = self._retry_delays[min(message.attempt, len(self._retry_delays) - 1)]
            try:
                await self._source.retry(message, delay)
            except Exception:
                logger.warning("task-worker: 重试投递失败，requeue 原消息", exc_info=True)
                try:
                    await self._source.nack(message, requeue=True)
                except Exception:
                    logger.warning(
                        "task-worker: 原消息 requeue 失败，连接关闭后由 broker 重投",
                        exc_info=True,
                    )
                return "in_progress"
            return "retried"
        self._in_progress_attempts.pop(message.message_id, None)
        await self._complete_idempotency(message.message_id, result, owner_token)
        await self._source.ack(message)
        return "ok"

    async def run(self, once: int | None = None) -> int:
        """消费循环；``once`` 给定时处理满 N 条即返回。"""
        processed = 0
        backoff = 1.0
        opened = False
        while not self._stop.is_set():
            try:
                if not opened:
                    await self._source.open()
                    opened = True
                if once is not None and processed >= once:
                    return processed
                messages = await self._source.fetch(self._fetch_timeout)
                backoff = 1.0
                if not messages:
                    await asyncio.sleep(0)
                    continue
                for message in messages:
                    if self._stop.is_set():
                        break
                    outcome = await self.handle(message)
                    if outcome in ("ok", "duplicate", "retried", "dead_lettered"):
                        processed += 1
                    if once is not None and processed >= once:
                        return processed
            except TaskQueueError:
                raise
            except Exception as exc:
                if once is not None:
                    raise
                logger.warning(
                    "task-worker: 连接异常（%s），%.0fs 后重连",
                    type(exc).__name__,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self._reconnect_max)
                with contextlib.suppress(Exception):
                    await self._source.close()
                opened = False
        return processed

    async def aclose(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):
            await self._source.close()


class EmbeddedTaskWorker:
    """API 进程内嵌的任务消费者（D1=A 默认单机单进程）。

    生命周期跟随 ``create_app`` 的 lifespan：启动时后台运行 ``TaskWorker``，
    关停时先置停止标志等待当前消息处理完，超时后取消（未 ack 消息由
    broker 重投），最后关闭消费源。
    """

    def __init__(
        self,
        runtime: AgentRuntime,
        *,
        source: TaskSource | None = None,
        shutdown_timeout: float = 5.0,
    ) -> None:
        self._runtime = runtime
        self._source = (
            source if source is not None else build_task_source(runtime.settings.task_queue)
        )
        self.worker = TaskWorker(runtime, self._source)
        self._shutdown_timeout = shutdown_timeout
        self.task: asyncio.Task[int] | None = None
        self.last_error: BaseException | None = None

    def start(self) -> None:
        if self.task is not None:
            return
        self.task = asyncio.create_task(self._run(), name="agent-base-embedded-worker")
        self.task.add_done_callback(self._on_done)

    async def _run(self) -> int:
        try:
            return await self.worker.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = exc
            logger.error(
                "task-worker: 内嵌 worker 停止：%s: %s",
                type(exc).__name__,
                exc,
            )
            return 0

    def _on_done(self, task: asyncio.Task[int]) -> None:
        if task.cancelled():
            return
        with contextlib.suppress(Exception):
            task.exception()

    async def stop(self) -> None:
        self.worker.stop()
        task = self.task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=self._shutdown_timeout)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        await self.worker.aclose()


def start_embedded_worker(
    runtime: AgentRuntime,
    *,
    source: TaskSource | None = None,
    shutdown_timeout: float = 5.0,
) -> EmbeddedTaskWorker | None:
    """按 D1=A 配置启动 API 进程内嵌 worker；未启用/显式关闭返回 None。"""
    settings = runtime.settings.task_queue
    if not settings.enabled or not settings.embedded_worker:
        return None
    embedded = EmbeddedTaskWorker(runtime, source=source, shutdown_timeout=shutdown_timeout)
    embedded.start()
    return embedded


# ─────────────────────────── CLI ───────────────────────────


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-base-worker",
        description="Consume agent-base tasks from RabbitMQ.",
    )
    parser.add_argument(
        "--once",
        type=_positive_int,
        default=None,
        metavar="N",
        help="exit after processing N messages",
    )
    parser.add_argument(
        "--queues",
        default="",
        help="comma-separated queue names (default: all task queues)",
    )
    return parser


def _resolve_queues(settings: Settings, raw: str) -> list[str] | None:
    if not raw.strip():
        return None
    names: list[str] = []
    for item in raw.split(","):
        name = item.strip()
        if not name:
            continue
        if name in TASK_TYPES:
            names.append(task_queue_for(settings.task_queue, name))
        else:
            names.append(name)
    return names or None


async def _run_worker(settings: Settings, *, once: int | None, queues: list[str] | None) -> int:
    runtime = await create_runtime(settings)
    source = build_task_source(settings.task_queue, queues=queues)
    worker = TaskWorker(runtime, source)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(sig, worker.stop)
    try:
        return await worker.run(once=once)
    finally:
        await worker.aclose()
        await runtime.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings()
    except Exception as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    if not settings.task_queue.enabled:
        print(
            "task-worker: TASK_QUEUE_ENABLED=false（任务队列未启用；worker 不启动）",
            file=sys.stderr,
        )
        return 2
    queues = _resolve_queues(settings, args.queues)
    try:
        processed = asyncio.run(_run_worker(settings, once=args.once, queues=queues))
    except TaskQueueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"error: worker stopped ({type(exc).__name__})", file=sys.stderr)
        return 1
    logger.info("task-worker: 已处理 %d 条任务", processed)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())


__all__ = [
    "TASK_HANDLERS",
    "EmbeddedTaskWorker",
    "TaskHandler",
    "TaskSource",
    "TaskWorker",
    "build_parser",
    "handle_ingest",
    "handle_memory_capture",
    "handle_retention",
    "handle_scheduler",
    "main",
    "register_task_handler",
    "start_embedded_worker",
]
