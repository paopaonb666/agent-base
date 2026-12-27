"""RabbitMQ 任务队列与事件总线（ADR-017，WP3）。

定位：RabbitMQ 从"仅日志外送"升级为**任务 + 领域事件总线**，但调度触发
仍在进程内（ADR-007 修订：触发在进程内，执行可队列化）。默认关闭
（``TASK_QUEUE_ENABLED=false``）：关闭时不导入 aio-pika、不连 broker，所有
任务保留进程内 ``spawn_background`` 回退。D4=A 起客户端统一为 aio-pika。

拓扑（全部持久化）：

- ``agent-base.tasks``（direct）：routing key = task type，四个任务队列
  ``tasks.memory_capture`` / ``tasks.ingest`` / ``tasks.scheduler`` /
  ``tasks.retention``；队列带 ``x-dead-letter-exchange=agent-base.dlx``。
- ``agent-base.dlx``（direct）：每个任务队列对应 ``dlq.<task_type>``。
- ``retry.<task_type>.<delay>s``：``x-message-ttl`` + DLX 回主交换机，
  实现 30s/2m/10m 退避重投。
- ``agent-base.events``（topic）：领域事件（outbox relay 发布）。

消息只带引用（WP3 条目 66/130）：payload 经 ``sanitize_task_payload``
清洗（丢弃敏感键、截断长字符串），大内容由 worker 回查 MySQL/文件存储。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from agent_base.extensions.amqp import (
    AmqpError,
    bind_queue,
    close_quietly,
    connect,
    declare_exchange,
    declare_queue,
    import_aio_pika,
)
from agent_base.extensions.observability import get_trace_id, new_trace_id

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import TaskQueueSettings

logger = logging.getLogger("agent_base.taskqueue")

TASK_TYPES: tuple[str, ...] = ("memory_capture", "ingest", "scheduler", "retention")
RETRY_QUEUE_PREFIX = "retry."
DLQ_PREFIX = "dlq."
# 单条消息等待 publisher confirm 的上限（秒）。
CONFIRM_TIMEOUT_SECONDS = 5.0
# 单条任务 payload 的 JSON 字节上限（只带引用；超限直接拒绝）。
MAX_PAYLOAD_BYTES = 16 * 1024
# 敏感键名片段（小写匹配）：命中即从 payload 中移除。
SENSITIVE_KEY_PARTS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
)
# 字符串字段截断上限（字符）。
MAX_STRING_CHARS = 1024


class TaskQueueError(RuntimeError):
    """任务队列配置/发布类错误。"""


def task_queue_for(settings: TaskQueueSettings, task_type: str) -> str:
    """任务类型 → 主队列名。"""
    mapping = {
        "memory_capture": settings.capture_queue,
        "ingest": settings.ingest_queue,
        "scheduler": settings.scheduler_queue,
        "retention": settings.retention_queue,
    }
    try:
        return mapping[task_type]
    except KeyError as exc:
        raise TaskQueueError(f"unknown task type {task_type!r}") from exc


def retry_queue_name(task_type: str, delay_seconds: int) -> str:
    """任务类型 + 退避秒数 → 重试队列名。"""
    return f"{RETRY_QUEUE_PREFIX}{task_type}.{int(delay_seconds)}s"


def dlq_name(task_type: str) -> str:
    """任务类型 → 死信队列名。"""
    return f"{DLQ_PREFIX}{task_type}"


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in SENSITIVE_KEY_PARTS)


def sanitize_task_payload(value: Any, *, depth: int = 0) -> Any:
    """清洗任务 payload（WP3 条目 130）：丢弃敏感键、截断长字符串。

    任务消息只应携带引用（thread_id/file_id/user_id 等）；即使调用方误传
    正文或凭据，也在发布前被剥离/截断，避免 broker 落盘敏感数据。
    """
    if depth > 8:
        return None
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_sensitive_key(key_text):
                continue
            cleaned[key_text] = sanitize_task_payload(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_task_payload(item, depth=depth + 1) for item in value[:200]]
    if isinstance(value, str):
        return value[:MAX_STRING_CHARS]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:MAX_STRING_CHARS]


async def declare_task_topology(channel: Any, settings: TaskQueueSettings) -> dict[str, Any]:
    """幂等声明任务/事件/DLX 拓扑（WP3 条目 50/55/56）。

    返回 ``{"tasks": 交换机, "events": 交换机, "dlx": 交换机, "queues": {队列名: 队列}}``，
    供发布端复用交换机对象、消费端复用已声明队列（避免重复声明参数不一致）。
    """
    tasks_exchange = await declare_exchange(channel, settings.exchange, exchange_type="direct")
    events_exchange = await declare_exchange(
        channel, settings.events_exchange, exchange_type="topic"
    )
    dlx_exchange = await declare_exchange(
        channel, settings.dead_letter_exchange, exchange_type="direct"
    )
    queues: dict[str, Any] = {}
    for task_type in TASK_TYPES:
        queue_name = task_queue_for(settings, task_type)
        dead_letter = dlq_name(task_type)
        queue = await declare_queue(
            channel,
            queue_name,
            arguments={
                "x-dead-letter-exchange": settings.dead_letter_exchange,
                "x-dead-letter-routing-key": dead_letter,
            },
        )
        queues[queue_name] = queue
        await bind_queue(queue, tasks_exchange, task_type)
        dead_queue = await declare_queue(channel, dead_letter)
        await bind_queue(dead_queue, dlx_exchange, dead_letter)
        for delay in settings.retry_delays_seconds:
            await declare_queue(
                channel,
                retry_queue_name(task_type, delay),
                arguments={
                    "x-message-ttl": int(delay) * 1000,
                    "x-dead-letter-exchange": settings.exchange,
                    "x-dead-letter-routing-key": task_type,
                },
            )
    return {
        "tasks": tasks_exchange,
        "events": events_exchange,
        "dlx": dlx_exchange,
        "queues": queues,
    }


class TaskMessage(NamedTuple):
    """一条待处理的任务投递。"""

    delivery_tag: int
    task_type: str
    payload: dict[str, Any]
    message_id: str
    headers: dict[str, Any]
    attempt: int
    body: str


@dataclass
class _Depth:
    ready: int = 0
    consumers: int = 0


class RabbitMqTaskPublisher:
    """``TaskQueuePublisher`` 的 aio-pika 异步适配器。"""

    def __init__(self, settings: TaskQueueSettings) -> None:
        self._settings = settings
        self._conn: Any = None
        self._channel: Any = None
        self._aio_pika: Any = None
        self._exchanges: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        return self._conn is not None and not bool(getattr(self._conn, "is_closed", True))

    async def connect(self) -> None:
        async with self._lock:
            await self._connect_locked()

    async def _connect_locked(self) -> None:
        await self._close_locked()
        aio_pika = import_aio_pika()
        connection = await connect(
            self._settings.url.get_secret_value(),
            password=self._settings.effective_password,
            vhost=self._settings.vhost,
        )
        channel: Any = None
        try:
            channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
            topology = await declare_task_topology(channel, self._settings)
        except BaseException:
            await close_quietly(channel)
            await close_quietly(connection)
            raise
        self._conn, self._channel, self._aio_pika = connection, channel, aio_pika
        self._exchanges = {
            self._settings.exchange: topology["tasks"],
            self._settings.events_exchange: topology["events"],
            self._settings.dead_letter_exchange: topology["dlx"],
        }

    async def publish(
        self,
        exchange: str,
        routing_key: str,
        body: str,
        *,
        message_id: str,
        headers: dict[str, Any],
    ) -> None:
        async with self._lock:
            if not self.is_open:
                await self._connect_locked()
            channel = self._channel
            aio_pika = self._aio_pika
            if channel is None or aio_pika is None:
                raise TaskQueueError("task-queue: publisher is not connected")
            exchange_obj = self._exchanges.get(exchange)
            if exchange_obj is None:
                exchange_obj = await channel.get_exchange(exchange, ensure=False)
            message = aio_pika.Message(
                body=body.encode("utf-8"),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
                app_id="agent-base",
                message_id=message_id,
                timestamp=int(time.time()),
                headers=headers,
            )
            try:
                await exchange_obj.publish(
                    message,
                    routing_key,
                    mandatory=False,
                    timeout=CONFIRM_TIMEOUT_SECONDS,
                )
            except TimeoutError as exc:
                # 确认超时后旧信道的迟到 confirm 可能污染下一次发布：关掉连接，
                # 下次发布重新建连（与日志外送的重连口径一致）。
                await self._close_locked()
                raise TimeoutError(
                    f"task-queue: no publisher confirm within {CONFIRM_TIMEOUT_SECONDS} seconds"
                ) from exc
            except aio_pika.exceptions.DeliveryError as exc:
                await self._close_locked()
                raise TaskQueueError("task-queue: broker nacked the publish") from exc

    async def queue_depths(self, queues: Sequence[str]) -> dict[str, _Depth]:
        async with self._lock:
            if not self.is_open:
                await self._connect_locked()
            channel = self._channel
            if channel is None:
                raise TaskQueueError("task-queue: publisher is not connected")
            depths: dict[str, _Depth] = {}
            for queue_name in queues:
                queue = await channel.declare_queue(queue_name, passive=True, timeout=1.0)
                result = queue.declaration_result
                depths[queue_name] = _Depth(
                    ready=int(getattr(result, "message_count", 0) or 0),
                    consumers=int(getattr(result, "consumer_count", 0) or 0),
                )
            return depths

    async def close(self) -> None:
        async with self._lock:
            await self._close_locked()

    async def _close_locked(self) -> None:
        channel, connection = self._channel, self._conn
        self._channel = self._conn = self._aio_pika = None
        self._exchanges = {}
        await close_quietly(channel)
        await close_quietly(connection)


class TaskQueuePublisher:
    """异步任务/事件发布端（运行时持有；懒连接、失败可回退）。"""

    def __init__(self, settings: TaskQueueSettings, *, adapter: Any = None) -> None:
        self._settings = settings
        self._adapter = adapter if adapter is not None else RabbitMqTaskPublisher(settings)
        self._last_error: str | None = None
        self._depths: dict[str, _Depth] = {}
        self._closed = False

    def supports(self, task_type: str) -> bool:
        """该任务类型是否走队列（TASK_QUEUE_TASK_TYPES 白名单）。"""
        return task_type in self._settings.task_types

    def health(self) -> str:
        return "ok" if self._last_error is None else "error"

    async def publish(
        self,
        task_type: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        message_id: str | None = None,
    ) -> str:
        """发布任务消息；返回 message_id。失败抛 ``TaskQueueError``。"""
        if task_type not in TASK_TYPES:
            raise TaskQueueError(f"unknown task type {task_type!r}")
        mid = message_id or uuid.uuid4().hex
        clean = sanitize_task_payload(payload)
        if not isinstance(clean, dict):
            clean = {}
        body = json.dumps(
            {
                "task_type": task_type,
                "payload": clean,
                "message_id": mid,
                "created_at": time.time(),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if len(body.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise TaskQueueError(
                f"task payload too large ({len(body.encode('utf-8'))} bytes > {MAX_PAYLOAD_BYTES})"
            )
        merged_headers: dict[str, Any] = {
            "task_type": task_type,
            "attempt": 0,
            "message_id": mid,
            "trace_id": get_trace_id() or new_trace_id(),
        }
        for key, value in (headers or {}).items():
            if value:
                merged_headers[str(key)] = str(value)
        try:
            await self._adapter.publish(
                self._settings.exchange,
                task_type,
                body,
                message_id=mid,
                headers=merged_headers,
            )
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise TaskQueueError(f"task-queue publish failed: {self._last_error}") from exc
        self._last_error = None
        return mid

    async def publish_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        message_id: str | None = None,
    ) -> str:
        """发布领域事件到 topic 交换机（WP3 条目 75）。"""
        mid = message_id or uuid.uuid4().hex
        clean = sanitize_task_payload(payload)
        body = json.dumps(
            {
                "event_type": event_type,
                "payload": clean if isinstance(clean, dict) else {},
                "event_id": mid,
                "created_at": time.time(),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            await self._adapter.publish(
                self._settings.events_exchange,
                event_type,
                body,
                message_id=mid,
                headers={
                    "event_type": event_type,
                    "message_id": mid,
                    "trace_id": get_trace_id() or new_trace_id(),
                },
            )
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise TaskQueueError(f"task-queue event publish failed: {self._last_error}") from exc
        self._last_error = None
        return mid

    def _all_queues(self) -> list[str]:
        queues = [task_queue_for(self._settings, task_type) for task_type in TASK_TYPES]
        queues.extend(dlq_name(task_type) for task_type in TASK_TYPES)
        return queues

    async def refresh_depths(self) -> dict[str, _Depth]:
        """查询队列深度（passive declare）；失败记 error 并抛出。"""
        try:
            depths = await self._adapter.queue_depths(self._all_queues())
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise TaskQueueError(f"task-queue depth query failed: {self._last_error}") from exc
        self._depths = dict(depths)
        self._last_error = None
        return dict(depths)

    async def ping(self) -> None:
        """探活：连接可达 + 队列可 passive declare。"""
        await self.refresh_depths()

    def render_metrics(self) -> str:
        """渲染 ``rabbitmq_queue_ready`` / ``rabbitmq_queue_consumers``。"""
        lines: list[str] = []
        for queue_name, depth in sorted(self._depths.items()):
            lines.append(f'rabbitmq_queue_ready{{queue="{queue_name}"}} {depth.ready}')
            lines.append(f'rabbitmq_queue_consumers{{queue="{queue_name}"}} {depth.consumers}')
        return ("\n".join(lines) + "\n") if lines else ""

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._adapter.close()


class RabbitMqTaskSource:
    """``TaskSource`` 的 aio-pika 异步适配器：消费任务队列、ack/重试/死信。"""

    def __init__(self, settings: TaskQueueSettings, *, queues: Sequence[str] | None = None) -> None:
        self._settings = settings
        self._queues = (
            list(queues)
            if queues
            else [task_queue_for(settings, task_type) for task_type in TASK_TYPES]
        )
        self._conn: Any = None
        self._channel: Any = None
        self._aio_pika: Any = None
        self._default_exchange: Any = None
        self._deliveries: asyncio.Queue[TaskMessage] = asyncio.Queue()
        self._messages: dict[int, Any] = {}

    async def open(self) -> None:
        await self.close()
        try:
            aio_pika = import_aio_pika()
        except AmqpError as exc:
            raise TaskQueueError(str(exc)) from exc
        connection = await connect(
            self._settings.url.get_secret_value(),
            password=self._settings.effective_password,
            vhost=self._settings.vhost,
        )
        channel: Any = None
        try:
            channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
            topology = await declare_task_topology(channel, self._settings)
            await channel.set_qos(prefetch_count=self._settings.prefetch_count)
            default_exchange = await channel.get_exchange("", ensure=False)
            queues = topology["queues"]
            for queue_name in self._queues:
                queue = queues.get(queue_name)
                if queue is None:
                    queue = await channel.declare_queue(queue_name, durable=True)
                await queue.consume(self._on_message)
        except BaseException:
            await close_quietly(channel)
            await close_quietly(connection)
            raise
        self._conn, self._channel, self._aio_pika = connection, channel, aio_pika
        self._default_exchange = default_exchange

    async def _on_message(self, incoming: Any) -> None:
        body = incoming.body
        raw = body.decode("utf-8", errors="replace")
        headers = dict(getattr(incoming, "headers", None) or {})
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        task_type = str(
            parsed.get("task_type")
            or headers.get("task_type")
            or getattr(incoming, "routing_key", "")
            or "unknown"
        )
        payload = parsed.get("payload")
        if not isinstance(payload, dict):
            payload = {}
        message_id = str(
            getattr(incoming, "message_id", "")
            or parsed.get("message_id")
            or headers.get("message_id")
            or uuid.uuid4().hex
        )
        try:
            attempt = int(headers.get("attempt", 0) or 0)
        except (TypeError, ValueError):
            attempt = 0
        delivery_tag = int(getattr(incoming, "delivery_tag", 0) or 0)
        self._messages[delivery_tag] = incoming
        self._deliveries.put_nowait(
            TaskMessage(
                delivery_tag=delivery_tag,
                task_type=task_type,
                payload=payload,
                message_id=message_id,
                headers=headers,
                attempt=attempt,
                body=raw,
            )
        )

    async def fetch(self, timeout: float) -> list[TaskMessage]:
        try:
            first = await asyncio.wait_for(self._deliveries.get(), timeout=timeout)
        except TimeoutError:
            if self._conn is None or bool(getattr(self._conn, "is_closed", True)):
                raise ConnectionError("task-worker: connection to broker is closed") from None
            return []
        return [first]

    async def ack(self, message: TaskMessage) -> None:
        self._require_channel()
        incoming = self._messages.pop(message.delivery_tag, None)
        if incoming is None:
            raise TaskQueueError("task-worker: message is not tracked")
        await incoming.ack()

    async def nack(self, message: TaskMessage, *, requeue: bool = False) -> None:
        self._require_channel()
        incoming = self._messages.pop(message.delivery_tag, None)
        if incoming is None:
            raise TaskQueueError("task-worker: message is not tracked")
        await incoming.nack(requeue=requeue)

    async def retry(self, message: TaskMessage, delay_seconds: int) -> None:
        """投递到 TTL 重试队列并确认原消息（attempt+1）。"""
        self._require_channel()
        aio_pika = self._aio_pika or import_aio_pika()
        headers = dict(message.headers)
        headers["attempt"] = message.attempt + 1
        retry_message = aio_pika.Message(
            body=message.body.encode("utf-8"),
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            content_type="application/json",
            app_id="agent-base",
            message_id=message.message_id,
            timestamp=int(time.time()),
            headers=headers,
        )
        try:
            await self._default_exchange.publish(
                retry_message,
                retry_queue_name(message.task_type, delay_seconds),
                mandatory=False,
                timeout=CONFIRM_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            # 超时后旧信道的迟到 confirm 可能污染下一次重试：关闭连接并
            # 清空本地投递；原消息未 ack，由 broker 在连接关闭后重投。
            await self.close()
            raise TaskQueueError("task-worker: retry publish confirm timeout") from exc
        except aio_pika.exceptions.DeliveryError as exc:
            raise TaskQueueError("task-worker: broker nacked retry publish") from exc
        await self.ack(message)

    async def close(self) -> None:
        channel, connection = self._channel, self._conn
        self._channel = self._conn = self._aio_pika = None
        self._default_exchange = None
        self._messages.clear()
        while True:
            try:
                self._deliveries.get_nowait()
            except asyncio.QueueEmpty:
                break
        await close_quietly(channel)
        await close_quietly(connection)

    def _require_channel(self) -> Any:
        if self._channel is None:
            raise TaskQueueError("task-worker: source is not open")
        return self._channel


def build_task_queue(settings: TaskQueueSettings) -> TaskQueuePublisher | None:
    """按配置装配任务发布端；未启用返回 None（不导入 aio-pika）。"""
    if not settings.enabled:
        return None
    try:
        import_aio_pika()
    except AmqpError as exc:
        raise TaskQueueError(str(exc)) from exc
    return TaskQueuePublisher(settings)


def build_task_source(
    settings: TaskQueueSettings, *, queues: Sequence[str] | None = None
) -> RabbitMqTaskSource:
    """装配任务消费源（worker 使用；未启用也允许显式启动）。"""
    return RabbitMqTaskSource(settings, queues=queues)


__all__ = [
    "CONFIRM_TIMEOUT_SECONDS",
    "DLQ_PREFIX",
    "MAX_PAYLOAD_BYTES",
    "MAX_STRING_CHARS",
    "RETRY_QUEUE_PREFIX",
    "SENSITIVE_KEY_PARTS",
    "TASK_TYPES",
    "RabbitMqTaskPublisher",
    "RabbitMqTaskSource",
    "TaskMessage",
    "TaskQueueError",
    "TaskQueuePublisher",
    "build_task_queue",
    "build_task_source",
    "declare_task_topology",
    "dlq_name",
    "retry_queue_name",
    "sanitize_task_payload",
    "task_queue_for",
]
