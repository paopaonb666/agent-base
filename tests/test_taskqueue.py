"""RabbitMQ 任务队列/事件总线（ADR-017，WP3）的测试。

全部用 ``FakeAioPika`` + ``FakeAmqpBroker`` 内存替身，不连真实 RabbitMQ；
真连语义走 integration 标记。
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from agent_base.core.config import TaskQueueSettings
from agent_base.extensions import taskqueue
from agent_base.extensions.taskqueue import (
    MAX_STRING_CHARS,
    TASK_TYPES,
    RabbitMqTaskPublisher,
    RabbitMqTaskSource,
    TaskQueueError,
    TaskQueuePublisher,
    build_task_queue,
    build_task_source,
    declare_task_topology,
    dlq_name,
    retry_queue_name,
    sanitize_task_payload,
    task_queue_for,
)
from fakes import (
    FakeAioPika,
    FakeAioPikaChannel,
    FakeAioPikaConnection,
    FakeAmqpBroker,
)


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAmqpBroker]:
    fake_broker = FakeAmqpBroker()
    monkeypatch.setitem(sys.modules, "aio_pika", FakeAioPika(fake_broker))
    yield fake_broker


def _publisher_channel(broker: FakeAmqpBroker) -> FakeAioPikaChannel:
    [connection] = broker.connections[-1:]
    [channel] = connection.channels
    return channel


# ── 纯函数与拓扑 ─────────────────────────────────────────────────────────


def test_task_queue_names_and_unknown_type() -> None:
    settings = TaskQueueSettings()
    assert task_queue_for(settings, "memory_capture") == "tasks.memory_capture"
    assert task_queue_for(settings, "ingest") == "tasks.ingest"
    assert task_queue_for(settings, "scheduler") == "tasks.scheduler"
    assert task_queue_for(settings, "retention") == "tasks.retention"
    assert retry_queue_name("ingest", 30) == "retry.ingest.30s"
    assert dlq_name("ingest") == "dlq.ingest"
    with pytest.raises(TaskQueueError, match="unknown task type"):
        task_queue_for(settings, "nope")


def test_sanitize_task_payload_strips_sensitive_keys_and_truncates() -> None:
    raw: dict[str, Any] = {
        "file_id": "f1",
        "password": "secret",
        "nested": {"api_key": "k", "token": "t", "ok": "v"},
        "authorization": "Bearer x",
        "cookie": "c",
        "long": "x" * (MAX_STRING_CHARS + 50),
        "items": [{"secret": "s", "value": i} for i in range(250)],
        "number": 3,
        "flag": True,
        "none": None,
    }
    cleaned = sanitize_task_payload(raw)
    assert cleaned["file_id"] == "f1"
    assert "password" not in cleaned
    assert "authorization" not in cleaned
    assert "cookie" not in cleaned
    assert cleaned["nested"] == {"ok": "v"}
    assert len(cleaned["long"]) == MAX_STRING_CHARS
    assert len(cleaned["items"]) == 200
    assert cleaned["items"][0] == {"value": 0}
    assert cleaned["number"] == 3 and cleaned["flag"] is True and cleaned["none"] is None
    assert sanitize_task_payload("y" * 2000) == "y" * MAX_STRING_CHARS
    assert sanitize_task_payload(object()) is not None


async def test_declare_task_topology_declares_exchanges_queues_and_dlx(
    broker: FakeAmqpBroker,
) -> None:
    settings = TaskQueueSettings()
    publisher = RabbitMqTaskPublisher(settings)
    await publisher.connect()
    channel = _publisher_channel(broker)
    assert ("agent-base.tasks", "direct", {"durable": True}) in channel.declared_exchanges
    assert ("agent-base.events", "topic", {"durable": True}) in channel.declared_exchanges
    assert ("agent-base.dlx", "direct", {"durable": True}) in channel.declared_exchanges
    for task_type in TASK_TYPES:
        queue_name = task_queue_for(settings, task_type)
        record = broker.queues[queue_name]
        assert record["durable"] is True
        assert record["arguments"] == {
            "x-dead-letter-exchange": "agent-base.dlx",
            "x-dead-letter-routing-key": dlq_name(task_type),
        }
        assert (queue_name, "agent-base.tasks", task_type) in broker.bindings
        dead = dlq_name(task_type)
        assert broker.queues[dead] == {"durable": True}
        assert (dead, "agent-base.dlx", dead) in broker.bindings
        for delay in settings.retry_delays_seconds:
            retry = retry_queue_name(task_type, delay)
            assert broker.queues[retry]["arguments"] == {
                "x-message-ttl": delay * 1000,
                "x-dead-letter-exchange": "agent-base.tasks",
                "x-dead-letter-routing-key": task_type,
            }
    await publisher.close()


async def test_declare_task_topology_is_idempotent(broker: FakeAmqpBroker) -> None:
    settings = TaskQueueSettings()
    connection = FakeAioPikaConnection("amqp://guest:guest@127.0.0.1/%2F", broker=broker)
    channel = connection.channel()
    await declare_task_topology(channel, settings)
    first = len(channel.declared_queues)
    await declare_task_topology(channel, settings)
    assert len(channel.declared_queues) == first * 2
    assert set(broker.queues) >= {task_queue_for(settings, t) for t in TASK_TYPES}


# ── 发布端 ───────────────────────────────────────────────────────────────


async def test_publisher_publishes_task_with_properties_and_sanitizes(
    broker: FakeAmqpBroker,
) -> None:
    settings = TaskQueueSettings()
    publisher = TaskQueuePublisher(settings)
    message_id = await publisher.publish(
        "ingest",
        {
            "file_id": "f1",
            "user_id": "u1",
            "password": "secret",
            "content": "x" * (MAX_STRING_CHARS + 100),
        },
        headers={"request_id": "rid-1"},
    )
    assert publisher.health() == "ok"
    exchange, routing_key, body, properties = broker.published[-1]
    assert exchange == "agent-base.tasks"
    assert routing_key == "ingest"
    parsed = json.loads(body)
    assert parsed["task_type"] == "ingest"
    assert parsed["message_id"] == message_id
    payload = parsed["payload"]
    assert payload["file_id"] == "f1" and payload["user_id"] == "u1"
    assert "password" not in payload
    assert len(payload["content"]) == MAX_STRING_CHARS
    assert properties.delivery_mode == 2
    assert properties.content_type == "application/json"
    assert properties.message_id == message_id
    assert isinstance(properties.timestamp, int)
    assert properties.headers["task_type"] == "ingest"
    assert properties.headers["attempt"] == 0
    assert properties.headers["request_id"] == "rid-1"
    assert publisher.supports("ingest") is True
    assert publisher.supports("nope") is False
    await publisher.close()


async def test_publisher_rejects_unknown_type_and_oversized_payload(
    broker: FakeAmqpBroker,
) -> None:
    publisher = TaskQueuePublisher(TaskQueueSettings())
    with pytest.raises(TaskQueueError, match="unknown task type"):
        await publisher.publish("nope", {})
    with pytest.raises(TaskQueueError, match="too large"):
        await publisher.publish("ingest", {"items": ["x" * MAX_STRING_CHARS] * 200})
    assert broker.published == []
    await publisher.close()


async def test_publisher_publish_event_uses_events_exchange(broker: FakeAmqpBroker) -> None:
    publisher = TaskQueuePublisher(TaskQueueSettings())
    event_id = await publisher.publish_event(
        "thread.created", {"thread_id": "t1", "api_key": "secret"}
    )
    exchange, routing_key, body, properties = broker.published[-1]
    assert exchange == "agent-base.events"
    assert routing_key == "thread.created"
    parsed = json.loads(body)
    assert parsed["event_type"] == "thread.created"
    assert parsed["event_id"] == event_id
    assert "api_key" not in parsed["payload"]
    assert properties.headers["event_type"] == "thread.created"
    await publisher.close()


async def test_publisher_nack_marks_error_and_next_publish_recovers(
    broker: FakeAmqpBroker,
) -> None:
    publisher = TaskQueuePublisher(TaskQueueSettings())
    broker.nack_next = True
    with pytest.raises(TaskQueueError, match="nacked"):
        await publisher.publish("ingest", {"file_id": "f1"})
    assert publisher.health() == "error"
    await publisher.publish("ingest", {"file_id": "f2"})
    assert publisher.health() == "ok"
    await publisher.close()


async def test_publisher_confirm_timeout_marks_error(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(taskqueue, "CONFIRM_TIMEOUT_SECONDS", 0.01)
    broker.withhold_confirm = True
    publisher = TaskQueuePublisher(TaskQueueSettings())
    with pytest.raises(TaskQueueError, match="publish failed"):
        await publisher.publish("ingest", {"file_id": "f1"})
    assert publisher.health() == "error"
    await publisher.close()


async def test_publisher_depths_and_metrics(broker: FakeAmqpBroker) -> None:
    broker.queue_depths["tasks.ingest"] = (7, 2)
    broker.queue_depths["dlq.ingest"] = (1, 0)
    publisher = TaskQueuePublisher(TaskQueueSettings())
    depths = await publisher.refresh_depths()
    assert depths["tasks.ingest"].ready == 7
    assert depths["tasks.ingest"].consumers == 2
    metrics = publisher.render_metrics()
    assert 'rabbitmq_queue_ready{queue="tasks.ingest"} 7' in metrics
    assert 'rabbitmq_queue_consumers{queue="tasks.ingest"} 2' in metrics
    assert 'rabbitmq_queue_ready{queue="dlq.ingest"} 1' in metrics
    await publisher.ping()
    await publisher.close()


async def test_publisher_connect_failure_marks_error(broker: FakeAmqpBroker) -> None:
    broker.connect_error = ConnectionError("broker down")
    publisher = TaskQueuePublisher(TaskQueueSettings())
    with pytest.raises(TaskQueueError, match="publish failed"):
        await publisher.publish("ingest", {"file_id": "f1"})
    assert publisher.health() == "error"
    await publisher.close()


async def test_publisher_connect_cancellation_closes_partial_connection(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """建连/拓扑声明被取消（如探活超时）：半开连接必须关闭。"""
    started = asyncio.Event()

    async def slow_declare(self: Any, *args: Any, **kwargs: Any) -> Any:
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(FakeAioPikaChannel, "declare_exchange", slow_declare)
    publisher = RabbitMqTaskPublisher(TaskQueueSettings())
    task = asyncio.create_task(publisher.connect())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(connection.closed for connection in broker.connections)
    await publisher.close()


def test_build_task_queue_respects_switch_and_missing_aio_pika(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert build_task_queue(TaskQueueSettings(enabled=False)) is None
    built = build_task_queue(TaskQueueSettings(enabled=True))
    assert isinstance(built, TaskQueuePublisher)
    monkeypatch.setitem(sys.modules, "aio_pika", None)
    with pytest.raises(TaskQueueError, match="aio-pika"):
        build_task_queue(TaskQueueSettings(enabled=True))


async def test_source_open_missing_aio_pika_is_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "aio_pika", None)
    with pytest.raises(TaskQueueError, match="aio-pika"):
        await RabbitMqTaskSource(TaskQueueSettings()).open()


# ── 消费端适配器 ─────────────────────────────────────────────────────────


async def _publish_raw(
    publisher: RabbitMqTaskPublisher,
    task_type: str,
    payload: dict[str, Any],
    *,
    message_id: str = "m1",
    attempt: int = 0,
) -> None:
    body = json.dumps(
        {"task_type": task_type, "payload": payload, "message_id": message_id},
        ensure_ascii=False,
    )
    await publisher.publish(
        "agent-base.tasks",
        task_type,
        body,
        message_id=message_id,
        headers={"task_type": task_type, "attempt": attempt, "message_id": message_id},
    )


async def test_source_open_declares_topology_and_consumes(broker: FakeAmqpBroker) -> None:
    settings = TaskQueueSettings(prefetch_count=3)
    publisher = RabbitMqTaskPublisher(settings)
    await publisher.connect()
    await _publish_raw(publisher, "ingest", {"file_id": "f1"}, message_id="m1")
    source = RabbitMqTaskSource(settings)
    await source.open()
    assert broker.prefetch == 3
    [message] = await source.fetch(timeout=1.0)
    assert message.task_type == "ingest"
    assert message.payload == {"file_id": "f1"}
    assert message.message_id == "m1"
    assert message.attempt == 0
    assert message.headers["task_type"] == "ingest"
    await source.ack(message)
    assert broker.acked == [message.delivery_tag]
    await source.close()
    assert broker.connections[-1].closed is True


async def test_source_nack_and_retry_publish_attempt_plus_one(
    broker: FakeAmqpBroker,
) -> None:
    settings = TaskQueueSettings()
    publisher = RabbitMqTaskPublisher(settings)
    await publisher.connect()
    await _publish_raw(publisher, "ingest", {"file_id": "f1"}, message_id="m1", attempt=1)
    source = RabbitMqTaskSource(settings)
    await source.open()
    [message] = await source.fetch(timeout=1.0)
    assert message.attempt == 1
    await source.retry(message, 30)
    exchange, routing_key, _body, properties = broker.published[-1]
    assert exchange == ""
    assert routing_key == "retry.ingest.30s"
    assert properties.headers["attempt"] == 2
    assert properties.message_id == "m1"
    assert broker.acked == [message.delivery_tag]
    await _publish_raw(publisher, "ingest", {"file_id": "f2"}, message_id="m2")
    [second] = await source.fetch(timeout=1.0)
    await source.nack(second, requeue=False)
    assert broker.nacked == [(second.delivery_tag, False)]
    await source.close()


async def test_source_retry_does_not_ack_when_broker_nacks(
    broker: FakeAmqpBroker,
) -> None:
    settings = TaskQueueSettings()
    publisher = RabbitMqTaskPublisher(settings)
    await publisher.connect()
    await _publish_raw(publisher, "ingest", {"file_id": "f1"}, message_id="m1")
    source = RabbitMqTaskSource(settings)
    await source.open()
    [message] = await source.fetch(timeout=1.0)
    broker.nack_next = True
    with pytest.raises(TaskQueueError, match="nacked"):
        await source.retry(message, 30)
    assert broker.acked == []
    await source.close()


async def test_source_retry_confirm_timeout_closes_source(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(taskqueue, "CONFIRM_TIMEOUT_SECONDS", 0.01)
    settings = TaskQueueSettings()
    publisher = RabbitMqTaskPublisher(settings)
    await publisher.connect()
    await _publish_raw(publisher, "ingest", {"file_id": "f1"}, message_id="m1")
    source = RabbitMqTaskSource(settings)
    await source.open()
    [message] = await source.fetch(timeout=1.0)
    broker.withhold_confirm = True
    with pytest.raises(TaskQueueError, match="timeout"):
        await source.retry(message, 30)
    assert source._channel is None
    assert source._messages == {}
    assert broker.acked == []


async def test_source_fetch_raises_when_connection_dropped(
    broker: FakeAmqpBroker,
) -> None:
    source = RabbitMqTaskSource(TaskQueueSettings())
    await source.open()
    broker.connections[-1].close()
    with pytest.raises(ConnectionError, match="closed"):
        await source.fetch(timeout=0.01)


async def test_source_requires_open_channel(broker: FakeAmqpBroker) -> None:
    source = RabbitMqTaskSource(TaskQueueSettings())
    with pytest.raises(TaskQueueError, match="not open"):
        await source.ack(None)  # type: ignore[arg-type]
    with pytest.raises(TaskQueueError, match="not open"):
        await source.nack(None)  # type: ignore[arg-type]


async def test_source_open_failure_releases_connection(broker: FakeAmqpBroker) -> None:
    broker.declare_error = ConnectionError("declare failed")
    with pytest.raises(ConnectionError, match="declare failed"):
        await RabbitMqTaskSource(TaskQueueSettings()).open()
    assert all(connection.closed for connection in broker.connections)


async def test_source_open_cancellation_closes_partial_connection(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """消费端建连/拓扑声明被取消：半开连接必须关闭。"""
    started = asyncio.Event()

    async def slow_declare(self: Any, *args: Any, **kwargs: Any) -> Any:
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(FakeAioPikaChannel, "declare_exchange", slow_declare)
    source = RabbitMqTaskSource(TaskQueueSettings())
    task = asyncio.create_task(source.open())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(connection.closed for connection in broker.connections)
    await source.close()


async def test_build_task_source_uses_configured_queues(broker: FakeAmqpBroker) -> None:
    settings = TaskQueueSettings()
    source = build_task_source(settings, queues=["tasks.ingest"])
    await source.open()
    channel = broker.connections[-1].channels[0]
    assert list(channel.consumers.values()) == ["tasks.ingest"]
    await source.close()
