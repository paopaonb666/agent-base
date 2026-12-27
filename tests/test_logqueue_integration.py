"""日志外送队列的真连语义（integration；本机 RabbitMQ，或 CI 的 rabbitmq 服务容器）。

默认本地运行被排除（``-m "not integration"``）；RabbitMQ 不可达时自动跳过
（与 MySQL / Redis 集成测试同款，见 test_redis_service.py 的 ``_service_or_skip``）。
连接串取 ``LOG_QUEUE_URL``，缺省是 ``.env.example`` 里那套本机开发凭据。
每次运行用带随机后缀的**交换机名和队列名**，结束时一并删除——不碰服务真正
在用的拓扑。只随机化队列名不够：服务端的真实队列绑在同一台交换机的同一个
routing key 上，发到共享交换机的测试消息会同时投进真实队列（曾把 40 条测试
消息漏进本机开发用的 ``logs/*.jsonl``）。
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from pathlib import Path

import pytest

from agent_base.core.config import LogQueueSettings
from agent_base.entrypoints.logconsumer import JsonlSink, LogConsumer, Message, RabbitMqSource
from agent_base.extensions.logqueue import LogQueuePublisher, RabbitMqPublisher

_COUNT = 20
_ROUNDTRIP_TIMEOUT_SECONDS = 15.0


def _settings() -> LogQueueSettings:
    pytest.importorskip("aio_pika")
    url = os.environ.get("LOG_QUEUE_URL", "amqp://agentbase:agentbase@127.0.0.1:5672/%2F")
    suffix = uuid.uuid4().hex[:8]
    return LogQueueSettings(
        url=url, exchange=f"test.logqueue.{suffix}", queue=f"test.logqueue.{suffix}"
    )


def _publisher_or_skip(settings: LogQueueSettings) -> LogQueuePublisher:
    publisher = RabbitMqPublisher(settings)
    try:
        publisher.connect()
    except Exception as exc:  # 连不上即跳过；只报类型，异常文本可能带连接细节
        pytest.skip(f"rabbitmq not reachable ({type(exc).__name__})")
    return publisher


def _open_source(settings: LogQueueSettings) -> RabbitMqSource:
    source = RabbitMqSource(settings, batch_size=_COUNT)
    source.open()
    return source


def _drop_topology(settings: LogQueueSettings) -> None:
    """删除本次运行的测试交换机与队列（新开一条连接，不依赖用例里的对象状态）。"""

    async def _drop() -> None:
        import aio_pika

        connection = await aio_pika.connect(settings.url.get_secret_value())
        try:
            channel = await connection.channel()
            queue = await channel.declare_queue(settings.queue, passive=True)
            await queue.delete(if_unused=False, if_empty=False)
            exchange = await channel.get_exchange(settings.exchange, ensure=False)
            await exchange.delete(if_unused=False)
        finally:
            await connection.close()

    asyncio.run(_drop())


def _sent() -> list[str]:
    import json

    return [
        json.dumps({"seq": i, "note": "中文 ✓ log line"}, ensure_ascii=False) for i in range(_COUNT)
    ]


@pytest.mark.integration
def test_integration_publish_and_consume_roundtrip() -> None:
    """发布 20 条，经 RabbitMqSource 取回逐条相等；确认后队列清空。"""
    settings = _settings()
    publisher = _publisher_or_skip(settings)  # 连不上即跳过
    source = _open_source(settings)  # 发布前先声明测试队列与绑定，消息才会路由进来
    try:
        sent = _sent()
        publisher.publish(sent)
        received: list[Message] = []
        deadline = time.monotonic() + _ROUNDTRIP_TIMEOUT_SECONDS
        while len(received) < _COUNT and time.monotonic() < deadline:
            received.extend(source.fetch(timeout=1.0))
        assert [message.body for message in received] == sent
        tags = [message.delivery_tag for message in received]
        assert len(set(tags)) == _COUNT
        source.ack(received)
        assert source.fetch(timeout=0.5) == []  # 全部确认，没有残留
    finally:
        source.close()
        publisher.close()
        _drop_topology(settings)


@pytest.mark.integration
def test_integration_consumer_drains_backlog_into_jsonl(tmp_path: Path) -> None:
    """消费程序后启动：队列里积压的日志被取回并逐行写入 JSONL（至少一次语义的正常路径）。"""
    settings = _settings()
    publisher = _publisher_or_skip(settings)  # 发布端自己声明拓扑，消息先积压
    try:
        sent = _sent()
        publisher.publish(sent)
        consumer = LogConsumer(
            RabbitMqSource(settings, batch_size=_COUNT),
            JsonlSink(tmp_path),
            batch_size=_COUNT,
            print_line=None,
        )
        try:
            assert consumer.run(once=_COUNT) == _COUNT
        finally:
            consumer.close()
        assert JsonlSink(tmp_path).path_for().read_text(encoding="utf-8").splitlines() == sent
    finally:
        publisher.close()
        _drop_topology(settings)
