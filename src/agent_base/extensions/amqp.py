"""RabbitMQ 公共连接/拓扑辅助（WP3 条目 70）。

日志外送（ADR-015）与任务队列（ADR-017）共用同一套连接参数、关闭与
声明原语；本模块只做薄封装，不持有连接状态，便于两个上层各自管理
重连与线程模型。
"""

from __future__ import annotations

import contextlib
from typing import Any

# 建连（TCP + AMQP 握手）等待上限（秒）。
CONNECT_TIMEOUT_SECONDS = 10.0
# 关闭信道 / 连接的等待上限（秒）。
CLOSE_TIMEOUT_SECONDS = 3.0
# broker 资源告警时连接最多阻塞多久（秒）。
BLOCKED_CONNECTION_TIMEOUT_SECONDS = 30.0


class AmqpError(RuntimeError):
    """AMQP 配置/连接类错误（启用但缺 pika 等，启动 fail-fast）。"""


def import_pika() -> Any:
    """延迟导入 pika；未安装时抛 ``AmqpError``（带安装提示）。"""
    try:
        import pika
    except ImportError as exc:
        raise AmqpError(
            '未安装 [logqueue] extras（缺少 pika）：pip install -e ".[logqueue]"'
        ) from exc
    return pika


def build_connection_parameters(
    pika: Any,
    url: str,
    *,
    password: str = "",
    vhost: str = "",
    blocked_timeout: float = BLOCKED_CONNECTION_TIMEOUT_SECONDS,
) -> Any:
    """由 AMQP URL 建 pika 连接参数。

    ``password`` 非空时覆盖 URL 内嵌密码；``vhost`` 非空时覆盖 URL 内嵌
    vhost（多环境隔离）。``blocked_connection_timeout`` 防止 broker 资源
    告警时把发布线程无限期挂住。
    """
    params = pika.URLParameters(url)
    if password:
        params.credentials = pika.PlainCredentials(params.credentials.username, password)
    if vhost:
        params.virtual_host = vhost
    params.blocked_connection_timeout = blocked_timeout
    return params


def close_quietly(target: Any, timeout: float = CLOSE_TIMEOUT_SECONDS) -> None:
    """关闭一个 pika 对象（信道或连接），吞掉异常。"""
    if target is None:
        return
    with contextlib.suppress(Exception):
        target.close(timeout=timeout)


def declare_exchange(channel: Any, name: str, *, exchange_type: str = "direct") -> None:
    """幂等声明持久化交换机。"""
    channel.exchange_declare(name, exchange_type=exchange_type, durable=True)


def declare_queue(channel: Any, name: str, *, arguments: dict[str, Any] | None = None) -> None:
    """幂等声明持久化队列（可选 DLX/TTL 参数）。"""
    channel.queue_declare(name, durable=True, arguments=arguments)


def bind_queue(channel: Any, queue: str, exchange: str, routing_key: str) -> None:
    """把队列绑定到交换机。"""
    channel.queue_bind(queue, exchange, routing_key)


__all__ = [
    "BLOCKED_CONNECTION_TIMEOUT_SECONDS",
    "CLOSE_TIMEOUT_SECONDS",
    "CONNECT_TIMEOUT_SECONDS",
    "AmqpError",
    "bind_queue",
    "build_connection_parameters",
    "close_quietly",
    "declare_exchange",
    "declare_queue",
    "import_pika",
]
