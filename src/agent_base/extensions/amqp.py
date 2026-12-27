"""RabbitMQ 公共连接/拓扑辅助（ADR-015 / ADR-017，D4=A）。

日志外送（ADR-015）与任务队列（ADR-017）共用同一套连接参数、关闭与
声明原语；本模块只做薄封装，不持有连接状态，便于两个上层各自管理
重连与线程模型。

D4=A 起统一使用 ``aio-pika``（Python ≥ 3.11）。任务队列与 worker 直接
走原生异步接口；日志外送/日志消费仍保留后台线程/同步 CLI 形态，由
``AioPikaRunner`` 在专属事件循环线程里驱动 aio-pika 连接。
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar
from urllib.parse import quote, unquote, urlsplit, urlunsplit

# 建连（TCP + AMQP 握手）等待上限（秒）。
CONNECT_TIMEOUT_SECONDS = 10.0
# 关闭信道 / 连接的等待上限（秒）。
CLOSE_TIMEOUT_SECONDS = 3.0

_T = TypeVar("_T")


class AmqpError(RuntimeError):
    """AMQP 配置/连接类错误（启用但缺 aio-pika 等，启动 fail-fast）。"""


def import_aio_pika() -> Any:
    """延迟导入 aio-pika；未安装时抛 ``AmqpError``（带安装提示）。"""
    try:
        import aio_pika
    except ImportError as exc:
        raise AmqpError(
            '未安装 [logqueue] extras（缺少 aio-pika）：pip install -e ".[logqueue]"'
        ) from exc
    return aio_pika


def build_connection_url(url: str, *, password: str = "", vhost: str = "") -> str:
    """由 AMQP URL 构造 aio-pika 连接串。

    ``password`` 非空时覆盖 URL 内嵌密码；``vhost`` 非空时覆盖 URL 内嵌
    vhost（多环境隔离）。用户名、主机、端口、查询参数原样保留；密码与
    vhost 按 URL 规则转义，避免特殊字符破坏连接串。
    """
    parts = urlsplit(url)
    raw_username = parts.username
    raw_password = parts.password
    username = unquote(raw_username) if raw_username is not None else "guest"
    current_password = unquote(raw_password) if raw_password is not None else ""
    effective_password = password or current_password
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parts.port is not None:
        netloc += f":{parts.port}"
    if raw_username is not None or raw_password is not None or password:
        if effective_password:
            userinfo = f"{quote(username, safe='')}:{quote(effective_password, safe='')}"
        else:
            userinfo = quote(username, safe="")
        netloc = f"{userinfo}@{netloc}"
    path = parts.path
    if vhost:
        path = "/" + quote(vhost, safe="")
    return urlunsplit((parts.scheme, netloc, path, parts.query, parts.fragment))


async def connect(
    url: str,
    *,
    password: str = "",
    vhost: str = "",
    timeout: float = CONNECT_TIMEOUT_SECONDS,
) -> Any:
    """建立 aio-pika 连接（单连接，由调用方负责重连与关闭）。"""
    aio_pika = import_aio_pika()
    return await aio_pika.connect(
        build_connection_url(url, password=password, vhost=vhost),
        timeout=timeout,
    )


async def close_quietly(target: Any, timeout: float = CLOSE_TIMEOUT_SECONDS) -> None:
    """关闭一个 aio-pika 对象（信道或连接），吞掉异常。"""
    if target is None:
        return
    with contextlib.suppress(Exception):
        await asyncio.wait_for(target.close(), timeout=timeout)


async def declare_exchange(channel: Any, name: str, *, exchange_type: str = "direct") -> Any:
    """幂等声明持久化交换机，返回交换机对象。"""
    return await channel.declare_exchange(name, type=exchange_type, durable=True)


async def declare_queue(channel: Any, name: str, *, arguments: dict[str, Any] | None = None) -> Any:
    """幂等声明持久化队列（可选 DLX/TTL 参数），返回队列对象。"""
    return await channel.declare_queue(name, durable=True, arguments=arguments)


async def bind_queue(queue: Any, exchange: Any, routing_key: str) -> None:
    """把队列绑定到交换机。"""
    await queue.bind(exchange, routing_key)


class AioPikaRunner:
    """在专属后台线程里运行 aio-pika 事件循环的同步桥。

    仅用于仍以同步接口暴露的日志外送/日志消费适配器（ADR-015）：它们
    的调用线程是后台转发线程或 CLI 主线程，不能直接驱动 asyncio。任务
    队列/worker 不使用本类，直接走原生异步。
    """

    def __init__(self, name: str = "amqp-loop") -> None:
        self._loop = asyncio.new_event_loop()
        self._closed = False
        self._tasks: set[asyncio.Task[Any]] = set()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, _T], *, timeout: float | None = None) -> _T:
        """在事件循环线程里执行协程并等待结果。

        超时后取消协程并等待其取消清理完成，再抛出 ``TimeoutError``；
        否则调用方紧接着 ``close()`` 停掉事件循环，清理协程可能来不及关闭
        半开的连接。
        """
        if self._closed:
            coro.close()
            raise RuntimeError("amqp runner is closed")
        future: concurrent.futures.Future[_T] = concurrent.futures.Future()
        task_box: list[asyncio.Task[_T]] = []

        def schedule() -> None:
            if self._closed:
                coro.close()
                if not future.done():
                    future.set_exception(RuntimeError("amqp runner is closed"))
                return
            try:
                task = self._loop.create_task(coro)
            except Exception as exc:
                coro.close()
                if not future.done():
                    future.set_exception(exc)
                return
            task_box.append(task)
            self._tasks.add(task)

            def done(t: asyncio.Task[_T]) -> None:
                self._tasks.discard(t)
                if future.done():
                    return
                if t.cancelled():
                    future.cancel()
                    return
                exc = t.exception()
                if exc is not None:
                    future.set_exception(exc)
                else:
                    future.set_result(t.result())

            task.add_done_callback(done)

        try:
            self._loop.call_soon_threadsafe(schedule)
        except RuntimeError:
            coro.close()
            raise
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            self._cancel_and_wait(task_box, future)
            raise

    def _cancel_and_wait(
        self,
        task_box: list[asyncio.Task[_T]],
        future: concurrent.futures.Future[_T],
    ) -> None:
        def cancel() -> None:
            if task_box:
                task_box[0].cancel()

        try:
            self._loop.call_soon_threadsafe(cancel)
        except RuntimeError:
            return
        with contextlib.suppress(Exception):
            future.result(timeout=CLOSE_TIMEOUT_SECONDS * 2 + 1.0)

    def close(self, timeout: float = CLOSE_TIMEOUT_SECONDS) -> None:
        """停止事件循环线程；先取消并等待在途协程清理，幂等。"""
        if self._closed:
            return
        self._closed = True

        async def shutdown() -> None:
            current = asyncio.current_task()
            tasks = [task for task in self._tasks if task is not current and not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._loop.stop()

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(lambda: asyncio.create_task(shutdown()))
        self._thread.join(timeout=timeout)
        if not self._thread.is_alive():
            self._loop.close()


__all__ = [
    "CLOSE_TIMEOUT_SECONDS",
    "CONNECT_TIMEOUT_SECONDS",
    "AioPikaRunner",
    "AmqpError",
    "bind_queue",
    "build_connection_url",
    "close_quietly",
    "connect",
    "declare_exchange",
    "declare_queue",
    "import_aio_pika",
]
