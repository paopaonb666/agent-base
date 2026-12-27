"""日志外送队列（ADR-015）：root logger 的外送处理器 + 后台转发线程。

服务把每条日志记录（已带 ``request_id``）异步送进本机 RabbitMQ；一个独立
的消费程序（``entrypoints/logconsumer.py``）从队列取日志、确认、写 JSONL。
队列只外送日志，不执行任务、不承载业务状态——ADR-007 否决的"消息队列作为
任务系统"不变，调度器仍在进程内。

数据路径::

    logger.info(...)
      ├─▶ 控制台处理器（现有，同步写入，不改）
      └─▶ LogQueueHandler（挂在 root logger，名 agent_base.logqueue）
            ① RequestIdFilter 补 request_id → ② 序列化成一行 JSON → ③ put_nowait
          后台守护线程 log-queue（全服务唯一连接 RabbitMQ 的线程）
            ④ 凑批 → ⑤ 发布并等 RabbitMQ 确认；失败则退避重连，这批留在手里

设计要点：

- **上下文断点在入队处**：队列是 ContextVar 的边界——日志入队后就脱离了
  请求的 ``request_id``。补 ID 与序列化必须在"调用 logger 的那个线程或
  任务"里完成，``emit`` 只做这两件事加一次 ``put_nowait``：不碰网络和
  磁盘，任何异常都不外抛（外送是旁路，不能拖垮或打断调用方）。
- **尽力而为**：队列满即计数丢弃；发送失败不丢这批数据，恢复后先发它
  （一段里部分送达后断线会整批重发，所以语义是至少一次）。告警限频，
  且由 ``agent_base.logqueue`` logger 发出——会出现在控制台，但被处理器
  跳过，不会再次外送。
- **连不上不阻塞启动**：与 Redis 的"启用即承诺"相反——日志是旁路数据，
  后台线程自动重连，``/health`` 报 ``error`` 让它可见，但不决定服务能否
  提供服务。
- **适配器刻意做薄**：真实网络代码（``RabbitMqPublisher``）在默认测试里
  执行不到，重试、凑批、截断等逻辑全部放在 ``LogQueueForwarder``，用
  手写替身覆盖；真连语义走 integration 标记。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import queue
import socket
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from agent_base.extensions.amqp import (
    CLOSE_TIMEOUT_SECONDS,
    CONNECT_TIMEOUT_SECONDS,
    AioPikaRunner,
    AmqpError,
    bind_queue,
    close_quietly,
    connect,
    declare_exchange,
    declare_queue,
)
from agent_base.extensions.amqp import (
    build_connection_url as build_amqp_connection_url,
)
from agent_base.extensions.amqp import (
    import_aio_pika as _import_aio_pika,
)
from agent_base.extensions.observability import (
    LOG_QUEUE_HANDLER_NAME,
    JsonFormatter,
    RequestIdFilter,
)

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import LogQueueSettings

logger = logging.getLogger("agent_base.logqueue")

# 处理器名与本模块 logger 名相同：处理器据此跳过自身记录（告警只到控制台，
# 不会回灌队列再次外送）。名字的唯一事实源在 observability（setup_logging
# 按它幂等摘挂）。
HANDLER_NAME = LOG_QUEUE_HANDLER_NAME

# routing key：交换机 agent-base.logs --app--> 队列 agent-base.logs.app。
ROUTING_KEY = "app"

# 重连退避起点（秒）：1、2、4… 翻倍增长，上限 reconnect_max_seconds，
# 成功一次后归位。
BACKOFF_START_SECONDS = 1.0
# 排空期睡眠的时钟量化余量（秒）。``time.monotonic`` 在 Windows 上是
# GetTickCount64，名义分辨率 15.625 ms（实际中断周期略有出入），读数
# 最多滞后真实时间一个栅格。排空期最后一档按"剩余量 + 余量"睡，保证
# 醒来读数 ≥ deadline 时真实时间必已到达——取两个名义栅格留出入。
# POSIX 上读数远细于此，取同一值只是多睡一瞬（每次关停至多一次）。
_CLOCK_GRID_SECONDS = 2 * 15.625 / 1000.0
# 告警限频间隔（秒）：broker 不可达期间每 30 秒最多一条告警。
WARN_INTERVAL_SECONDS = 30.0
# message / exc_info 的截断上限（字符）：日志记录不是载荷通道。
FIELD_MAX_CHARS = 65536
_TRUNCATED_MARK = "…[truncated]"

# 单条消息等待 publisher confirm 的上限（秒）：超时或被拒都按"未送达"处理，
# 整批留给转发器重发。
CONFIRM_TIMEOUT_SECONDS = 5.0


class LogQueueError(RuntimeError):
    """日志外送队列的配置类错误（启用但缺客户端库等，启动 fail-fast）。"""


@runtime_checkable
class LogQueuePublisher(Protocol):
    """发布端的阻塞式接口；四个方法只在后台线程里调用。"""

    def connect(self) -> None:
        """建立连接；失败抛异常。"""
        ...

    def publish(self, messages: Sequence[str]) -> None:
        """全部确认后才返回；任何失败抛异常，整批视为未送达。"""
        ...

    def keepalive(self) -> None:
        """空闲时驱动心跳；失败抛异常。"""
        ...

    def close(self) -> None:
        """幂等，不抛。"""
        ...


def _truncate(value: str) -> str:
    if len(value) <= FIELD_MAX_CHARS:
        return value
    return value[:FIELD_MAX_CHARS] + _TRUNCATED_MARK


class ShipFormatter(JsonFormatter):
    """外送消息体：``JsonFormatter`` 的字段 + 来源字段 ``host`` / ``pid``。"""

    def __init__(self) -> None:
        super().__init__()
        self._host = socket.gethostname()

    def payload(self, record: logging.LogRecord) -> dict[str, object]:
        # 截断在序列化之前做，产出恒为一行合法 JSON。
        payload = super().payload(record)
        payload["message"] = _truncate(str(payload["message"]))
        if "exc_info" in payload:
            payload["exc_info"] = _truncate(str(payload["exc_info"]))
        payload["host"] = self._host
        payload["pid"] = os.getpid()
        return payload


_SHIP_FORMATTER = ShipFormatter()


def _utf8_encodable(line: str) -> str:
    """保证一行能以 UTF-8 编码。

    孤立代理字符（Windows 上路径解码的残留）本身是合法的 ``str``，
    ``json.dumps`` 也放行，但 aio-pika 发布时编码会抛 ``UnicodeEncodeError``
    ——那样这一批永远发不出去，整条外送通道被它堵死。把这类字符转义掉
    （产出仍是合法 JSON），而不是反复重发或丢掉整批。
    """
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:
        return line.encode("utf-8", errors="backslashreplace").decode("utf-8")
    return line


def format_ship_record(record: logging.LogRecord) -> str:
    """把一条记录序列化成外送的一行 JSON。"""
    return _utf8_encodable(_SHIP_FORMATTER.format(record))


class LogQueueHandler(logging.Handler):
    """root logger 上的外送处理器（名 ``agent_base.logqueue``，级别 NOTSET）。"""

    def __init__(self, forwarder: LogQueueForwarder) -> None:
        super().__init__(level=logging.NOTSET)
        self.set_name(HANDLER_NAME)
        self.addFilter(RequestIdFilter())
        self._forwarder = forwarder

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self._forwarder.closed:
                return
            if record.name == HANDLER_NAME or record.name.startswith(HANDLER_NAME + "."):
                # 自身记录（重连告警等）只到控制台，不回灌队列。
                return
            self._forwarder.offer(format_ship_record(record))
        except Exception:
            # 序列化失败等：计一次丢弃，绝不把异常抛回调用 logger 的线程。
            self._forwarder.count_dropped()


@dataclass(frozen=True)
class LogQueueStats:
    """转发器的累计计数快照（``pending`` 是瞬时值）。"""

    published: int
    dropped: int
    failures: int
    pending: int


def endpoint(settings: LogQueueSettings) -> str:
    """连接目标的 ``host:port``（供日志与报错使用）——绝不带 URL 里的凭据。"""
    try:
        parts = urlsplit(settings.url.get_secret_value())
        port = parts.port or (5671 if parts.scheme == "amqps" else 5672)
        return f"{parts.hostname}:{port}"
    except ValueError:
        # 端口等片段非法：urlsplit 抛 ValueError；连接阶段会报真实错误。
        return "unknown"


class LogQueueForwarder:
    """有界队列 + 后台发布线程；``handler`` 挂到 root logger 上。"""

    def __init__(
        self,
        settings: LogQueueSettings,
        publisher: LogQueuePublisher,
        *,
        start_thread: bool = True,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._settings = settings
        self._publisher = publisher
        self._clock = clock
        self._stop = threading.Event()
        # sleep 缺省走 stop.wait：置停止标志时睡眠立即返回，关停不被退避拖住。
        self._sleep: Callable[[float], None] = sleep if sleep is not None else self._wait
        self._queue: queue.Queue[str] = queue.Queue(maxsize=settings.queue_size)
        # 计数器、健康标志、退避状态与限频时间戳共用一把锁。
        self._lock = threading.Lock()
        self._published = 0
        self._dropped = 0
        self._failures = 0
        self._healthy = False
        self._closed = False
        self._deadline: float | None = None
        self._backoff = BACKOFF_START_SECONDS
        self._last_warn: float | None = None
        # 连接标志与重试批只有后台线程（或测试直接调 _run_once）触碰。
        self._connected = False
        self._retry: list[str] = []
        self._ready_depth: int | None = None
        self.handler = LogQueueHandler(self)
        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="log-queue", daemon=True)
            self._thread.start()

    # -- 入队侧（调用 logger 的线程） ----------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    def offer(self, line: str) -> None:
        """入队（非阻塞）；队列满则计数丢弃，不抛。"""
        try:
            self._queue.put_nowait(line)
        except queue.Full:
            self.count_dropped()

    def count_dropped(self) -> None:
        """记一次"未能入队"（队列满或序列化失败）。"""
        with self._lock:
            self._dropped += 1

    # -- 观测 ----------------------------------------------------------------

    def stats(self) -> LogQueueStats:
        with self._lock:
            return LogQueueStats(
                published=self._published,
                dropped=self._dropped,
                failures=self._failures,
                pending=self._queue.qsize() + len(self._retry),
            )

    def health(self) -> str:
        """``ok`` / ``error``：最近一次连接或发布是否成功。"""
        with self._lock:
            return "ok" if self._healthy else "error"

    async def refresh_depth(self) -> None:
        """在线程中采集队列深度并缓存，供 /metrics 渲染时零阻塞读取。"""
        depth_fn = getattr(self._publisher, "queue_depth", None)
        if depth_fn is None or self.health() != "ok":
            return
        try:
            depth = await asyncio.to_thread(depth_fn)
        except Exception:
            return
        self._ready_depth = int(depth)

    def render_metrics(self, *, include_depth: bool = True) -> str:
        """Prometheus 文本（不带 label，风格同 extensions/metrics.py）。

        ``include_depth=False`` 时只渲染缓存深度（/metrics 先 await
        ``refresh_depth()`` 在线程中采集）；默认保留同步采集以兼容直接调用。
        """
        stats = self.stats()
        body = (
            f"log_queue_published_total {stats.published}\n"
            f"log_queue_dropped_total {stats.dropped}\n"
            f"log_queue_publish_failures_total {stats.failures}\n"
            f"log_queue_pending {stats.pending}\n"
        )
        if include_depth:
            depth_fn = getattr(self._publisher, "queue_depth", None)
            if depth_fn is not None and self.health() == "ok":
                with contextlib.suppress(Exception):
                    body += f"log_queue_ready {int(depth_fn())}\n"
        elif self._ready_depth is not None:
            body += f"log_queue_ready {self._ready_depth}\n"
        return body

    # -- 生命周期 ------------------------------------------------------------

    async def aclose(self) -> None:
        """关停：置停止标志，让线程排空队列（至多 drain_timeout_seconds）后退出。"""
        with self._lock:
            self._closed = True
            self._deadline = self._clock() + self._settings.drain_timeout_seconds
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            await asyncio.to_thread(thread.join, self._settings.drain_timeout_seconds + 5)

    # -- 后台线程 ------------------------------------------------------------

    def _run(self) -> None:
        while True:
            try:
                if not self._run_once():
                    return
            except Exception:
                # _run_once 已消化 publisher 的全部异常；走到这里只能是转发器
                # 自身的缺陷。线程静默死掉等于日志从此不再外送——重置连接
                # 状态、告警、退避后重来，而不是让守护线程无声退出。
                self._connected = False
                with self._lock:
                    self._healthy = False
                logger.exception("log-queue: forwarder crashed; reconnecting")
                self._sleep(self._settings.reconnect_max_seconds)

    def _run_once(self, deadline: float | None = None) -> bool:
        """执行一轮，返回是否应继续（测试直接调用它，不需要真线程）。"""
        if deadline is None:
            deadline = self._deadline
        if self._stop.is_set() and (
            (not self._retry and self._queue.empty()) or self._past(deadline)
        ):
            # 排空完毕或超时：退出前释放连接（close 幂等、不抛）。
            self._publisher.close()
            return False
        if not self._connected:
            try:
                self._publisher.connect()
            except Exception as exc:
                # 只写异常类型与 host:port——异常文本和 URL 都可能带凭据。
                self._set_healthy(False)
                self._warn(
                    "log-queue: cannot connect to %s (%s); retrying in background, "
                    "logs are buffered locally",
                    endpoint(self._settings),
                    type(exc).__name__,
                )
                self._sleep_backoff(deadline)
                return True
            self._connected = True
            self._backoff = BACKOFF_START_SECONDS
            # 握手（含鉴权与拓扑声明）成功即证明 broker 可用：健康置位。
            self._set_healthy(True)
        if not self._retry:
            # 排空期间（停止标志已置）不再等新日志，改用非阻塞取。
            try:
                first = (
                    self._queue.get_nowait()
                    if self._stop.is_set()
                    else self._queue.get(timeout=self._settings.flush_interval_seconds)
                )
            except queue.Empty:
                # 空闲：驱动一次心跳。RabbitMQ 靠心跳判断连接存活，线程只
                # 等队列、不收发数据，约两分钟后会被单方面断开。
                try:
                    self._publisher.keepalive()
                except Exception as exc:
                    self._set_healthy(False)
                    self._connected = False
                    self._warn("log-queue: keepalive failed (%s); reconnecting", type(exc).__name__)
                    self._sleep_backoff(deadline)
                return True
            batch = [first]
            while len(batch) < self._settings.batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            self._retry = batch
        try:
            self._publisher.publish(self._retry)
        except Exception as exc:
            # 这批留在手里：恢复后先发它（至少一次语义的来源）。
            with self._lock:
                self._failures += 1
                self._healthy = False
            self._connected = False
            self._warn(
                "log-queue: publish failed (%s); keeping %d message(s) for retry",
                type(exc).__name__,
                len(self._retry),
            )
            self._sleep_backoff(deadline)
            return True
        published = len(self._retry)
        self._retry = []
        self._backoff = BACKOFF_START_SECONDS
        self._set_healthy(True)
        with self._lock:
            self._published += published
        return True

    # -- 内部 ----------------------------------------------------------------

    def _wait(self, delay: float) -> None:
        """缺省的退避睡眠。

        停止标志未置时走 ``stop.wait``：关停请求一到立即醒来，尽快开始排空。
        标志已置（排空中）时改用真睡——此时 ``stop.wait`` 会立即返回，退避
        形同虚设，线程会对着不可达的 broker 空转重连直到 deadline。
        """
        if self._stop.is_set():
            time.sleep(delay)
        else:
            self._stop.wait(delay)

    def _past(self, deadline: float | None) -> bool:
        return deadline is not None and self._clock() >= deadline

    def _set_healthy(self, healthy: bool) -> None:
        with self._lock:
            self._healthy = healthy

    def _sleep_backoff(self, deadline: float | None) -> None:
        """退避睡眠 1、2、4… 秒（封顶 reconnect_max_seconds）；排空期间不超过 deadline。

        排空期（deadline 非空）按退避档位睡、截断到"deadline 剩余量 +
        时钟量化余量"——deadline 前保留多次重连机会。

        为什么要加余量（perf B0 的 50% flaky 根因）：Windows
        ``time.monotonic`` 是 GetTickCount64，读数量化到 15.625 ms 栅格
        且**向下取整**，最多滞后真实时间一个栅格。睡满"剩余量"后真实
        时间恰好到 deadline，但醒来读数仍可能比 deadline 小一个栅格，
        ``_run_once`` 顶部据此判定未超时，于是再连一次 broker。多睡
        ``_CLOCK_GRID_SECONDS`` 让醒来读数必已 ≥ deadline。只影响被
        deadline 截断的最后一档（其余档位的退避时长本就短于剩余量）。
        """
        delay = self._backoff
        self._backoff = min(self._backoff * 2, self._settings.reconnect_max_seconds)
        if deadline is None:
            if delay > 0:
                self._sleep(delay)
            return
        budget = min(delay, max(deadline - self._clock(), 0.0) + _CLOCK_GRID_SECONDS)
        if budget > 0.0:
            self._sleep(budget)

    def _warn(self, message: str, *args: object) -> None:
        """限频告警（每 WARN_INTERVAL_SECONDS 最多一条），只到控制台。"""
        now = self._clock()
        with self._lock:
            last = self._last_warn
            if last is not None and now - last < WARN_INTERVAL_SECONDS:
                return
            self._last_warn = now
        logger.warning(message, *args)


def build_connection_url(settings: LogQueueSettings) -> str:
    """由 ``LOG_QUEUE_URL`` 构造 aio-pika 连接串（密码/vhost 可覆盖）。"""
    return build_amqp_connection_url(
        settings.url.get_secret_value(),
        password=settings.password.get_secret_value(),
        vhost=settings.vhost,
    )


async def declare_topology(channel: Any, settings: LogQueueSettings) -> tuple[Any, Any]:
    """幂等声明交换机 / 队列 / 绑定（均持久化），返回 ``(交换机, 队列)``。

    发布端与消费端声明同一套：两端谁先启动都能自举，broker 重启后积压的
    日志还在。direct 交换机按 routing key 精确匹配（当前只有一个 ``app``）。
    """
    exchange = await declare_exchange(channel, settings.exchange, exchange_type="direct")
    queue = await declare_queue(channel, settings.queue)
    await bind_queue(queue, exchange, ROUTING_KEY)
    return exchange, queue


class RabbitMqPublisher:
    """``LogQueuePublisher`` 的 aio-pika 适配器（同步外观 + 专属事件循环线程）。

    重试、凑批、截断都在 ``LogQueueForwarder``——真实网络代码在默认测试里
    执行不到，逻辑放在这里会拉低覆盖率门。

    日志外送仍由后台转发线程驱动；aio-pika 连接绑定在 ``AioPikaRunner`` 的
    专属事件循环线程上，由它维持心跳与 publisher confirm。
    """

    def __init__(self, settings: LogQueueSettings) -> None:
        self._settings = settings
        self._runner: AioPikaRunner | None = None
        self._conn: Any = None
        self._channel: Any = None
        self._exchange: Any = None
        self._aio_pika: Any = None

    def connect(self) -> None:
        """建连 → 开信道 → 幂等声明拓扑；任一步失败都抛。"""
        self.close()
        runner = AioPikaRunner("log-queue-amqp")
        try:
            conn, channel, exchange, aio_pika = runner.run(
                self._connect_async(), timeout=CONNECT_TIMEOUT_SECONDS + 1.0
            )
        except Exception:
            runner.close()
            raise
        self._runner, self._conn, self._channel = runner, conn, channel
        self._exchange, self._aio_pika = exchange, aio_pika

    async def _connect_async(self) -> tuple[Any, Any, Any, Any]:
        aio_pika = import_aio_pika()
        connection = await connect(
            self._settings.url.get_secret_value(),
            password=self._settings.password.get_secret_value(),
            vhost=self._settings.vhost,
        )
        channel: Any = None
        try:
            channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
            exchange, _queue = await declare_topology(channel, self._settings)
        except BaseException:
            await close_quietly(channel)
            await close_quietly(connection)
            raise
        return connection, channel, exchange, aio_pika

    def publish(self, messages: Sequence[str]) -> None:
        """逐条发布并等每条确认；全部确认后才返回，任何失败抛异常。"""
        runner = self._runner
        if runner is None or self._exchange is None or self._aio_pika is None:
            raise LogQueueError("log-queue: publisher is not connected")
        runner.run(self._publish_async(messages))

    async def _publish_async(self, messages: Sequence[str]) -> None:
        aio_pika = self._aio_pika
        exchange = self._exchange
        if aio_pika is None or exchange is None:
            raise LogQueueError("log-queue: publisher is not connected")
        for line in messages:
            headers: dict[str, str] = {}
            with contextlib.suppress(ValueError, TypeError):
                payload = json.loads(line)
                if isinstance(payload, dict):
                    rid = payload.get("request_id")
                    if isinstance(rid, str) and rid and rid != "-":
                        headers["request_id"] = rid
                    trace = payload.get("trace_id")
                    if isinstance(trace, str) and trace:
                        headers["trace_id"] = trace
            message = aio_pika.Message(
                body=line.encode("utf-8"),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
                app_id="agent-base",
                message_id=uuid.uuid4().hex,
                timestamp=int(time.time()),
                headers=headers or None,
            )
            try:
                await exchange.publish(
                    message, ROUTING_KEY, mandatory=False, timeout=CONFIRM_TIMEOUT_SECONDS
                )
            except TimeoutError as exc:
                raise TimeoutError(
                    f"log-queue: no publisher confirm within {CONFIRM_TIMEOUT_SECONDS} seconds"
                ) from exc
            except aio_pika.exceptions.DeliveryError as exc:
                raise RuntimeError("log-queue: broker nacked the publish") from exc

    def keepalive(self) -> None:
        """空闲保活：确认连接仍然打开，断了就抛（转发器据此重连）。"""
        if (
            self._runner is None
            or self._conn is None
            or bool(getattr(self._conn, "is_closed", True))
        ):
            raise ConnectionError("log-queue: connection to broker is closed")

    def queue_depth(self) -> int:
        """查询日志队列 Ready 数（passive declare；WP3 条目 74）。"""
        runner = self._runner
        if runner is None or self._channel is None:
            raise LogQueueError("log-queue: publisher is not connected")
        return int(runner.run(self._queue_depth_async(), timeout=2.0))

    async def _queue_depth_async(self) -> int:
        queue = await self._channel.declare_queue(self._settings.queue, passive=True, timeout=1.0)
        result = queue.declaration_result
        return int(getattr(result, "message_count", 0) or 0)

    def close(self) -> None:
        """关闭信道和连接；幂等，不抛。"""
        runner, channel, connection = self._runner, self._channel, self._conn
        self._runner = self._conn = self._channel = self._exchange = self._aio_pika = None
        if runner is not None:
            with contextlib.suppress(Exception):
                runner.run(
                    self._close_async(channel, connection),
                    timeout=CLOSE_TIMEOUT_SECONDS + 1.0,
                )
            runner.close()

    @staticmethod
    async def _close_async(channel: Any, connection: Any) -> None:
        await close_quietly(channel)
        await close_quietly(connection)


def import_aio_pika() -> Any:
    """延迟导入 aio-pika；未安装时抛 ``LogQueueError``（配置类错误，带安装提示）。

    延迟到"确实要用"的时刻（``LOG_QUEUE_ENABLED=true`` 的装配、消费程序
    启动）：默认关闭时零导入开销。
    """
    try:
        return _import_aio_pika()
    except AmqpError as exc:
        raise LogQueueError(str(exc)) from exc


def build_log_queue(settings: LogQueueSettings) -> LogQueueForwarder | None:
    """按配置装配日志外送；未启用返回 ``None``（不导入 aio-pika、不起线程）。

    启用但缺客户端库抛 ``LogQueueError``（配置类错误，启动 fail-fast）。
    """
    if not settings.enabled:
        return None
    import_aio_pika()
    return LogQueueForwarder(settings, RabbitMqPublisher(settings))


__all__ = [
    "BACKOFF_START_SECONDS",
    "CLOSE_TIMEOUT_SECONDS",
    "CONFIRM_TIMEOUT_SECONDS",
    "CONNECT_TIMEOUT_SECONDS",
    "FIELD_MAX_CHARS",
    "HANDLER_NAME",
    "ROUTING_KEY",
    "WARN_INTERVAL_SECONDS",
    "LogQueueError",
    "LogQueueForwarder",
    "LogQueueHandler",
    "LogQueuePublisher",
    "LogQueueStats",
    "RabbitMqPublisher",
    "ShipFormatter",
    "build_connection_url",
    "build_log_queue",
    "declare_topology",
    "endpoint",
    "format_ship_record",
    "import_aio_pika",
]
