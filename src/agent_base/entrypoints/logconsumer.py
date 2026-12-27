"""日志外送队列的独立消费程序（ADR-015）。

从 RabbitMQ 取服务外送的日志，追加写 ``logs/agent-base-YYYYMMDD.jsonl``
并在终端打印。与服务进程完全解耦：消费程序停掉时日志在队列里积压，
重启后继续消化。它只做"取一批 → 写盘 → 整批确认"，不解释日志内容，
也不承载任何业务状态。

运行::

    agent-base-log-consumer          # 或 python -m agent_base.entrypoints.logconsumer
    agent-base-log-consumer --out ./logs --batch-size 100   # 批大小 = prefetch
    agent-base-log-consumer --once 1000                     # 处理满 N 条后退出
    agent-base-log-consumer --quiet                         # 只写文件，不逐条打印

连接参数读 ``Settings().log_queue``——与服务的 ``.env`` 共用；不看
``enabled``，消费程序本来就独立于服务是否开启外送。

送达语义是至少一次：写盘成功后才确认，写盘失败整批 nack 重投。所以
文件里可能出现重复行（写完还没确认就崩溃），按 ``message_id`` 或整行去重
即可；重复远比丢失便宜。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import queue
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from pydantic import ValidationError

from agent_base.core.config import LogQueueSettings, Settings
from agent_base.extensions.amqp import (
    CLOSE_TIMEOUT_SECONDS,
    AioPikaRunner,
    close_quietly,
    connect,
)
from agent_base.extensions.logqueue import (
    CONNECT_TIMEOUT_SECONDS,
    LogQueueError,
    declare_topology,
    endpoint,
    import_aio_pika,
)

# 每轮等首条消息的上限（秒）：到期返回空批，循环回去再看连接是否还活着。
FETCH_TIMEOUT_SECONDS = 2.0
# 写盘失败后重投的重试间隔（秒）。
RETRY_DELAY_SECONDS = 1.0
# 单条消息写盘失败的最大重投次数（WP3 条目 58）：超过后丢弃并告警，
# 避免磁盘满时无限 requeue 死循环。
MAX_WRITE_FAILURES = 5
# 断线重连的退避上限（秒）：1、2、4… 封顶。
RECONNECT_MAX_SECONDS = 30.0


class Message(NamedTuple):
    """一条待处理的投递：``delivery_tag`` 用于确认 / 重投，``body`` 是原样的一行。

    ``message_id`` 是跨重投稳定的消息身份（优先取 broker 的 message_id，
    缺席时用 body 哈希），用于累计写盘失败次数。
    """

    delivery_tag: int
    body: str
    message_id: str = ""


class MessageSource(Protocol):
    """消费端的阻塞式接口；实现在调用线程里等待。"""

    def open(self) -> None: ...

    def fetch(self, timeout: float) -> list[Message]: ...

    def ack(self, messages: Sequence[Message]) -> None: ...

    def nack(self, messages: Sequence[Message]) -> None: ...

    def close(self) -> None: ...


class LogSink(Protocol):
    """落盘接口：一批要么全部写成功，要么抛异常。"""

    def write(self, lines: Sequence[str]) -> None: ...


class RabbitMqSource:
    """``MessageSource`` 的 aio-pika 适配器（同步外观 + 专属事件循环线程）。

    消费循环在调用线程里（``fetch`` 阻塞等待本地队列）；aio-pika 连接绑定
    在 ``AioPikaRunner`` 的专属事件循环线程上，投递回调只把消息放进本地
    队列，不做任何阻塞操作。
    """

    def __init__(self, settings: LogQueueSettings, *, batch_size: int = 100) -> None:
        self._settings = settings
        self._batch_size = batch_size
        self._runner: AioPikaRunner | None = None
        self._conn: Any = None
        self._channel: Any = None
        self._deliveries: queue.Queue[Message] = queue.Queue()
        self._messages: dict[int, Any] = {}

    def open(self) -> None:
        """建连 → 声明与发布端相同的拓扑 → 设 prefetch → 开始消费；任一步失败都抛。"""
        # 重连前先关掉旧连接并丢弃旧信道的本地投递队列：delivery_tag 是信道
        # 作用域的，旧消息若留到新信道上确认会误确认别的消息。
        self.close()
        runner = AioPikaRunner("log-consumer-amqp")
        try:
            conn, channel = runner.run(self._open_async(), timeout=CONNECT_TIMEOUT_SECONDS + 1.0)
        except Exception:
            runner.close()
            raise
        self._runner, self._conn, self._channel = runner, conn, channel

    async def _open_async(self) -> tuple[Any, Any]:
        import_aio_pika()
        connection = await connect(
            self._settings.url.get_secret_value(),
            password=self._settings.password.get_secret_value(),
            vhost=self._settings.vhost,
        )
        channel: Any = None
        try:
            channel = await connection.channel(publisher_confirms=False)
            _exchange, queue = await declare_topology(channel, self._settings)
            # prefetch = 批大小：最多先取一批未确认的消息，写盘失败重投时
            # 不会压太多；也让空闲的消费者不多占消息。
            await channel.set_qos(prefetch_count=self._batch_size)
            await queue.consume(self._on_message)
        except BaseException:
            # 半开的连接不能留（含取消）。
            await close_quietly(channel)
            await close_quietly(connection)
            raise
        return connection, channel

    async def _on_message(self, incoming: Any) -> None:
        # 在 aio-pika 的事件循环线程上执行：只入队。解码永不失败（坏字节替换）。
        body = incoming.body
        message_id = str(getattr(incoming, "message_id", "") or "")
        if not message_id:
            message_id = hashlib.sha256(body).hexdigest()
        delivery_tag = int(getattr(incoming, "delivery_tag", 0) or 0)
        self._messages[delivery_tag] = incoming
        self._deliveries.put(
            Message(
                delivery_tag,
                body.decode("utf-8", errors="replace"),
                message_id,
            )
        )

    def fetch(self, timeout: float) -> list[Message]:
        """取一批：先等首条（至多 ``timeout``），再凑到批大小或 ``timeout`` 用尽。

        一条都没等到时顺带确认连接是否还活着——断了就抛，交给消费循环重连，
        而不是对着一条死连接永远空转。
        """
        deadline = time.monotonic() + timeout
        try:
            first = self._deliveries.get(timeout=timeout)
        except queue.Empty:
            if self._conn is None or bool(getattr(self._conn, "is_closed", True)):
                raise ConnectionError("log-consumer: connection to broker is closed") from None
            return []
        batch = [first]
        while len(batch) < self._batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(self._deliveries.get(timeout=remaining))
            except queue.Empty:
                break
        return batch

    def ack(self, messages: Sequence[Message]) -> None:
        self._require_channel()
        self._require_runner().run(self._ack_async(messages))

    async def _ack_async(self, messages: Sequence[Message]) -> None:
        for message in messages:
            incoming = self._messages.pop(message.delivery_tag, None)
            if incoming is not None:
                await incoming.ack()

    def nack(self, messages: Sequence[Message]) -> None:
        """整批重投（``requeue=True``）：只有写盘失败才走这里。"""
        self._require_channel()
        self._require_runner().run(self._nack_async(messages))

    async def _nack_async(self, messages: Sequence[Message]) -> None:
        for message in messages:
            incoming = self._messages.pop(message.delivery_tag, None)
            if incoming is not None:
                await incoming.nack(requeue=True)

    def close(self) -> None:
        """幂等，不抛。未确认的消息随信道关闭由 broker 重投。"""
        runner, channel, connection = self._runner, self._channel, self._conn
        self._runner = self._channel = self._conn = None
        self._messages.clear()
        while True:
            try:
                self._deliveries.get_nowait()
            except queue.Empty:
                break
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

    def _require_channel(self) -> Any:
        if self._channel is None:
            raise LogQueueError("log-consumer: source is not open")
        return self._channel

    def _require_runner(self) -> AioPikaRunner:
        if self._runner is None:
            raise LogQueueError("log-consumer: source is not open")
        return self._runner


class JsonlSink:
    """按本地日期追加写 ``<out>/agent-base-YYYYMMDD.jsonl``（UTF-8），写完 flush。"""

    def __init__(self, out_dir: str | Path, *, retention_days: int = 0) -> None:
        self._dir = Path(out_dir)
        self._retention_days = max(0, int(retention_days))
        self._last_cleanup_day: str | None = None

    @property
    def directory(self) -> Path:
        return self._dir

    def path_for(self, day: datetime | None = None) -> Path:
        """某个日期对应的文件路径（缺省今天）。"""
        return self._dir / f"agent-base-{(day or datetime.now()):%Y%m%d}.jsonl"

    def cleanup(self, now: datetime | None = None) -> int:
        """删除超过保留天数的日志文件（WP3 条目 73）；返回删除数。"""
        if self._retention_days <= 0:
            return 0
        today = (now or datetime.now()).date()
        cutoff = today - timedelta(days=self._retention_days)
        removed = 0
        for path in self._dir.glob("agent-base-*.jsonl"):
            stem = path.stem
            date_text = stem.removeprefix("agent-base-")
            try:
                file_day = datetime.strptime(date_text, "%Y%m%d").date()
            except ValueError:
                continue
            if file_day < cutoff:
                with contextlib.suppress(OSError):
                    path.unlink()
                    removed += 1
        return removed

    def write(self, lines: Sequence[str]) -> None:
        # errors="backslashreplace"：落盘不因个别字符失败——内容问题重投多少次
        # 都是一样的结果，不能让它变成消费程序的死循环。
        today = f"{datetime.now():%Y%m%d}"
        if self._retention_days > 0 and self._last_cleanup_day != today:
            self.cleanup()
            self._last_cleanup_day = today
        with open(
            self.path_for(), "a", encoding="utf-8", errors="backslashreplace", newline="\n"
        ) as handle:
            for line in lines:
                handle.write(line.rstrip("\n") + "\n")
            handle.flush()


def format_line(line: str) -> str:
    """终端行：``时间 级别 [request_id] logger: 消息``；解析不了就打印原文。"""
    try:
        payload = json.loads(line)
        return (
            f"{payload['ts']} {payload['level']} [{payload['request_id']}] "
            f"{payload['logger']}: {payload['message']}"
        )
    except (ValueError, KeyError, TypeError):
        return line


class LogConsumer:
    """消费循环：取一批 → 写盘 → 确认。来源与落盘都经协议注入（测试用替身）。"""

    def __init__(
        self,
        source: MessageSource,
        sink: LogSink,
        *,
        batch_size: int = 100,
        print_line: Callable[[str], None] | None = print,
        fetch_timeout: float = FETCH_TIMEOUT_SECONDS,
        retry_delay: float = RETRY_DELAY_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        max_write_failures: int = MAX_WRITE_FAILURES,
    ) -> None:
        self._source = source
        self._sink = sink
        self._batch_size = batch_size
        self._print_line = print_line
        self._fetch_timeout = fetch_timeout
        self._retry_delay = retry_delay
        self._sleep = sleep
        self._max_write_failures = max(1, int(max_write_failures))
        self._write_failures: dict[str, int] = {}

    @staticmethod
    def _message_key(message: Message) -> str:
        if message.message_id:
            return message.message_id
        return hashlib.sha256(message.body.encode("utf-8", errors="replace")).hexdigest()

    def run(self, once: int | None = None) -> int:
        """消费循环，返回已确认的条数；``once`` 给定时处理满 N 条即返回。

        持续模式下，首连、取消息、确认、以及重连本身，任一环节失败都退避后
        重来（1、2、4… 秒，封顶 30 秒）——broker 停机期间消费程序**不退出**，
        恢复后自动续上。``--once`` 是有界运行：出错直接抛。
        ``KeyboardInterrupt`` 原样抛出（由入口转成正常退出）——已写入的那批
        在 ``_handle`` 里确认完毕，未确认的随连接关闭由 broker 重投。
        """
        processed = 0
        backoff = 1.0
        opened = False
        while True:
            try:
                if not opened:
                    self._source.open()
                    opened = True
                if once is not None and processed >= once:
                    return processed
                messages = self._source.fetch(self._fetch_timeout)
                backoff = 1.0  # 取到一轮（哪怕为空）即证明连接活着：退避归位
                if not messages:
                    continue
                limit = len(messages) if once is None else min(once - processed, len(messages))
                outcome = self._handle(messages[:limit])
                if outcome in ("acked", "dropped"):
                    processed += limit
                else:
                    self._sleep(self._retry_delay)
            except LogQueueError:
                # 配置类错误（缺 aio-pika 等）：重试没有意义，任何模式下都直接抛给入口。
                raise
            except Exception as exc:
                if once is not None:
                    raise
                # 只报异常类型——异常文本可能带连接细节。
                state = "cannot connect" if not opened else "connection lost"
                print(
                    f"log-consumer: {state} ({type(exc).__name__}); retrying in {backoff:.0f}s",
                    file=sys.stderr,
                )
                self._sleep(backoff)
                backoff = min(backoff * 2, RECONNECT_MAX_SECONDS)
                self.close()
                opened = False

    def _handle(self, messages: Sequence[Message]) -> str:
        """一批的完整处理；返回 ``"acked"`` / ``"requeued"`` / ``"dropped"``。"""
        lines = [message.body for message in messages]
        try:
            self._sink.write(lines)
        except OSError as exc:
            # 只有写盘失败才重新投递；单条消息连续失败超过上限后丢弃并告警
            # （WP3 条目 58：磁盘满时避免无限 requeue 死循环）。
            for message in messages:
                key = self._message_key(message)
                self._write_failures[key] = self._write_failures.get(key, 0) + 1
            exhausted = [
                message
                for message in messages
                if self._write_failures[self._message_key(message)] >= self._max_write_failures
            ]
            exhausted_keys = {self._message_key(message) for message in exhausted}
            retry = [
                message for message in messages if self._message_key(message) not in exhausted_keys
            ]
            if exhausted:
                self._source.ack(exhausted)
                for message in exhausted:
                    self._write_failures.pop(self._message_key(message), None)
                print(
                    f"log-consumer: write failed ({exc}); dropped {len(exhausted)} "
                    f"message(s) after {self._max_write_failures} attempts",
                    file=sys.stderr,
                )
            if retry:
                self._source.nack(retry)
                print(
                    f"log-consumer: write failed ({exc}); requeued {len(retry)} message(s)",
                    file=sys.stderr,
                )
                return "requeued"
            return "dropped"
        for message in messages:
            self._write_failures.pop(self._message_key(message), None)
        try:
            self._source.ack(messages)
        except KeyboardInterrupt:
            # Ctrl+C 落在"写完"与"确认"之间：已写入的这批必须确认掉再退出，
            # 否则重启后重复落盘。补发一次确认，再把中断抛出去。
            with contextlib.suppress(Exception):
                self._source.ack(messages)
            raise
        if self._print_line is not None:
            for line in lines:
                self._print_line(format_line(line))
        return "acked"

    def close(self) -> None:
        """关闭来源；幂等，不抛。"""
        with contextlib.suppress(Exception):
            self._source.close()


def _reconfigure_stdout() -> None:
    """把 stdout 切到 UTF-8：Windows 控制台默认不是 UTF-8，日志里有中文时 ``print`` 会抛。"""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    with contextlib.suppress(Exception):
        reconfigure(encoding="utf-8", errors="replace")


def _load_settings() -> LogQueueSettings:
    """读与服务共用的配置（``.env`` / 环境变量）里的日志外送队列节。"""
    return Settings().log_queue


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-base-log-consumer",
        description="Consume agent-base log records from RabbitMQ into JSONL files.",
    )
    parser.add_argument(
        "--out", default="./logs", help="directory for agent-base-YYYYMMDD.jsonl (default ./logs)"
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=100,
        help="messages per batch; also the prefetch count (default 100)",
    )
    parser.add_argument(
        "--once",
        type=_positive_int,
        default=None,
        metavar="N",
        help="exit after processing N messages",
    )
    parser.add_argument(
        "--max-write-failures",
        type=_positive_int,
        default=MAX_WRITE_FAILURES,
        metavar="N",
        help=f"drop a message after N write failures (default {MAX_WRITE_FAILURES})",
    )
    parser.add_argument("--quiet", action="store_true", help="do not print each line")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令入口；返回进程退出码（0 正常，2 配置错误，1 运行失败）。"""
    args = build_parser().parse_args(argv)
    _reconfigure_stdout()
    try:
        settings = _load_settings()
    except ValidationError as exc:
        first: dict[str, Any] = dict(exc.errors()[0]) if exc.errors() else {}
        print(
            f"configuration error: {first.get('loc', ())} -> {first.get('msg', exc)}",
            file=sys.stderr,
        )
        return 2
    out_dir = Path(args.out)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create output directory {out_dir}: {exc}", file=sys.stderr)
        return 2
    # --once N 时不必预取整批：批大小收到 N 以内（多取的不会被确认，断开后由 broker 重投）。
    batch_size = args.batch_size if args.once is None else min(args.batch_size, args.once)
    sink = JsonlSink(out_dir, retention_days=settings.retention_days)
    sink.cleanup()
    consumer = LogConsumer(
        RabbitMqSource(settings, batch_size=batch_size),
        sink,
        batch_size=batch_size,
        print_line=None if args.quiet else print,
        max_write_failures=args.max_write_failures,
    )
    try:
        consumer.run(once=args.once)
    except LogQueueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        # 只报类型与 host:port——异常文本可能带连接细节，URL 里有凭据。
        print(
            f"error: log consumer stopped ({type(exc).__name__}); "
            f"is RabbitMQ reachable at {endpoint(settings)}? "
            f"set LOG_QUEUE_URL to change the target",
            file=sys.stderr,
        )
        return 1
    finally:
        consumer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
