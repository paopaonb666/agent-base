"""日志外送队列消费程序的测试（ADR-015）。

全部用手写替身（``FakeMessageSource`` / ``MemorySink``）或假 aio_pika 模块
（``FakeAioPika`` + 内存 broker），不连真实 RabbitMQ；真连语义走 integration
标记（见 ``test_logqueue_integration.py``）。
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from agent_base.core.config import LogQueueSettings
from agent_base.entrypoints import logconsumer
from agent_base.entrypoints.logconsumer import (
    JsonlSink,
    LogConsumer,
    LogQueueError,
    Message,
    RabbitMqSource,
    format_line,
    main,
)
from agent_base.extensions.logqueue import RabbitMqPublisher
from fakes import (
    FakeAioPika,
    FakeAioPikaChannel,
    FakeAioPikaConnection,
    FakeAmqpBroker,
    FakeMessageSource,
    MemorySink,
)

_TS = "2026-12-21T10:32:01+0800"


def _msg(tag: int) -> Message:
    return Message(
        tag,
        json.dumps(
            {
                "ts": _TS,
                "level": "INFO",
                "logger": "agent_base.x",
                "request_id": f"rid-{tag}",
                "message": f"m{tag}",
            },
            ensure_ascii=False,
        ),
    )


def _bodies(*tags: int) -> list[str]:
    return [_msg(tag).body for tag in tags]


def _lines(*tags: int) -> list[str]:
    """终端行：时间 级别 [request_id] logger: 消息。"""
    return [f"{_TS} INFO [rid-{tag}] agent_base.x: m{tag}" for tag in tags]


def _raising(exc: BaseException) -> Any:
    def _fn(*args: Any) -> Any:
        raise exc

    return _fn


# ── 7.5 消费循环 ─────────────────────────────────────────────────────────


def test_consumer_writes_in_order_and_acks_per_batch() -> None:
    """按顺序写入并确认：一批写盘成功后整批 ack，再处理下一批。"""
    source = FakeMessageSource([[_msg(1), _msg(2)], [_msg(3)]])
    sink = MemorySink()
    printed: list[str] = []
    consumer = LogConsumer(source, sink, print_line=printed.append)
    assert consumer.run(once=3) == 3
    assert sink.lines == _bodies(1, 2, 3)
    assert source.acked == [1, 2, 3]
    assert source.nacked == []
    assert printed == _lines(1, 2, 3)


def test_consumer_requeues_whole_batch_when_write_fails() -> None:
    """sink 抛 OSError：整批 nack 重投、文件未追加、不确认、不打印。"""
    sink = MemorySink()
    sink.error = OSError("disk full")
    source = FakeMessageSource([])
    printed: list[str] = []
    consumer = LogConsumer(source, sink, print_line=printed.append)
    assert consumer._handle([_msg(1), _msg(2)]) == "requeued"
    assert source.nacked == [1, 2]
    assert source.acked == []
    assert sink.lines == []
    assert printed == []


def test_consumer_retries_requeued_batch_after_write_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """写盘失败后睡 1 秒再取：重投的同一批恢复后照常落盘并确认。"""
    sink = JsonlSink(tmp_path)
    source = FakeMessageSource([[_msg(1), _msg(2)], [_msg(1), _msg(2)]])
    attempts: list[int] = []
    sleeps: list[float] = []

    def flaky(lines: Any) -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("disk full")
        JsonlSink.write(sink, lines)

    sink.write = flaky
    consumer = LogConsumer(source, sink, print_line=None, retry_delay=1.0, sleep=sleeps.append)
    assert consumer.run(once=2) == 2
    assert sleeps == [1.0]
    assert source.nacked == [1, 2]
    assert source.acked == [1, 2]
    written = sink.path_for().read_text(encoding="utf-8")
    assert written == "".join(line + "\n" for line in _bodies(1, 2))
    assert "write failed (disk full); requeued 2 message(s)" in capsys.readouterr().err


def test_consumer_writes_non_json_as_is_and_acks() -> None:
    """内容不是合法 JSON：原样写入并确认——内容问题重投多少次都是错的。"""
    source = FakeMessageSource([[Message(7, "not json at all")], [Message(8, "[1, 2]")]])
    sink = MemorySink()
    printed: list[str] = []
    assert LogConsumer(source, sink, print_line=printed.append).run(once=2) == 2
    assert sink.lines == ["not json at all", "[1, 2]"]
    assert source.acked == [7, 8]
    assert printed == ["not json at all", "[1, 2]"]


def test_format_line() -> None:
    assert format_line(_msg(4).body) == f"{_TS} INFO [rid-4] agent_base.x: m4"
    assert format_line("{broken") == "{broken"
    assert format_line("42") == "42"
    assert format_line('{"ts":"t","level":"L","request_id":"r","logger":"l","message":"m"}') == (
        "t L [r] l: m"
    )


def test_consumer_ctrl_c_while_idle_acks_written_batch() -> None:
    """Ctrl+C：不再取新消息，已写入的那批已被确认，中断原样抛给入口。"""
    source = FakeMessageSource([[_msg(1), _msg(2)]])
    real_fetch = source.fetch

    def fetch(timeout: float) -> list[Message]:
        if source.acked:  # 第一批处理完、等下一批时按下 Ctrl+C
            raise KeyboardInterrupt
        return real_fetch(timeout)

    source.fetch = fetch
    sink = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, sink, print_line=None).run()
    assert sink.lines == _bodies(1, 2)
    assert source.acked == [1, 2]


def test_consumer_ctrl_c_between_write_and_ack_still_acks() -> None:
    """Ctrl+C 恰好落在"写完"与"确认"之间：确认补发成功后才把中断抛出去。"""
    source = FakeMessageSource([[_msg(1)]])
    calls: list[int] = []

    def ack(messages: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        FakeMessageSource.ack(source, messages)

    source.ack = ack
    sink = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, sink, print_line=None)._handle([_msg(1)])
    assert calls == [1, 1]
    assert source.acked == [1]


def test_consumer_continuous_mode_reconnects_after_connection_loss(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """持续模式：断线 → 退避 → 关闭 → 重连，已确认的条数不丢；成功一轮后退避归位。"""
    source = FakeMessageSource([[_msg(1)], [_msg(2)], [_msg(3)]])
    real_fetch, real_open = source.fetch, source.open
    opens: list[int] = []
    sleeps: list[float] = []
    step = {"n": 0}

    def open() -> None:
        opens.append(1)
        real_open()

    def fetch(timeout: float) -> list[Message]:
        step["n"] += 1
        if step["n"] in (2, 4):
            raise ConnectionError("connection reset by peer")
        if step["n"] == 6:
            raise KeyboardInterrupt
        return real_fetch(timeout)

    source.open = open
    source.fetch = fetch
    sink = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, sink, print_line=None, sleep=sleeps.append).run()
    assert sink.lines == _bodies(1, 2, 3)
    assert opens == [1, 1, 1]
    assert source.closed is False
    assert sleeps == [1.0, 1.0]
    err = capsys.readouterr().err
    assert err.count("connection lost (ConnectionError); retrying in 1s") == 2


def test_consumer_backoff_caps_at_30_seconds() -> None:
    """连续断线：退避 1、2、4… 秒，封顶 30 秒。"""
    source = FakeMessageSource([])
    source.open = lambda: None
    calls = {"n": 0}

    def fetch(timeout: float) -> list[Message]:
        calls["n"] += 1
        if calls["n"] <= 6:
            raise ConnectionError("down")
        raise KeyboardInterrupt

    source.fetch = fetch
    sleeps: list[float] = []
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, MemorySink(), print_line=None, sleep=sleeps.append).run()
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]


class _FlakySource(FakeMessageSource):
    """``open()`` 会失败的来源：模拟 broker 还没起来 / 正在停。"""

    def __init__(self, batches: Any, *, open_failures: int = 0) -> None:
        super().__init__(batches)
        self.open_calls = 0
        self._open_failures = open_failures

    def fail_opens(self, count: int) -> None:
        self._open_failures += count

    def open(self) -> None:
        self.open_calls += 1
        if self._open_failures > 0:
            self._open_failures -= 1
            raise ConnectionError("fake broker: not up yet")
        FakeMessageSource.open(self)


def test_consumer_continuous_mode_survives_broker_not_up_yet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """启动时 broker 不在：持续模式退避重试首连（1、2、4 秒），不退出，起来后接着消化。"""
    source = _FlakySource([[_msg(1)], [_msg(2)]], open_failures=3)
    real_fetch = source.fetch

    def fetch(timeout: float) -> list[Message]:
        if source.acked == [1, 2]:
            raise KeyboardInterrupt  # 结束持续模式
        return real_fetch(timeout)

    source.fetch = fetch
    sink = MemorySink()
    sleeps: list[float] = []
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, sink, print_line=None, sleep=sleeps.append).run()
    assert source.open_calls == 4
    assert sleeps == [1.0, 2.0, 4.0]
    assert sink.lines == _bodies(1, 2)
    err = capsys.readouterr().err
    assert err.count("cannot connect (ConnectionError); retrying in") == 3
    assert "reconnecting in 1s" not in err


def test_consumer_continuous_mode_survives_failed_reconnect(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """回归锁（验收步骤 5 实测）：断线后退避去重连，那一刻 broker 仍在停——重连的
    open() 自己会失败。此前这个异常从 except 分支里冲出 run()，消费程序直接退出。"""
    source = _FlakySource([[_msg(1)], [_msg(2)]])
    real_fetch = source.fetch
    dropped = {"done": False}

    def fetch(timeout: float) -> list[Message]:
        if source.acked == [1, 2]:
            raise KeyboardInterrupt
        if source.acked == [1] and not dropped["done"]:  # 只断这一次
            dropped["done"] = True
            source.fail_opens(1)  # 接下来那次重连注定失败
            raise ConnectionError("broker stopped")
        return real_fetch(timeout)

    source.fetch = fetch
    sink = MemorySink()
    sleeps: list[float] = []
    with pytest.raises(KeyboardInterrupt):
        LogConsumer(source, sink, print_line=None, sleep=sleeps.append).run()
    assert source.open_calls == 3  # 首连 + 失败的重连 + 成功的重连
    assert sleeps == [1.0, 2.0]
    assert sink.lines == _bodies(1, 2)
    err = capsys.readouterr().err
    assert "connection lost (ConnectionError); retrying in 1s" in err
    assert "cannot connect (ConnectionError); retrying in 2s" in err
    assert "stopped" not in err  # 没有走"消费程序退出"的路径


def test_consumer_once_mode_fails_fast_when_broker_not_up() -> None:
    """--once 是有界运行：首连失败直接抛，不重试。"""
    source = _FlakySource([], open_failures=1)
    with pytest.raises(ConnectionError, match="not up yet"):
        LogConsumer(source, MemorySink(), print_line=None, sleep=lambda _d: None).run(once=1)
    assert source.open_calls == 1


def test_consumer_continuous_mode_does_not_retry_configuration_errors() -> None:
    """缺 aio-pika 这类配置错误：持续模式也不重试，原样抛给入口。

    回归锁：首连被纳入重试循环之后，配置错误一度被当成"连不上"无限重试。
    """
    source = FakeMessageSource([])
    source.open = _raising(LogQueueError("未安装 [logqueue] extras"))
    sleeps: list[float] = []
    with pytest.raises(LogQueueError, match="logqueue"):
        LogConsumer(source, MemorySink(), print_line=None, sleep=sleeps.append).run()
    assert sleeps == []
    assert source.fetch_calls == 0


def test_consumer_once_mode_propagates_errors() -> None:
    """--once 是有界运行：出错直接抛，不在后台无限重连。"""
    source = FakeMessageSource([])
    source.fetch = _raising(ConnectionError("down"))
    with pytest.raises(ConnectionError):
        LogConsumer(source, MemorySink(), print_line=None, sleep=lambda _d: None).run(once=5)


def test_consumer_close_is_idempotent() -> None:
    source = FakeMessageSource([])
    consumer = LogConsumer(source, MemorySink(), print_line=None)
    consumer.close()
    consumer.close()
    assert source.closed is True


# ── JsonlSink ────────────────────────────────────────────────────────────


def test_jsonl_sink_appends_by_local_date(tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path)
    assert sink.directory == tmp_path
    assert sink.path_for().name == f"agent-base-{datetime.now():%Y%m%d}.jsonl"
    sink.write(["a\n", "b"])
    sink.write(["c"])
    assert sink.path_for().read_text(encoding="utf-8") == "a\nb\nc\n"


def test_jsonl_sink_never_fails_on_encoding(tmp_path: Path) -> None:
    """落盘不因个别字符失败：孤立代理字符被转义，而不是让这一批无限重投。"""
    sink = JsonlSink(tmp_path)
    sink.write(["lone\ud800surrogate", "中文 OK"])
    assert sink.path_for().read_text(encoding="utf-8") == "lone\\ud800surrogate\n中文 OK\n"


# ── RabbitMqSource：aio-pika 适配器（假 aio_pika 模块，不碰网络） ───────────────────


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAmqpBroker]:
    fake_broker = FakeAmqpBroker()
    monkeypatch.setitem(sys.modules, "aio_pika", FakeAioPika(fake_broker))
    yield fake_broker


def _open_source(broker: FakeAmqpBroker) -> tuple[RabbitMqSource, FakeAioPikaConnection]:
    source = RabbitMqSource(LogQueueSettings(), batch_size=3)
    source.open()
    return source, broker.connections[-1]


def test_source_declares_same_topology_and_sets_prefetch(broker: FakeAmqpBroker) -> None:
    """消费端声明与发布端相同的拓扑（谁先启动都能自举），prefetch = 批大小。"""
    source, connection = _open_source(broker)
    [channel] = connection.channels
    assert channel.declared_exchanges == [("agent-base.logs", "direct", {"durable": True})]
    assert channel.declared_queues == [("agent-base.logs.app", {"durable": True})]
    assert channel.declared_binds == [("agent-base.logs.app", "agent-base.logs", "app")]
    assert broker.prefetch == 3
    assert "agent-base.logs.app" in channel.consumers.values()
    source.close()
    assert connection.closed is True


def test_source_fetch_batches_published_messages(broker: FakeAmqpBroker) -> None:
    source, _ = _open_source(broker)
    assert source.fetch(timeout=0.01) == []  # 空闲：到期返回空批
    publisher = RabbitMqPublisher(LogQueueSettings())
    publisher.connect()
    publisher.publish(["a", "b", "c", "d", "e"])
    first = source.fetch(timeout=1.0)
    second = source.fetch(timeout=1.0)
    assert [m.body for m in first] == ["a", "b", "c"]
    assert [m.body for m in second] == ["d", "e"]
    tags = [m.delivery_tag for m in first + second]
    assert tags == sorted(tags) and len(set(tags)) == 5
    source.ack(first)
    source.nack(second)
    assert len(broker.acked) == 3
    assert broker.nacked == [(m.delivery_tag, True) for m in second]


def test_source_fetch_raises_when_connection_dropped(broker: FakeAmqpBroker) -> None:
    """空闲期发现连接已断就抛：交给消费循环重连，而不是对着死连接永远空转。"""
    source, connection = _open_source(broker)
    connection.close()
    with pytest.raises(ConnectionError, match="closed"):
        source.fetch(timeout=0.01)


def test_source_requires_open_channel(broker: FakeAmqpBroker) -> None:
    source = RabbitMqSource(LogQueueSettings(), batch_size=3)
    with pytest.raises(LogQueueError, match="not open"):
        source.ack([Message(1, "x")])
    with pytest.raises(LogQueueError, match="not open"):
        source.nack([Message(1, "x")])


@pytest.mark.parametrize("switch", ["channel_error", "declare_error"])
def test_source_open_failure_releases_connection(broker: FakeAmqpBroker, switch: str) -> None:
    setattr(broker, switch, ConnectionError(f"fake broker: {switch}"))
    with pytest.raises(ConnectionError, match=switch):
        RabbitMqSource(LogQueueSettings()).open()
    assert all(connection.closed for connection in broker.connections)


async def test_source_open_cancellation_closes_partial_connection(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """建连阶段被取消（如探活超时）：半开连接必须关闭。"""
    started = asyncio.Event()

    async def slow_declare(self: Any, *args: Any, **kwargs: Any) -> Any:
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(FakeAioPikaChannel, "declare_exchange", slow_declare)
    source = RabbitMqSource(LogQueueSettings())
    task = asyncio.create_task(source._open_async())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(connection.closed for connection in broker.connections)


def test_source_reopen_closes_previous_connection(broker: FakeAmqpBroker) -> None:
    source, first_connection = _open_source(broker)
    source.open()
    assert first_connection.closed is True
    assert len(broker.connections) == 2


def test_source_close_discards_stale_deliveries(broker: FakeAmqpBroker) -> None:
    """关闭/重连时丢弃旧信道已投递但未处理的本地队列（旧 delivery_tag 在新信道无效）。"""
    source = RabbitMqSource(LogQueueSettings(), batch_size=1)
    source.open()
    publisher = RabbitMqPublisher(LogQueueSettings())
    publisher.connect()
    publisher.publish(["a", "b"])
    first = source.fetch(timeout=1.0)
    assert [m.body for m in first] == ["a"]
    assert source._deliveries.qsize() == 1
    source.close()
    assert source._deliveries.empty()
    source.open()
    assert source.fetch(timeout=0.01) == []


def test_source_replays_backlog_on_open(broker: FakeAmqpBroker) -> None:
    """消费程序后启动：队列里积压的消息在 open() 后被取回。"""
    broker.backlog["agent-base.logs.app"] = [("old-1", None, "app"), ("old-2", None, "app")]
    source, _ = _open_source(broker)
    assert [m.body for m in source.fetch(timeout=1.0)] == ["old-1", "old-2"]


# ── 命令入口 ──────────────────────────────────────────────────────────────


@contextmanager
def _fake_cli(monkeypatch: pytest.MonkeyPatch, **settings: Any) -> Iterator[FakeAmqpBroker]:
    """把 aio_pika 与配置来源都换成替身；积压消息由用例直接塞进 broker。"""
    fake_broker = FakeAmqpBroker()
    monkeypatch.setitem(sys.modules, "aio_pika", FakeAioPika(fake_broker))
    monkeypatch.setattr(
        logconsumer, "_load_settings", lambda: LogQueueSettings(enabled=False, **settings)
    )
    yield fake_broker


def _backlog(fake_broker: FakeAmqpBroker, *tags: int) -> list[str]:
    bodies = _bodies(*tags)
    fake_broker.backlog["agent-base.logs.app"] = [(body, None, "app") for body in bodies]
    return bodies


def test_main_once_processes_two_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--once 2：处理满两条后退出码 0；第三条留在手里不确认（断开后由 broker 重投）。"""
    with _fake_cli(monkeypatch) as fake_broker:
        bodies = _backlog(fake_broker, 1, 2, 3)
        assert main(["--out", str(tmp_path), "--once", "2"]) == 0
        assert len(fake_broker.acked) == 2
        assert fake_broker.prefetch == 2  # 批大小收到 N 以内
        assert all(connection.closed for connection in fake_broker.connections)
    written = JsonlSink(tmp_path).path_for().read_text(encoding="utf-8").splitlines()
    assert written == bodies[:2]
    assert capsys.readouterr().out.splitlines() == _lines(1, 2)


def test_main_quiet_writes_without_printing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with _fake_cli(monkeypatch) as fake_broker:
        _backlog(fake_broker, 1)
        assert main(["--out", str(tmp_path), "--once", "1", "--quiet"]) == 0
    assert JsonlSink(tmp_path).path_for().read_text(encoding="utf-8") == _msg(1).body + "\n"
    assert capsys.readouterr().out == ""


def test_main_defaults_batch_size_100(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """不带 --once：批大小取默认 100（同时作为 prefetch），--out 默认 ./logs。"""
    seen: dict[str, Any] = {}

    class Source:
        def __init__(self, settings: LogQueueSettings, *, batch_size: int) -> None:
            seen["batch_size"] = batch_size

        def open(self) -> None:
            pass

        def fetch(self, timeout: float) -> list[Message]:
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    monkeypatch.setattr(logconsumer, "RabbitMqSource", Source)
    with _fake_cli(monkeypatch):
        assert main(["--out", str(tmp_path)]) == 0
    assert seen == {"batch_size": 100}
    defaults = logconsumer.build_parser().parse_args([])
    assert (defaults.out, defaults.quiet, defaults.once) == ("./logs", False, None)


def test_main_returns_zero_on_ctrl_c(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch(self: RabbitMqSource, timeout: float) -> list[Message]:
        raise KeyboardInterrupt

    with _fake_cli(monkeypatch):
        monkeypatch.setattr(RabbitMqSource, "open", lambda self: None)
        monkeypatch.setattr(RabbitMqSource, "fetch", fetch)
        assert main(["--out", str(tmp_path)]) == 0


def test_main_missing_aio_pika_is_a_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "aio_pika", None)
    monkeypatch.setattr(logconsumer, "_load_settings", lambda: LogQueueSettings())
    assert main(["--out", str(tmp_path)]) == 2
    assert "[logqueue]" in capsys.readouterr().err


def test_main_unreachable_broker_fails_without_leaking_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """有界运行（--once）连不上 broker：退出码 1，报错只写 host:port 与异常类型。"""
    with _fake_cli(
        monkeypatch, url="amqp://agentbase:top-secret@127.0.0.1:5672/%2F"
    ) as fake_broker:
        fake_broker.connect_error = ConnectionError("fake broker: connection refused")
        assert main(["--out", str(tmp_path), "--once", "1"]) == 1
    err = capsys.readouterr().err
    assert "127.0.0.1:5672" in err
    assert "ConnectionError" in err
    assert "top-secret" not in err
    assert "agentbase" not in err


def test_main_reports_invalid_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(logconsumer, "_load_settings", lambda: LogQueueSettings(queue="amq.bad"))
    assert main(["--out", str(tmp_path)]) == 2
    assert "configuration error" in capsys.readouterr().err


def test_main_reports_unwritable_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with _fake_cli(monkeypatch):
        blocked = tmp_path / "not-a-dir"
        blocked.write_text("file", encoding="utf-8")
        assert main(["--out", str(blocked / "logs")]) == 2
    assert "cannot create output directory" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--batch-size", "--once"])
def test_main_rejects_non_positive_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    with (
        _fake_cli(monkeypatch),
        pytest.raises(SystemExit) as exc_info,
    ):
        main(["--out", str(tmp_path), flag, "0"])
    assert exc_info.value.code == 2


# ── WP3：写盘失败上限与日志保留清理 ──────────────────────────────────────


def test_jsonl_sink_cleanup_removes_old_files(tmp_path: Path) -> None:
    old = tmp_path / "agent-base-20200101.jsonl"
    keep = tmp_path / "agent-base-20261226.jsonl"
    other = tmp_path / "notes.txt"
    old.write_text("old", encoding="utf-8")
    keep.write_text("keep", encoding="utf-8")
    other.write_text("x", encoding="utf-8")
    sink = JsonlSink(tmp_path, retention_days=30)
    assert sink.cleanup(now=datetime(2026, 12, 27)) == 1
    assert not old.exists()
    assert keep.exists() and other.exists()
    assert JsonlSink(tmp_path, retention_days=0).cleanup(now=datetime(2026, 12, 27)) == 0


def test_consumer_drops_message_after_max_write_failures(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sink = MemorySink()
    sink.error = OSError("disk full")
    source = FakeMessageSource([])
    consumer = LogConsumer(source, sink, print_line=None, max_write_failures=2)
    assert consumer._handle([_msg(1)]) == "requeued"
    assert source.nacked == [1]
    assert source.acked == []
    assert consumer._handle([_msg(1)]) == "dropped"
    assert source.acked == [1]
    assert source.nacked == [1]
    assert "dropped 1 message(s) after 2 attempts" in capsys.readouterr().err


def test_consumer_retry_count_survives_redelivery_with_new_tag() -> None:
    sink = MemorySink()
    sink.error = OSError("disk full")
    source = FakeMessageSource([])
    consumer = LogConsumer(source, sink, print_line=None, max_write_failures=2)
    body = _msg(1).body
    assert consumer._handle([Message(10, body, "stable-id")]) == "requeued"
    assert consumer._handle([Message(11, body, "stable-id")]) == "dropped"
    assert source.acked == [11]
    assert source.nacked == [10]


def test_consumer_run_counts_dropped_as_processed() -> None:
    sink = MemorySink()
    sink.error = OSError("disk full")
    source = FakeMessageSource([[_msg(1)], [_msg(1)]])
    sleeps: list[float] = []
    consumer = LogConsumer(
        source,
        sink,
        print_line=None,
        retry_delay=0.0,
        sleep=sleeps.append,
        max_write_failures=2,
    )
    assert consumer.run(once=1) == 1
    assert source.nacked == [1]
    assert source.acked == [1]
    assert sleeps == [0.0]
