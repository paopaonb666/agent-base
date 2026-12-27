"""日志外送队列（ADR-015）的测试：配置节 + 出站转发器。

转发器测试全部用手写替身（``tests/fakes.py`` 的 ``FakeLogQueuePublisher``），
不连真实 RabbitMQ；真连语义走 integration 标记
（见 ``test_logqueue_integration.py``）。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_base.core.config import LogQueueSettings, Settings, SettingsError, _url_password
from agent_base.extensions import logqueue
from agent_base.extensions.amqp import AioPikaRunner
from agent_base.extensions.logqueue import (
    FIELD_MAX_CHARS,
    LogQueueError,
    LogQueueForwarder,
    LogQueueHandler,
    LogQueuePublisher,
    RabbitMqPublisher,
    ShipFormatter,
    build_log_queue,
    format_ship_record,
)
from agent_base.extensions.observability import JsonFormatter, request_id
from fakes import (
    FakeAioPika,
    FakeAioPikaChannel,
    FakeAioPikaConnection,
    FakeAioPikaExchange,
    FakeAioPikaIncomingMessage,
    FakeAioPikaQueue,
    FakeAmqpBroker,
    FakeLogQueuePublisher,
)

# ── 7.2 配置用例 ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("backend", "kafka", "unknown LOG_QUEUE_BACKEND 'kafka'"),
        (
            "url",
            "redis://127.0.0.1:6379/0",
            "LOG_QUEUE_URL must start with one of ['amqp', 'amqps']://",
        ),
        ("exchange", "amq.topic", "LOG_QUEUE_EXCHANGE must not start with 'amq.'"),
        ("queue", "bad name", "LOG_QUEUE_QUEUE must match"),
        ("queue", "x" * 65, "LOG_QUEUE_QUEUE must match"),
        ("queue_size", 0, "LOG_QUEUE_QUEUE_SIZE must be >= 1"),
        ("batch_size", 0, "LOG_QUEUE_BATCH_SIZE must be >= 1"),
        (
            "flush_interval_seconds",
            float("inf"),
            "LOG_QUEUE_FLUSH_INTERVAL_SECONDS must be finite and > 0",
        ),
        ("drain_timeout_seconds", 0, "LOG_QUEUE_DRAIN_TIMEOUT_SECONDS must be finite and > 0"),
    ],
)
def test_config_rejects_invalid_values(field: str, value: Any, fragment: str) -> None:
    """配置即校验：越界/非法值在启动时抛 ValidationError，提示带环境变量名。"""
    with pytest.raises(ValidationError, match=re.escape(fragment)):
        LogQueueSettings(**{field: value})


def test_config_url_error_reports_scheme_only() -> None:
    """护栏：scheme 报错只写 scheme，不回显 URL（URL 可能内嵌密码）。

    注：pydantic 会在错误文本末尾附 ``input_value=...`` 回显原始输入——那是
    框架行为（``REDIS_URL`` 同样如此），字段类型是 SecretStr 也拦不住
    （pydantic 2.13 实测）；要整体打码需 ``Settings`` 级
    ``hide_input_in_errors``，属跨面改动，见交接文档第 9 节。
    """
    with pytest.raises(ValidationError) as exc_info:
        LogQueueSettings(url="amqp+ssl://user:top-secret@127.0.0.1:5672/%2F")
    msg = str(exc_info.value.errors()[0]["msg"])
    assert "LOG_QUEUE_URL must start with" in msg
    assert "got scheme 'amqp+ssl'" in msg
    assert "top-secret" not in msg


def test_config_url_is_masked_in_repr_and_dump() -> None:
    """URL 与密码是 SecretStr：settings 节的 repr / dump 不出现凭据。"""
    section = LogQueueSettings(url="amqp://user:top-secret@127.0.0.1:5672/%2F")
    assert "top-secret" not in repr(section)
    assert "top-secret" not in str(section.model_dump())
    assert section.url.get_secret_value() == "amqp://user:top-secret@127.0.0.1:5672/%2F"


def test_config_disabled_by_default() -> None:
    assert Settings(_env_file=None).log_queue.enabled is False
    assert Settings(_env_file=None).log_queue.backend == "rabbitmq"


def test_config_env_vars_lift_into_section(monkeypatch: pytest.MonkeyPatch) -> None:
    """LOG_QUEUE_* 平铺环境变量归位到 settings.log_queue.*（前缀表接线）。"""
    monkeypatch.setenv("LOG_QUEUE_ENABLED", "true")
    monkeypatch.setenv("LOG_QUEUE_BATCH_SIZE", "7")
    settings = Settings(_env_file=None)
    assert settings.log_queue.enabled is True
    assert settings.log_queue.batch_size == 7


def test_config_section_kwargs_beat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """按节传参是显式值：环境变量只填充未显式给值的字段（账本 F3 口径）。"""
    monkeypatch.setenv("LOG_QUEUE_BATCH_SIZE", "9")
    settings = Settings(_env_file=None, log_queue=LogQueueSettings(batch_size=5))
    assert settings.log_queue.batch_size == 5
    assert settings.log_queue.flush_interval_seconds == 0.5
    dotted = Settings(_env_file=None, **{"log_queue.batch_size": 3})
    assert dotted.log_queue.batch_size == 3


def _production(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "memory_enabled": False,
        "env": "production",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_config_production_rejects_placeholder_password_from_url() -> None:
    """默认 URL 内嵌的就是占位密码：production 启用即拒绝启动。"""
    settings = _production(log_queue_enabled=True)
    with pytest.raises(SettingsError, match="LOG_QUEUE_PASSWORD must not be the placeholder"):
        settings.ensure_production_ready()


def test_config_production_rejects_placeholder_password_override() -> None:
    """LOG_QUEUE_PASSWORD 覆盖 URL 里的真密码时，按覆盖后的有效密码判定。"""
    settings = _production(
        log_queue_enabled=True,
        log_queue_url="amqp://agentbase:real-one@127.0.0.1:5672/%2F",
        log_queue_password="agentbase",
    )
    with pytest.raises(SettingsError, match="placeholder"):
        settings.ensure_production_ready()


def test_config_production_accepts_real_password() -> None:
    """换成真实密码（改 URL 或用 LOG_QUEUE_PASSWORD 覆盖）即通过。"""
    _production(log_queue_enabled=True, log_queue_password="s3cret-not-placeholder")
    _production(
        log_queue_enabled=True,
        log_queue_url="amqp://agentbase:real-one@127.0.0.1:5672/%2F",
    ).ensure_production_ready()


def test_config_production_placeholder_allowed_when_disabled() -> None:
    """占位密码只在启用时才是问题：默认关闭 + 占位 URL 不得阻塞生产启动。"""
    _production().ensure_production_ready()


def test_config_production_error_does_not_name_the_password() -> None:
    with pytest.raises(SettingsError) as exc_info:
        _production(log_queue_enabled=True).ensure_production_ready()
    assert "agentbase" not in str(exc_info.value)


def test_build_connection_url_applies_vhost_and_password_override() -> None:
    """LOG_QUEUE_VHOST / LOG_QUEUE_PASSWORD 非空时覆盖 URL 内嵌值（多环境隔离）。"""
    url = logqueue.build_connection_url(
        LogQueueSettings(url="amqp://u:p@127.0.0.1:5672/%2F", vhost="prod")
    )
    assert url == "amqp://u:p@127.0.0.1:5672/prod"
    default = logqueue.build_connection_url(LogQueueSettings(url="amqp://u:p@127.0.0.1:5672/%2F"))
    assert default == "amqp://u:p@127.0.0.1:5672/%2F"
    bare = logqueue.build_connection_url(LogQueueSettings(url="amqp://127.0.0.1:5672/%2F"))
    assert bare == "amqp://127.0.0.1:5672/%2F"
    overridden = logqueue.build_connection_url(
        LogQueueSettings(url="amqp://u:p@127.0.0.1:5672/%2F", password="p@ss word", vhost="prod")
    )
    assert overridden == "amqp://u:p%40ss%20word@127.0.0.1:5672/prod"


def test_config_url_password_tolerates_malformed_url() -> None:
    """非法 URL（IPv6 括号不配对）取密码时按无密码处理；百分号编码被还原。"""
    assert _url_password("amqp://u:p@[::1/vhost") == ""
    assert _url_password("amqp://u:p%40x@127.0.0.1:5672/%2F") == "p@x"
    assert _url_password("amqp://127.0.0.1:5672/%2F") == ""


def test_config_env_example_declares_exactly_the_section_fields() -> None:
    """契约面：.env.example 里未注释的 LOG_QUEUE_* 键恰好是配置节的全部字段——
    不声明死键，也不漏掉新字段（compose 专用的键以注释形式出现，不算声明）。"""
    text = Path(".env.example").read_text(encoding="utf-8")
    declared = set(re.findall(r"(?m)^(LOG_QUEUE_[A-Z_]+)\s*=", text))
    expected = {f"LOG_QUEUE_{name.upper()}" for name in LogQueueSettings.model_fields}
    assert declared == expected
    defaults = {m.group(1): m.group(2) for m in re.finditer(r"(?m)^(LOG_QUEUE_\w+)=(.*)$", text)}
    assert defaults["LOG_QUEUE_ENABLED"] == "false"


# ── 7.1 转发器 ──────────────────────────────────────────────────────────

_TRUNCATED = "…[truncated]"


class _Clock:
    """可控单调时钟：sleep 推进它，限频与排空 deadline 都由它判定。"""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _Sleeper:
    """记录每次退避请求的时长，并推进时钟（模拟时间流逝）。"""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.delays: list[float] = []

    def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        self.clock.now += delay


def _make(publisher: FakeLogQueuePublisher, **overrides: Any) -> tuple[LogQueueForwarder, _Sleeper]:
    """无线程转发器：时钟与睡眠全受控，_run_once 由测试逐轮驱动。"""
    sleeper = _Sleeper(_Clock())
    forwarder = LogQueueForwarder(
        LogQueueSettings(**overrides),
        publisher,
        start_thread=False,
        clock=sleeper.clock,
        sleep=sleeper,
    )
    return forwarder, sleeper


def _record(
    message: str = "hello", *, name: str = "agent_base.x", level: int = logging.INFO
) -> logging.LogRecord:
    return logging.LogRecord(name, level, "path", 1, message, None, None)


def _pump(forwarder: LogQueueForwarder, publisher: FakeLogQueuePublisher) -> list[dict[str, Any]]:
    """把入队的东西全部发出，返回解析后的消息。"""
    while forwarder.stats().pending:
        assert forwarder._run_once() is True
    return [json.loads(line) for line in publisher.shipped]


def test_ship_carries_caller_request_id() -> None:
    """外送内容带调用方的 request_id：补 ID 在调用 logger 的线程里完成，先于入队这个上下文断点。"""
    publisher = FakeLogQueuePublisher()
    forwarder, _ = _make(publisher)
    with request_id("rid-1"):
        forwarder.handler.handle(_record())
    forwarder.handler.handle(_record())
    shipped = _pump(forwarder, publisher)
    assert [item["request_id"] for item in shipped] == ["rid-1", "-"]


def test_ship_payload_fields() -> None:
    """载荷字段 = JsonFormatter 的键 + 来源字段 host / pid；exc_info 只在有异常时出现。"""
    line = json.loads(format_ship_record(_record()))
    assert set(line) == set(JsonFormatter().payload(_record())) | {"host", "pid"}
    assert line["host"] == socket.gethostname()
    assert line["pid"] == os.getpid()
    assert line["logger"] == "agent_base.x"
    assert line["level"] == "INFO"
    assert "exc_info" not in line


def test_ship_truncates_overlong_fields() -> None:
    """message / exc_info 超过 65536 字符时截断并追加标记，序列化之前做，仍是合法 JSON。"""
    line = format_ship_record(_record("x" * 70000))
    payload = json.loads(line)
    assert len(payload["message"]) == FIELD_MAX_CHARS + len(_TRUNCATED)
    assert payload["message"].startswith("x" * 100)
    assert payload["message"].endswith(_TRUNCATED)
    assert "\n" not in line
    try:
        raise ValueError("b" * 70000)
    except ValueError as exc:
        failing = logging.LogRecord(
            "m", logging.ERROR, "f", 1, "failed", None, (type(exc), exc, exc.__traceback__)
        )
    payload = json.loads(format_ship_record(failing))
    assert "ValueError" in payload["exc_info"]
    assert payload["exc_info"].endswith(_TRUNCATED)
    # 边界：恰好等于上限的不截断。
    exact = json.loads(format_ship_record(_record("y" * FIELD_MAX_CHARS)))
    assert exact["message"] == "y" * FIELD_MAX_CHARS


def test_ship_formatter_extends_json_formatter_fields() -> None:
    """ShipFormatter 复用同一套字段与取值，只多不改。"""
    record = _record()
    assert ShipFormatter().payload(record).items() >= JsonFormatter().payload(record).items()


def test_ship_line_is_always_utf8_encodable() -> None:
    """孤立代理字符（Windows 路径解码残留）不得让一批永远发不出去：转义成 JSON 转义序列。"""
    line = format_ship_record(_record("bad path: C:\\bad\ud800name"))
    line.encode("utf-8")  # 不抛即可发布
    assert "\\ud800" in line
    assert json.loads(line)["message"] == "bad path: C:\\bad\ud800name"
    assert format_ship_record(_record("中文 OK")) == ShipFormatter().format(_record("中文 OK"))


def test_queue_full_drops_without_raising() -> None:
    forwarder, _ = _make(FakeLogQueuePublisher(), queue_size=1)
    forwarder.offer("a")
    forwarder.offer("b")
    stats = forwarder.stats()
    assert stats.dropped == 1
    assert stats.pending == 1


def test_own_records_are_not_shipped() -> None:
    """转发器自己的告警只到控制台，不回灌队列（否则失败时会自我放大）。"""
    forwarder, _ = _make(FakeLogQueuePublisher())
    forwarder.handler.handle(_record(name="agent_base.logqueue"))
    forwarder.handler.handle(_record(name="agent_base.logqueue.child"))
    # 前缀相似但不是自身的 logger 照常外送。
    forwarder.handler.handle(_record(name="agent_base.logqueue_other"))
    assert forwarder.stats().pending == 1


def test_emit_swallows_formatting_errors() -> None:
    """emit 里的任何异常都不能抛回调用 logger 的线程（护栏）。"""
    forwarder, _ = _make(FakeLogQueuePublisher())
    record = _record()
    record.msg = "%d"
    record.args = ("not-a-number",)  # getMessage() 抛 TypeError
    forwarder.handler.handle(record)
    stats = forwarder.stats()
    assert stats.dropped == 1
    assert stats.pending == 0


def test_batches_by_count() -> None:
    publisher = FakeLogQueuePublisher()
    forwarder, _ = _make(publisher, batch_size=3)
    for i in range(5):
        forwarder.offer(str(i))
    assert forwarder._run_once() is True
    assert forwarder._run_once() is True
    assert [len(batch) for batch in publisher.batches] == [3, 2]
    assert publisher.shipped == ["0", "1", "2", "3", "4"]


def test_publish_failure_keeps_batch_for_retry() -> None:
    publisher = FakeLogQueuePublisher(publish_failures=1)
    forwarder, sleeper = _make(publisher)
    forwarder.offer("a")
    forwarder.offer("b")
    assert forwarder._run_once() is True
    assert forwarder.health() == "error"
    stats = forwarder.stats()
    assert stats.failures == 1
    assert stats.published == 0
    assert stats.pending == 2
    assert sleeper.delays == [1.0]
    assert forwarder._run_once() is True
    assert publisher.batches == [["a", "b"]]
    assert forwarder.health() == "ok"
    assert forwarder.stats().published == 2


def test_connect_failure_does_not_raise() -> None:
    publisher = FakeLogQueuePublisher(connect_failures=2)
    forwarder, sleeper = _make(publisher)
    assert forwarder._run_once() is True
    assert forwarder.health() == "error"
    assert forwarder._run_once() is True
    assert forwarder.health() == "error"
    assert sleeper.delays == [1.0, 2.0]
    assert publisher.publish_calls == 0
    assert forwarder._run_once() is True
    assert forwarder.health() == "ok"
    assert publisher.connect_calls == 3


def test_idle_keepalive() -> None:
    """没有日志时也要周期性驱动心跳：只等队列、不收发数据会被 broker 单方面断开。"""
    publisher = FakeLogQueuePublisher()
    forwarder, _ = _make(publisher, flush_interval_seconds=0.001)
    assert forwarder._run_once() is True
    assert publisher.keepalive_calls == 1
    assert publisher.publish_calls == 0


def test_keepalive_failure_marks_disconnected_and_reconnects() -> None:
    publisher = FakeLogQueuePublisher()
    forwarder, sleeper = _make(publisher, flush_interval_seconds=0.001)
    publisher.keepalive_error = ConnectionError("fake broker: heartbeat timeout")
    forwarder._run_once()
    assert forwarder.health() == "error"
    assert sleeper.delays == [1.0]
    publisher.keepalive_error = None
    forwarder._run_once()
    assert forwarder.health() == "ok"
    assert publisher.connect_calls == 2


async def test_close_drains_queue() -> None:
    publisher = FakeLogQueuePublisher()
    forwarder, _ = _make(publisher, batch_size=2)
    for i in range(3):
        forwarder.offer(str(i))
    await forwarder.aclose()
    assert forwarder.closed is True
    while forwarder._run_once():
        pass
    assert publisher.shipped == ["0", "1", "2"]
    assert [len(batch) for batch in publisher.batches] == [2, 1]
    assert publisher.closed is True


async def test_close_gives_up_after_drain_timeout() -> None:
    """排空有上限：一直连不上时超过 drain_timeout_seconds 即放弃。

    退避睡眠被 deadline 截断。perf B0 之后被截断的最后一档多睡一个时钟
    量化余量（``_CLOCK_GRID_SECONDS``，见 ``_sleep_backoff`` 的 docstring）。
    """
    publisher = FakeLogQueuePublisher(connect_failures=10**9)
    forwarder, sleeper = _make(publisher, drain_timeout_seconds=5.0)
    forwarder.offer("x")
    await forwarder.aclose()
    rounds = 0
    while forwarder._run_once():
        rounds += 1
        assert rounds < 50
    # 退避 1、2、2(封顶 5 内截到剩余 + 余量)：前两档离 deadline 还远，
    # 时长不变；总睡眠 = deadline 全长 + 至多一个余量。
    grid = logqueue._CLOCK_GRID_SECONDS
    assert sleeper.delays[:2] == [1.0, 2.0]
    assert 5.0 <= sum(sleeper.delays) <= 5.0 + grid
    assert rounds == 3  # 三次连接尝试后放弃（1s/2s/2s 三档）
    assert publisher.shipped == []
    assert publisher.closed is True


async def test_closed_handler_ignores_records() -> None:
    forwarder, _ = _make(FakeLogQueuePublisher())
    await forwarder.aclose()
    forwarder.handler.handle(_record())
    assert forwarder.stats().pending == 0


def test_disabled_builds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """未启用零开销：返回 None，且全程不导入 aio-pika（任何导入都会失败）。"""
    monkeypatch.setitem(sys.modules, "aio_pika", None)
    assert build_log_queue(LogQueueSettings()) is None


def test_enabled_without_aio_pika_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "aio_pika", None)
    with pytest.raises(LogQueueError, match=re.escape("[logqueue]")):
        build_log_queue(LogQueueSettings(enabled=True))


# ── 7.1 之外的补充锁：退避、限频、护栏、线程 ─────────────────────────────


def test_backoff_doubles_caps_and_resets() -> None:
    """退避 1、2、4… 秒，封顶 reconnect_max_seconds，成功一次后归位。"""
    publisher = FakeLogQueuePublisher(connect_failures=6)
    forwarder, sleeper = _make(publisher, reconnect_max_seconds=5.0)
    for _ in range(6):
        forwarder._run_once()
    assert sleeper.delays == [1.0, 2.0, 4.0, 5.0, 5.0, 5.0]
    assert forwarder._run_once() is True
    assert publisher.connect_calls == 7
    publisher.publish_failures = 1
    forwarder.offer("x")
    forwarder._run_once()
    assert sleeper.delays[-1] == 1.0


async def test_drain_phase_backoff_really_sleeps() -> None:
    """排空阶段的退避必须真睡（用产品缺省的 sleep，不注入）。

    停止标志已置时 ``stop.wait`` 立即返回，退避形同虚设——线程会对着不可达的
    broker 空转重连直到 deadline。真进程验收（无 broker 关停）时实测到：
    连接尝试的间隔恰为一次连接耗时，睡眠全为零。
    """
    publisher = FakeLogQueuePublisher(connect_failures=10**9)
    forwarder = LogQueueForwarder(
        LogQueueSettings(drain_timeout_seconds=0.6), publisher, start_thread=False
    )
    forwarder.offer("x")
    await forwarder.aclose()
    started = time.monotonic()
    while forwarder._run_once():
        pass
    assert publisher.closed is True
    assert publisher.connect_calls == 1
    assert time.monotonic() - started >= 0.5


class _QuantizedClock(_Clock):
    """模拟 Windows ``time.monotonic``（GetTickCount64）的读数量化。

    底层 ``now`` 由 sleep 正常推进（真实时间流逝）；**读取**时吸附到
    15.625 ms 栅格——用底层相位决定吸附方向（真实时钟在栅格内的相位
    任意，睡满"剩余量"后读数可能恰好落在 deadline 的下一格、也可能
    停在上一格）。读数单调不回退（GetTickCount64 的保证）。

    缺陷形态：睡满剩余量后真实时间已到 deadline，但读数仍在上一格，
    ``_run_once`` 顶部判定未超时 → 再连一次 broker（12 次全新进程实测
    失败 6 次，50%）。本时钟的起始相位（now=100.0 恰在栅格上）让
    0.6 s 排空恰好落在"读数停在上一格"的格点，把 50% 概率变成确定性
    复现。
    """

    GRID = 15.625 / 1000.0

    def __init__(self) -> None:
        super().__init__()
        self._last = 0.0

    def __call__(self) -> float:
        import math

        raw = self.now / self.GRID
        frac = raw - math.floor(raw)
        snapped = math.floor(raw) if frac < 0.5 else math.ceil(raw)
        value = max(snapped * self.GRID, self._last)
        self._last = value
        return value


def test_drain_backoff_survives_clock_quantization() -> None:
    """确定性锁（perf B0）：时钟量化到 15.625 ms 栅格时排空仍只连一次 broker。

    用注入的量化时钟复现缺陷——不依赖真实时序（真时钟上失败率 50%
    才能观察到）。修复前：第 2 次连接发生（connect_calls == 2）；修复后：
    被截断的档位多睡一个量化余量，醒来读数必已 ≥ deadline，只连 1 次。
    fresh 进程对照：旧实现 6/6 试验 2 次连接，新实现 6/6 为 1 次。
    """
    publisher = FakeLogQueuePublisher(connect_failures=10**9)
    clock = _QuantizedClock()
    sleeps: list[float] = []

    def real_sleep(delay: float) -> None:
        """真实语义的 sleep：底层时钟推进 delay（模拟醒来后时间流逝）。"""
        sleeps.append(delay)
        clock.now += delay

    forwarder = LogQueueForwarder(
        LogQueueSettings(drain_timeout_seconds=0.6),
        publisher,
        start_thread=False,
        clock=clock,
        sleep=real_sleep,
    )
    forwarder.offer("x")
    # 同步用例：手工置排空态（等价 aclose 的内部步骤，不启动事件循环）。
    with forwarder._lock:
        forwarder._closed = True
        forwarder._deadline = clock() + forwarder._settings.drain_timeout_seconds
    forwarder._stop.set()
    rounds = 0
    while forwarder._run_once() and rounds < 1000:
        rounds += 1
    assert rounds < 1000, "排空循环未终止（睡眠循环死锁）"
    assert publisher.connect_calls == 1, (
        f"量化时钟下排空多连了一次（{publisher.connect_calls} 次）："
        "被 deadline 截断的退避档位必须多睡一个时钟量化余量"
    )
    # 起作用的正是那个余量：唯一一档 = 剩余 0.6 s + 量化余量。
    assert sum(sleeps) == pytest.approx(0.6 + logqueue._CLOCK_GRID_SECONDS)


async def test_default_backoff_sleep_wakes_on_stop() -> None:
    """停止标志未置时，正在进行的退避睡眠被关停请求立即唤醒（尽快开始排空）。

    同步是确定性的：等 waiter 真正进入 ``stop.wait`` 再 aclose（perf B0）。
    此前用 ``time.sleep(0.05)`` 假设线程已就位——机器一忙线程还没跑起来，
    aclose 先置了停止标志，``_wait`` 随即走排空分支的 ``time.sleep(30)``，
    ``join(timeout=5)`` 超时而假失败。
    """
    forwarder = LogQueueForwarder(LogQueueSettings(), FakeLogQueuePublisher(), start_thread=False)
    entered = threading.Event()
    real_wait = forwarder._stop.wait

    def signalling_wait(timeout: float | None = None) -> bool:
        entered.set()
        return bool(real_wait(timeout))

    forwarder._stop.wait = signalling_wait  # type: ignore[method-assign]
    waiter = threading.Thread(target=forwarder._wait, args=(30.0,), daemon=True)
    waiter.start()
    assert entered.wait(timeout=5), "waiter 未进入退避睡眠"
    await forwarder.aclose()
    waiter.join(timeout=5)
    assert not waiter.is_alive()


def test_warnings_are_rate_limited(caplog: pytest.LogCaptureFixture) -> None:
    forwarder, sleeper = _make(FakeLogQueuePublisher())
    caplog.set_level(logging.WARNING, logger="agent_base.logqueue")
    for _ in range(5):
        forwarder._warn("tick")
    assert len(caplog.records) == 1
    sleeper.clock.now += logqueue.WARN_INTERVAL_SECONDS
    forwarder._warn("tick")
    assert len(caplog.records) == 2


def test_connect_warning_has_host_port_only(caplog: pytest.LogCaptureFixture) -> None:
    """护栏：连接失败的告警只写主机和端口，不写完整 URL、凭据或异常文本。"""
    forwarder, _ = _make(
        FakeLogQueuePublisher(connect_failures=1),
        url="amqp://agentbase:top-secret@127.0.0.1:5672/%2F",
    )
    caplog.set_level(logging.WARNING, logger="agent_base.logqueue")
    forwarder._run_once()
    [record] = caplog.records
    message = record.getMessage()
    assert record.name == "agent_base.logqueue"
    assert "127.0.0.1:5672" in message
    assert "ConnectionError" in message
    for secret in ("top-secret", "agentbase", "amqp://", "connection refused"):
        assert secret not in message


def test_endpoint_defaults_and_malformed() -> None:
    """host:port 只取主机与端口；缺省端口按方案补，片段非法时不抛。"""
    assert logqueue.endpoint(LogQueueSettings()) == "127.0.0.1:5672"
    assert logqueue.endpoint(LogQueueSettings(url="amqps://h.example/%2F")) == "h.example:5671"
    assert logqueue.endpoint(LogQueueSettings(url="amqp://h:notaport/")) == "unknown"


def test_metrics_rendering() -> None:
    publisher = FakeLogQueuePublisher(publish_failures=1)
    forwarder, _ = _make(publisher, queue_size=1)
    forwarder.offer("a")
    forwarder.offer("dropped")  # 队列满
    forwarder._run_once()
    forwarder._run_once()
    assert forwarder.render_metrics() == (
        "log_queue_published_total 1\n"
        "log_queue_dropped_total 1\n"
        "log_queue_publish_failures_total 1\n"
        "log_queue_pending 0\n"
    )


def test_run_survives_forwarder_bug(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """线程主体不被转发器自身的缺陷杀死：静默死掉等于日志从此不再外送。"""
    forwarder, sleeper = _make(FakeLogQueuePublisher())
    calls: list[int] = []

    def flaky(deadline: float | None = None) -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bug in forwarder")
        return False

    monkeypatch.setattr(forwarder, "_run_once", flaky)
    caplog.set_level(logging.ERROR, logger="agent_base.logqueue")
    forwarder._run()
    assert len(calls) == 2
    assert "forwarder crashed" in caplog.text
    assert sleeper.delays == [30.0]


async def test_background_thread_ships_and_stops() -> None:
    """真线程路径（替身发布端，不碰网络）：入队 → 线程自己发出 → aclose 后线程退出。"""
    publisher = FakeLogQueuePublisher()
    forwarder = LogQueueForwarder(
        LogQueueSettings(flush_interval_seconds=0.01, drain_timeout_seconds=2.0), publisher
    )
    try:
        with request_id("rid-thread"):
            forwarder.handler.handle(_record("from-thread"))
        for _ in range(500):
            if publisher.shipped:
                break
            await asyncio.sleep(0.01)
        assert [json.loads(line)["request_id"] for line in publisher.shipped] == ["rid-thread"]
    finally:
        await forwarder.aclose()
    thread = forwarder._thread
    assert thread is not None and not thread.is_alive()
    assert publisher.closed is True


async def test_build_enabled_wires_publisher(monkeypatch: pytest.MonkeyPatch) -> None:
    """启用路径：导入 aio_pika、以 RabbitMqPublisher 装配转发器、处理器挂名就绪。"""
    fake_aio_pika = FakeAioPika(FakeAmqpBroker())
    monkeypatch.setitem(sys.modules, "aio_pika", fake_aio_pika)  # 不依赖本机装没装 extra
    # raising=False：RabbitMqPublisher 在阶段 4 才落位，本锁只关心装配接线。
    monkeypatch.setattr(logqueue, "RabbitMqPublisher", FakeLogQueuePublisher, raising=False)
    forwarder = build_log_queue(LogQueueSettings(enabled=True, flush_interval_seconds=0.01))
    assert forwarder is not None
    assert logqueue.import_aio_pika() is fake_aio_pika
    assert isinstance(FakeLogQueuePublisher(), LogQueuePublisher)
    assert isinstance(forwarder.handler, LogQueueHandler)
    assert forwarder.handler.get_name() == "agent_base.logqueue"
    assert forwarder.handler.level == logging.NOTSET
    await forwarder.aclose()


# ── RabbitMqPublisher：aio-pika 适配器（假 aio_pika 模块，不碰网络） ───────


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> FakeAmqpBroker:
    """把 aio_pika 换成内存 broker 替身：``import aio_pika`` 取回的就是它。"""
    fake_broker = FakeAmqpBroker()
    monkeypatch.setitem(sys.modules, "aio_pika", FakeAioPika(fake_broker))
    return fake_broker


def _connected(fake_broker: FakeAmqpBroker, **overrides: Any) -> RabbitMqPublisher:
    publisher = RabbitMqPublisher(LogQueueSettings(enabled=True, **overrides))
    publisher.connect()
    return publisher


def test_publisher_connect_declares_topology_and_confirms(broker: FakeAmqpBroker) -> None:
    """建连后幂等声明同一套拓扑（均持久化）并开启 publisher confirm。"""
    _connected(broker)
    [connection] = broker.connections
    [channel] = connection.channels
    assert channel.publisher_confirms is True
    assert channel.declared_exchanges == [("agent-base.logs", "direct", {"durable": True})]
    assert channel.declared_queues == [("agent-base.logs.app", {"durable": True})]
    assert channel.declared_binds == [("agent-base.logs.app", "agent-base.logs", "app")]


def test_publisher_password_override_beats_url(broker: FakeAmqpBroker) -> None:
    """凭据取自 URL；LOG_QUEUE_PASSWORD 非空时覆盖 URL 内嵌的密码。"""
    _connected(broker, url="amqp://agentbase:top-secret@127.0.0.1:5672/%2F")
    creds = broker.connections[0].parameters.credentials
    assert (creds.username, creds.password) == ("agentbase", "top-secret")
    _connected(broker, url="amqp://agentbase:top-secret@127.0.0.1:5672/%2F", password="override-me")
    creds = broker.connections[1].parameters.credentials
    assert (creds.username, creds.password) == ("agentbase", "override-me")


def test_publisher_publish_waits_for_each_confirm(broker: FakeAmqpBroker) -> None:
    publisher = _connected(broker)
    publisher.publish(["a", "b"])
    assert [(ex, key, body) for ex, key, body, _ in broker.published] == [
        ("agent-base.logs", "app", "a"),
        ("agent-base.logs", "app", "b"),
    ]
    first, second = (props for _, _, _, props in broker.published)
    assert first.delivery_mode == 2
    assert first.content_type == "application/json"
    assert first.app_id == "agent-base"
    assert len(first.message_id) == 32
    assert first.message_id != second.message_id
    publisher.close()
    publisher.close()  # 幂等
    assert broker.connections[0].closed is True


def test_publisher_raises_on_nack(broker: FakeAmqpBroker) -> None:
    publisher = _connected(broker)
    broker.nack_next = True
    with pytest.raises(RuntimeError, match="nacked"):
        publisher.publish(["a"])


def test_publisher_raises_on_confirm_timeout(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logqueue, "CONFIRM_TIMEOUT_SECONDS", 0.05)
    publisher = _connected(broker)
    broker.withhold_confirm = True
    with pytest.raises(TimeoutError, match="no publisher confirm"):
        publisher.publish(["a"])


def test_publisher_publish_without_connect_raises() -> None:
    with pytest.raises(LogQueueError, match="not connected"):
        RabbitMqPublisher(LogQueueSettings(enabled=True)).publish(["a"])


@pytest.mark.parametrize("switch", ["connect_error", "channel_error", "declare_error"])
def test_publisher_connect_failure_releases_connection(broker: FakeAmqpBroker, switch: str) -> None:
    """建连 / 开信道 / 声明拓扑任一步失败：不留半开连接，异常照抛给转发器。"""
    setattr(broker, switch, ConnectionError(f"fake broker: {switch}"))
    with pytest.raises(ConnectionError, match=switch):
        RabbitMqPublisher(LogQueueSettings(enabled=True)).connect()
    assert all(connection.closed for connection in broker.connections)


def test_publisher_connect_timeout_closes_partial_connection(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """建连超时取消拓扑声明：半开连接必须关闭，不能留给后续探测泄漏。"""

    async def slow_declare(self: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(10)

    monkeypatch.setattr(FakeAioPikaChannel, "declare_exchange", slow_declare)
    monkeypatch.setattr(logqueue, "CONNECT_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(TimeoutError):
        RabbitMqPublisher(LogQueueSettings(enabled=True)).connect()
    assert all(connection.closed for connection in broker.connections)


def test_aio_pika_runner_timeout_waits_for_cancellation_cleanup() -> None:
    """run 超时后必须等协程取消清理完成，再让调用方停掉事件循环。"""
    runner = AioPikaRunner("test-amqp")
    started = threading.Event()
    cleaned: list[bool] = []
    errors: list[BaseException] = []

    async def slow() -> None:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            cleaned.append(True)
            raise

    def run() -> None:
        try:
            runner.run(slow(), timeout=0.2)
        except BaseException as exc:
            errors.append(exc)

    try:
        thread = threading.Thread(target=run)
        thread.start()
        assert started.wait(timeout=2.0)
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
        assert cleaned == [True]
    finally:
        runner.close()


def test_publisher_reconnect_closes_previous_connection(broker: FakeAmqpBroker) -> None:
    """发布失败后重连：旧连接必须关闭，不能泄漏。"""
    publisher = _connected(broker)
    broker.nack_next = True
    with pytest.raises(RuntimeError, match="nacked"):
        publisher.publish(["a"])
    publisher.connect()
    assert len(broker.connections) == 2
    assert broker.connections[0].closed is True
    assert broker.connections[1].closed is False


def test_publisher_reconnect_after_confirm_timeout_closes_old_connection(
    broker: FakeAmqpBroker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确认超时后重连：旧连接关闭，新连接上的发布不受旧信道影响。"""
    monkeypatch.setattr(logqueue, "CONFIRM_TIMEOUT_SECONDS", 0.05)
    publisher = _connected(broker)
    broker.withhold_confirm = True
    with pytest.raises(TimeoutError, match="no publisher confirm"):
        publisher.publish(["a"])
    publisher.connect()
    assert len(broker.connections) == 2
    assert broker.connections[0].closed is True
    broker.withhold_confirm = False
    publisher.publish(["b"])
    assert broker.published[-1][2] == "b"


def test_publisher_keepalive_checks_liveness(broker: FakeAmqpBroker) -> None:
    publisher = _connected(broker)
    publisher.keepalive()
    broker.connections[0].close()
    with pytest.raises(ConnectionError, match="closed"):
        publisher.keepalive()


def test_publisher_close_swallows_errors(broker: FakeAmqpBroker) -> None:
    publisher = _connected(broker)
    broker.close_error = RuntimeError("fake broker: close failed")
    publisher.close()


def test_forwarder_ships_through_aio_pika_adapter(broker: FakeAmqpBroker) -> None:
    """转发器 + 真 RabbitMqPublisher + 假 aio_pika：入队的行到达交换机；死连接即重连。"""
    settings = LogQueueSettings(enabled=True, flush_interval_seconds=0.001)
    forwarder = LogQueueForwarder(
        settings, RabbitMqPublisher(settings), start_thread=False, sleep=lambda _d: None
    )
    with request_id("rid-e2e"):
        forwarder.handler.handle(_record("hello"))
    assert forwarder._run_once() is True
    assert forwarder.health() == "ok"
    [(_, _, body, _)] = broker.published
    assert json.loads(body)["request_id"] == "rid-e2e"
    broker.connections[0].close()  # broker 单方面断开
    forwarder._run_once()
    assert forwarder.health() == "error"
    forwarder._run_once()
    assert len(broker.connections) == 2
    assert forwarder.health() == "ok"


async def test_build_enabled_uses_real_adapter_with_fake_aio_pika(
    broker: FakeAmqpBroker,
) -> None:
    """启用路径端到端（无线程时序依赖以外的真实接线）：后台线程经适配器建连并发布。"""
    forwarder = build_log_queue(LogQueueSettings(enabled=True, flush_interval_seconds=0.01))
    assert forwarder is not None
    try:
        for _ in range(500):
            if forwarder.health() == "ok":
                break
            await asyncio.sleep(0.01)
        assert forwarder.health() == "ok"
        forwarder.handler.handle(_record("via build"))
        for _ in range(500):
            if broker.published:
                break
            await asyncio.sleep(0.01)
    finally:
        await forwarder.aclose()
    [(_, _, body, _)] = broker.published
    assert json.loads(body)["message"] == "via build"
    assert all(connection.closed for connection in broker.connections)


# ── 替身保真锁：假 aio_pika 必须与真 aio_pika 同形（装了 extra 才跑，不需要 broker） ──


def test_fake_aio_pika_matches_real_aio_pika_shape() -> None:
    """凡适配器用到的入口，关键字参数要能同时绑定到真 aio-pika 与替身的签名。"""
    aio_pika = pytest.importorskip("aio_pika")
    fake = FakeAioPika(FakeAmqpBroker())

    inspect.signature(aio_pika.connect).bind("amqp://u:p@127.0.0.1:5672/%2F", timeout=10.0)
    inspect.signature(FakeAioPika.connect).bind(fake, "amqp://u:p@127.0.0.1:5672/%2F", timeout=10.0)
    message_kwargs = {
        "delivery_mode": 2,
        "content_type": "application/json",
        "app_id": "agent-base",
        "message_id": "0" * 32,
        "timestamp": 1,
        "headers": {"request_id": "rid"},
    }
    inspect.signature(aio_pika.Message).bind(b"{}", **message_kwargs)
    inspect.signature(FakeAioPika.Message).bind(b"{}", **message_kwargs)

    calls = [
        (
            aio_pika.Connection,
            FakeAioPikaConnection,
            "channel",
            (),
            {"publisher_confirms": True, "on_return_raises": True},
        ),
        (
            aio_pika.Channel,
            FakeAioPikaChannel,
            "declare_exchange",
            ("x",),
            {"type": "direct", "durable": True},
        ),
        (
            aio_pika.Channel,
            FakeAioPikaChannel,
            "declare_queue",
            ("q",),
            {"durable": True, "arguments": None},
        ),
        (aio_pika.Channel, FakeAioPikaChannel, "get_exchange", ("",), {"ensure": False}),
        (aio_pika.Channel, FakeAioPikaChannel, "set_qos", (), {"prefetch_count": 100}),
        (aio_pika.Queue, FakeAioPikaQueue, "bind", ("x", "app"), {}),
        (aio_pika.Queue, FakeAioPikaQueue, "consume", (lambda msg: None,), {}),
        (
            aio_pika.Exchange,
            FakeAioPikaExchange,
            "publish",
            (None, "app"),
            {"mandatory": False, "timeout": 5.0},
        ),
        (aio_pika.IncomingMessage, FakeAioPikaIncomingMessage, "ack", (), {}),
        (aio_pika.IncomingMessage, FakeAioPikaIncomingMessage, "nack", (), {"requeue": True}),
    ]
    for real_cls, fake_cls, name, args, kwargs in calls:
        inspect.signature(getattr(real_cls, name)).bind(None, *args, **kwargs)
        inspect.signature(getattr(fake_cls, name)).bind(None, *args, **kwargs)


# ── WP3：消息属性与队列深度指标 ──────────────────────────────────────────


def test_publisher_sets_timestamp_and_headers_from_json(broker: FakeAmqpBroker) -> None:
    publisher = _connected(broker)
    publisher.publish(
        [
            json.dumps({"request_id": "rid-1", "trace_id": "tr-1", "message": "m"}),
            "not-json",
        ]
    )
    first, second = (props for _, _, _, props in broker.published)
    assert isinstance(first.timestamp, int)
    assert first.headers == {"request_id": "rid-1", "trace_id": "tr-1"}
    assert second.headers is None
    publisher.close()


async def test_forwarder_refresh_depth_caches_for_metrics(broker: FakeAmqpBroker) -> None:
    broker.queue_depths["agent-base.logs.app"] = (5, 1)
    publisher = _connected(broker)
    forwarder = LogQueueForwarder(LogQueueSettings(enabled=True), publisher, start_thread=False)
    forwarder._healthy = True
    await forwarder.refresh_depth()
    assert "log_queue_ready 5\n" in forwarder.render_metrics(include_depth=False)
    publisher.close()


def test_publisher_queue_depth_and_forwarder_metric(broker: FakeAmqpBroker) -> None:
    broker.queue_depths["agent-base.logs.app"] = (5, 1)
    publisher = _connected(broker)
    assert publisher.queue_depth() == 5
    forwarder = LogQueueForwarder(LogQueueSettings(enabled=True), publisher, start_thread=False)
    forwarder._healthy = True
    assert "log_queue_ready 5\n" in forwarder.render_metrics()
    publisher.close()
    with pytest.raises(LogQueueError, match="not connected"):
        RabbitMqPublisher(LogQueueSettings(enabled=True)).queue_depth()
