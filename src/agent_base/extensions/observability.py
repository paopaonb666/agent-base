"""可观测性基础：请求 ID（request_id）传播 + 结构化日志。

第 2 阶段交付物。继承自 chat-agent 评审中的 A1：请求 ID 存放在一个
``contextvars.ContextVar`` 中，每一条日志记录都由一个 logging ``Filter`` 补充上
该 ID，格式化器则渲染为人类可读的行（开发环境）或 JSON（生产环境）。这里没有
任何内容与特定入口耦合——CLI 以及之后的 FastAPI 都会调用本模块。

追踪（LangSmith / Langfuse）保持由环境开关控制：本模块从不读取或在
环境所提供范围之外硬编码任何具体厂商设置。
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.extensions.logqueue import LogQueueForwarder

# 环境中的请求标识符。模块 / 节点 / 入口通过 ``get_request_id()`` 读取它；
# 每次顶层调用都会生成一个新值。
_REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="")

# 分布式追踪上下文（WP4 条目 94/118）：W3C traceparent 的 trace-id 与
# 线程/用户维度。日志行与队列消息都从这里取值，未设置时为 "-"。
_TRACE_ID: ContextVar[str] = ContextVar("trace_id", default="")
_THREAD_ID: ContextVar[str] = ContextVar("thread_id", default="")
_USER_ID: ContextVar[str] = ContextVar("user_id", default="")

# 用于追踪配置消息的日志器名称。
_CONFIG_LOGGER = "agent_base.tracing"

# 本模块安装的流处理器名称，这样重复调用 setup（测试、重载）时是替换而非复制处理器。
_HANDLER_NAME = "agent_base.console"

# 日志外送队列（ADR-015，``extensions/logqueue.py``）的处理器挂在 root 上的
# 名字。定义在这里是因为 ``setup_logging`` 要按名字幂等地摘挂它，而本模块
# 不能在运行时导入 logqueue（后者依赖本模块的格式化器）。
LOG_QUEUE_HANDLER_NAME = "agent_base.logqueue"

_TRUTHY = {"1", "true", "yes", "on"}


def _inject_request_id(record: logging.LogRecord) -> None:
    record.request_id = get_request_id() or "-"
    record.trace_id = get_trace_id() or "-"
    record.thread_id = _THREAD_ID.get() or "-"
    record.user_id = _USER_ID.get() or "-"


class RequestIdFilter(logging.Filter):
    """把环境中的 ``request_id`` 附着到每一条日志记录上。"""

    def filter(self, record: logging.LogRecord) -> bool:
        _inject_request_id(record)
        return True


class JsonFormatter(logging.Formatter):
    """每行一个 JSON 对象：机器可解析的结构化日志。"""

    def payload(self, record: logging.LogRecord) -> dict[str, object]:
        """一行的字段字典（``format`` 只负责序列化）。

        单独成方法是为了让日志外送队列的 ``ShipFormatter``
        （``extensions/logqueue.py``）复用同一套字段并追加来源字段，
        不必复制 ``format``。
        """
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "trace_id": getattr(record, "trace_id", "-"),
            "thread_id": getattr(record, "thread_id", "-"),
            "user_id": getattr(record, "user_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return payload

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(self.payload(record), ensure_ascii=False)


class HumanFormatter(logging.Formatter):
    """面向本地开发的可读控制台行。"""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s")


def get_request_id() -> str:
    """返回环境中的请求 ID（未设置时返回 ""）。"""
    return _REQUEST_ID.get()


@contextmanager
def request_id(rid: str | None = None) -> Iterator[str]:
    """在某个请求 ID 下运行一个代码块；未提供时自动生成一个。"""
    token = _REQUEST_ID.set(rid or new_request_id())
    try:
        yield _REQUEST_ID.get()
    finally:
        _REQUEST_ID.reset(token)


def new_request_id() -> str:
    """一个简短、唯一、可排序的请求 ID。"""
    return f"{uuid.uuid4().hex[:12]}"


def get_trace_id() -> str:
    """返回环境中的 trace-id（未设置时返回 ""）。"""
    return _TRACE_ID.get()


def new_trace_id() -> str:
    """生成一个 32 位十六进制 W3C trace-id（非全零）。"""
    return uuid.uuid4().hex


def parse_traceparent(value: str | None) -> str:
    """解析 W3C ``traceparent`` 头，返回 trace-id；非法/缺失返回 ""。

    格式：``version-trace_id-parent_id-flags``，version 为 2 位十六进制
    （当前规范 00），trace_id 为 32 位十六进制且非全零，parent_id 为 16 位
    十六进制且非全零，flags 为 2 位十六进制。
    """
    if not value:
        return ""
    parts = value.strip().split("-")
    if len(parts) != 4:
        return ""
    version, trace, parent, flags = parts
    if len(version) != 2 or len(trace) != 32 or len(parent) != 16 or len(flags) != 2:
        return ""
    try:
        int(version, 16)
        int(trace, 16)
        int(parent, 16)
        int(flags, 16)
    except ValueError:
        return ""
    if version == "ff" or set(trace) == {"0"} or set(parent) == {"0"}:
        return ""
    return trace.lower()


@contextmanager
def trace_id(tid: str | None = None) -> Iterator[str]:
    """在某个 trace-id 下运行代码块；未提供时自动生成一个。"""
    token = _TRACE_ID.set(tid or new_trace_id())
    try:
        yield _TRACE_ID.get()
    finally:
        _TRACE_ID.reset(token)


@contextmanager
def log_context(*, thread_id: str | None = None, user_id: str | None = None) -> Iterator[None]:
    """为当前代码块补充日志的 thread_id / user_id 维度（None 表示不改动）。"""
    thread_token = _THREAD_ID.set(thread_id) if thread_id is not None else None
    user_token = _USER_ID.set(user_id) if user_id is not None else None
    try:
        yield
    finally:
        if thread_token is not None:
            _THREAD_ID.reset(thread_token)
        if user_token is not None:
            _USER_ID.reset(user_token)


def setup_logging(
    *,
    json_lines: bool = False,
    level: int = logging.INFO,
    log_queue: LogQueueForwarder | None = None,
) -> None:
    """配置一次 root logger：request-id 过滤器 + 流处理器。

    ``json_lines`` 选择结构化的 JSON 输出；默认的人类可读格式面向本地
    开发。幂等：重复调用会复用具名处理器，因此测试可以重新配置而不会
    堆积处理器。

    过滤器附着在*处理器*上，而不是 root logger 上：``Logger.filter``
    只会查询 logger 自己的过滤器，绝不查询其祖先的过滤器，所以 root
    级别的过滤器会静默漏掉通过其他 logger 发出的记录（langchain 大量
    使用了 ``logging``）。

    ``log_queue``（ADR-015）是日志外送转发器：传入时它自带的处理器挂到
    root logger 上（控制台处理器不动，仍同步写入）；传 ``None`` 时摘掉已
    挂的那个——未启用的部署与测试重配都走这里。
    """
    root = logging.getLogger()
    root.setLevel(level)
    handler = next((h for h in root.handlers if h.get_name() == _HANDLER_NAME), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler.set_name(_HANDLER_NAME)
        root.addHandler(handler)
    handler.setFormatter(JsonFormatter() if json_lines else HumanFormatter())
    handler.filters = [RequestIdFilter()]  # 替换，保持 setup 幂等

    existing = next((h for h in root.handlers if h.get_name() == LOG_QUEUE_HANDLER_NAME), None)
    wanted = log_queue.handler if log_queue is not None else None
    if existing is not wanted:
        if existing is not None:
            root.removeHandler(existing)
        if wanted is not None:
            root.addHandler(wanted)


def log_tracing_config() -> None:
    """报告环境启用了哪些追踪 provider（由环境开关控制）。

    LangSmith 由 langchain 通过标准环境变量（``LANGSMITH_TRACING`` /
    ``LANGSMITH_API_KEY``）原生消费；Langfuse 同理。基座不导入任何厂商
    SDK——它只把环境已经决定好的状态暴露出来。
    """
    logger = logging.getLogger(_CONFIG_LOGGER)
    env = os.environ
    langsmith = _env_flag(env.get("LANGSMITH_TRACING")) or bool(env.get("LANGSMITH_API_KEY"))
    langfuse = bool(env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY"))
    logger.info(
        "tracing: langsmith=%s langfuse=%s （设置 LANGSMITH_TRACING=true / LANGFUSE_* 密钥以启用）",
        "on" if langsmith else "off",
        "on" if langfuse else "off",
    )


def _env_flag(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY
