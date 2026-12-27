"""共享的测试替身（通过 pytest rootdir 模式供测试模块导入）。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
from collections.abc import AsyncIterator, Callable, Sequence
from types import SimpleNamespace
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel, ChatResult
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolCallChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr


class HashEmbedding:
    """确定性假 embedding（M6 测试替身）：把 token hash 进固定维度向量。

    用 hashlib 而不是内置 hash（PYTHONHASHSEED 会让后者跨进程不稳定），
    保证同一文本永远得到同一向量——检索测试因此可以断言"相关者得分
    更高"。分词复用 retrieval.tokenize（中文二元组），相似文本天然
    向量相近。
    """

    def __init__(self, dims: int = 32) -> None:
        self.dims: int | None = dims

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        from agent_base_memory.retrieval import tokenize

        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * (self.dims or 32)
            for token in tokenize(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                vec[digest[0] % len(vec)] += 1.0
            norm = sum(x * x for x in vec) ** 0.5
            vectors.append([x / norm for x in vec] if norm > 0 else vec)
        return vectors


def _to_chunk(msg: AIMessage) -> AIMessageChunk:
    """把一个脚本化的 AIMessage 转换成流式分块，保留 tool_calls。"""
    if msg.tool_calls:
        return AIMessageChunk(
            content=msg.content,
            tool_call_chunks=[
                ToolCallChunk(
                    name=tc["name"],
                    args=json.dumps(tc["args"]),
                    id=tc["id"],
                    type="tool_call_chunk",
                )
                for tc in msg.tool_calls
            ],
        )
    return AIMessageChunk(content=msg.content)


class ScriptedChatModel(BaseChatModel):
    """每次模型调用弹出一条脚本化的 ``AIMessage``；把它作为单个分块流式输出。

    与 ``GenericFakeChatModel`` 不同，它能扛过工具调用响应（空 content +
    tool_calls）的 ``astream``，这正是 chat 节点的流式累积所需要的。
    ``bind_tools`` 原样通过，因此用共享工具池构建的图可以原封不动地工作。
    """

    _queue: list[AIMessage] = PrivateAttr(default_factory=list)
    # 收到的模型输入录制（M6d 上下文工程测试用）。
    _received: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[AIMessage] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._queue = list(responses or [])
        self._received = []

    @property
    def received(self) -> list[list[BaseMessage]]:
        """每次模型调用收到的完整输入（诊断/断言用）。"""
        return self._received

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _next(self) -> AIMessage:
        if not self._queue:
            raise RuntimeError("ScriptedChatModel: scripted responses exhausted")
        return self._queue.pop(0)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # 注意：generations 必须是关键字参数——pydantic v2 的 BaseModel 会拒绝
        # 位置式初始化参数（ChatResult([...]) 会抛出 TypeError）。
        self._received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        self._received.append(list(messages))
        yield ChatGenerationChunk(message=_to_chunk(self._next()))

    def bind_tools(  # type: ignore[override]
        self, tools: list[BaseTool], **kwargs: Any
    ) -> ScriptedChatModel:
        return self


class ChunkedChatModel(BaseChatModel):
    """按"分块序列"流式输出每条脚本回复（A1/工具循环测试替身）。

    ``GenericFakeChatModel`` 对空 content 直接抛错且不携带
    tool_call_chunks，构造不出"一条回复分多块到达"的真实流式场景
    （OpenAI 兼容 provider 的 tool_call 参数就是跨块拆分的）。每个
    条目是一段 ``AIMessageChunk`` 序列，按序产出、整体算一次模型调用。
    """

    _batches: list[list[AIMessageChunk]] = PrivateAttr(default_factory=list)

    def __init__(self, batches: list[list[AIMessageChunk]] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._batches = [list(batch) for batch in (batches or [])]

    @property
    def _llm_type(self) -> str:
        return "chunked-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        batch = self._batches.pop(0) if self._batches else [AIMessageChunk(content="")]
        final: AIMessageChunk | None = None
        for chunk in batch:
            final = chunk if final is None else final + chunk
        # 空批次（模型无产出）也必须返回一条消息：ainvoke 契约不允许
        # 空结果；调用方用 content 判断即可。
        return ChatResult(generations=[ChatGeneration(message=final or AIMessage(content=""))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        batch = self._batches.pop(0) if self._batches else [AIMessageChunk(content="")]
        for chunk in batch:
            yield ChatGenerationChunk(message=chunk)

    def bind_tools(  # type: ignore[override]
        self, tools: list[BaseTool], **kwargs: Any
    ) -> ChunkedChatModel:
        return self


class FakeRedisService:
    """手写 Redis 替身（ADR-012 测试用）：内存 dict + TTL 记账 + 队列 Pub/Sub。

    与 ``RedisService`` 同一原语面（含键前缀与锁 token 语义），消费方
    （成本计数 / nonce / 分布式锁 / 快照缓存 / SSE 镜像）的核心测试不
    需要真实 Redis；真连语义走 integration 标记（见 test_redis_service.py）。
    """

    def __init__(
        self, *, key_prefix: str = "agent_base:", clock: Callable[[], float] | None = None
    ) -> None:
        self._prefix = key_prefix
        # 可注入时钟（TTL/续租类测试用它推演时间流逝，不打全局补丁）。
        self._clock = clock or time.monotonic
        self._data: dict[str, str] = {}
        # 键 → 过期时刻（单调时钟）；无记录 = 永不过期。
        self._expiry: dict[str, float] = {}
        # 频道 → 订阅者队列（publish 扇出）。
        self._channels: dict[str, list[asyncio.Queue[str]]] = {}
        # 令牌桶状态：键 → (tokens, 上次时间戳)。
        self._buckets: dict[str, tuple[float, float]] = {}
        # 置 True 后 ping 抛错（/health 的 error 分支与失败路径测试）。
        self.fail_ping = False
        self.closed = False

    def _k(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def _alive(self, full_key: str) -> bool:
        expire_at = self._expiry.get(full_key)
        if expire_at is not None and expire_at <= self._clock():
            self._data.pop(full_key, None)
            self._expiry.pop(full_key, None)
            return False
        return full_key in self._data

    async def ping(self) -> None:
        if self.fail_ping:
            raise RuntimeError("fake redis: ping failed (fail_ping=True)")

    async def aclose(self) -> None:
        self.closed = True

    async def get(self, key: str) -> str | None:
        full = self._k(key)
        return self._data.get(full) if self._alive(full) else None

    async def set_ex(self, key: str, value: str, *, ttl_seconds: int) -> None:
        full = self._k(key)
        self._data[full] = value
        self._expiry[full] = self._clock() + max(ttl_seconds, 0)

    async def set_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        full = self._k(key)
        if self._alive(full):
            return False
        self._data[full] = value
        self._expiry[full] = self._clock() + max(ttl_seconds, 0)
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            full = self._k(key)
            if full in self._data:
                self._data.pop(full, None)
                self._expiry.pop(full, None)
                removed += 1
        return removed

    async def compare_and_delete(self, key: str, expected: str) -> bool:
        full = self._k(key)
        if self._alive(full) and self._data.get(full) == expected:
            self._data.pop(full, None)
            self._expiry.pop(full, None)
            return True
        return False

    async def compare_and_set(
        self, key: str, expected: str, value: str, *, ttl_seconds: int
    ) -> bool:
        full = self._k(key)
        if self._alive(full) and self._data.get(full) == expected:
            self._data[full] = value
            self._expiry[full] = self._clock() + max(ttl_seconds, 0)
            return True
        return False

    async def delete_prefix(self, prefix: str) -> int:
        matched = [k for k in self._data if k.startswith(f"{self._prefix}{prefix}")]
        for full in matched:
            self._data.pop(full, None)
            self._expiry.pop(full, None)
        return len(matched)

    async def publish(self, channel: str, message: str) -> int:
        subscribers = self._channels.get(self._k(channel), [])
        for queue in list(subscribers):
            queue.put_nowait(message)
        return len(subscribers)

    async def pubsub_messages(self, channel: str) -> AsyncIterator[str]:
        full = self._k(channel)
        queue: asyncio.Queue[str] = asyncio.Queue()
        subscribers = self._channels.setdefault(full, [])
        subscribers.append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            if queue in subscribers:
                subscribers.remove(queue)

    async def acquire_lock(
        self, key: str, *, ttl_seconds: int, acquire_timeout_seconds: float
    ) -> str | None:
        token = secrets.token_hex(16)
        deadline = self._clock() + acquire_timeout_seconds
        while True:
            if await self.set_nx(key, token, ttl_seconds=ttl_seconds):
                return token
            if self._clock() >= deadline:
                return None
            await asyncio.sleep(0.001)

    async def release_lock(self, key: str, token: str) -> bool:
        full = self._k(key)
        if self._alive(full) and self._data.get(full) == token:
            self._data.pop(full, None)
            self._expiry.pop(full, None)
            return True
        return False

    async def renew_lock(self, key: str, token: str, *, ttl_seconds: int) -> bool:
        """续租（compare-and-expire）：token 匹配才刷新 TTL（对齐真实现语义）。"""
        full = self._k(key)
        if self._alive(full) and self._data.get(full) == token:
            self._expiry[full] = self._clock() + max(ttl_seconds, 0)
            return True
        return False

    async def rate_limit_allow(
        self,
        key: str,
        *,
        rate_per_second: float,
        burst: int,
        now: float,
        ttl_seconds: int,
    ) -> bool:
        """令牌桶（与 RedisService.rate_limit_allow 同语义，进程内实现）。"""
        full = self._k(key)
        tokens, ts = self._buckets.get(full, (float(burst), now))
        tokens = min(float(burst), tokens + max(0.0, now - ts) * rate_per_second)
        allowed = tokens >= 1.0
        if allowed:
            tokens -= 1.0
        self._buckets[full] = (tokens, now)
        return allowed

    def pipeline(self) -> FakeRedisPipeline:
        return FakeRedisPipeline(self)


class FakeRedisPipeline:
    """FakeRedisService 的 pipeline 替身：按顺序记录命令，execute 一次执行。"""

    def __init__(self, service: FakeRedisService) -> None:
        self._service = service
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def get(self, key: str) -> FakeRedisPipeline:
        self._ops.append(("get", (key,), {}))
        return self

    def set_ex(self, key: str, value: str, *, ttl_seconds: int) -> FakeRedisPipeline:
        self._ops.append(("set_ex", (key, value), {"ttl_seconds": ttl_seconds}))
        return self

    def set_nx(self, key: str, value: str, *, ttl_seconds: int) -> FakeRedisPipeline:
        self._ops.append(("set_nx", (key, value), {"ttl_seconds": ttl_seconds}))
        return self

    def delete(self, *keys: str) -> FakeRedisPipeline:
        self._ops.append(("delete", keys, {}))
        return self

    async def execute(self) -> list[Any]:
        results: list[Any] = []
        for name, args, kwargs in self._ops:
            results.append(await getattr(self._service, name)(*args, **kwargs))
        self._ops.clear()
        return results


# WP1 起新测试统一用 FakeRedis 这个名字（与 FakeRedisService 同一实现）。
FakeRedis = FakeRedisService


class FakeMySQLCursor:
    """aiomysql Cursor 替身：记录 execute 调用，按队列返回预置结果。"""

    def __init__(self, pool: FakeMySQLPool) -> None:
        self._pool = pool
        self.rowcount = 0
        self.lastrowid = 0
        self.closed = False
        self._result: Any = None

    async def __aenter__(self) -> FakeMySQLCursor:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    def __await__(self) -> Any:
        async def _self() -> FakeMySQLCursor:
            return self

        return _self().__await__()

    async def execute(self, sql: str, params: Any = None) -> int:
        normalized = tuple(params) if isinstance(params, (list, tuple)) else params
        self._pool.executed.append((sql, normalized))
        if self._pool.fail_execute is not None:
            raise self._pool.fail_execute
        self.rowcount = self._pool.next_rowcount
        self._result = self._pool.next_result()
        return self.rowcount

    async def executemany(self, sql: str, seq: Sequence[Any]) -> int:
        self._pool.executed.append((sql, [tuple(item) for item in seq]))
        if self._pool.fail_execute is not None:
            raise self._pool.fail_execute
        self.rowcount = len(seq)
        self._result = self._pool.next_result()
        return self.rowcount

    async def fetchone(self) -> Any:
        result = self._result
        if isinstance(result, list):
            return result[0] if result else None
        return result

    async def fetchall(self) -> list[Any]:
        result = self._result
        if isinstance(result, list):
            return list(result)
        if result is None:
            return []
        return [result]

    async def close(self) -> None:
        self.closed = True


class FakeMySQLConnection:
    """aiomysql Connection 替身：cursor / commit / rollback / ping。"""

    def __init__(self, pool: FakeMySQLPool) -> None:
        self._pool = pool
        self.closed = False

    async def __aenter__(self) -> FakeMySQLConnection:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._pool.release(self)

    def cursor(self, *args: Any, **kwargs: Any) -> FakeMySQLCursor:
        return FakeMySQLCursor(self._pool)

    async def commit(self) -> None:
        self._pool.commits += 1

    async def rollback(self) -> None:
        self._pool.rollbacks += 1

    async def ping(self, reconnect: bool = True) -> None:
        if self._pool.fail_acquire is not None:
            raise self._pool.fail_acquire

    async def close(self) -> None:
        self.closed = True


class _FakeAcquireContext:
    """``pool.acquire()`` 的异步上下文 / awaitable 双形态替身。"""

    def __init__(self, pool: FakeMySQLPool) -> None:
        self._pool = pool
        self._conn: FakeMySQLConnection | None = None

    async def __aenter__(self) -> FakeMySQLConnection:
        self._conn = await self._pool._acquire()
        return self._conn

    async def __aexit__(self, *exc: object) -> None:
        if self._conn is not None:
            await self._pool.release(self._conn)
            self._conn = None

    def __await__(self) -> Any:
        async def _acquire() -> FakeMySQLConnection:
            self._conn = await self._pool._acquire()
            return self._conn

        return _acquire().__await__()


class FakeMySQLPool:
    """手写 aiomysql Pool 替身（WP2 统一池工厂 / 池指标测试用）。

    与 ``aiomysql.Pool`` 同形：``acquire()`` 异步上下文（也支持 await）、
    ``release()``、``size`` / ``freesize`` / ``maxsize`` / ``minsize`` /
    ``waiters`` / ``closed``、``close()`` / ``wait_closed()`` / ``terminate()``。
    记录每次 execute 的 SQL 与参数；``results`` 队列按 execute 顺序弹出
    （列表 = fetchall 的行集，标量 = fetchone 的单行，None = 空）。
    """

    def __init__(self, *, maxsize: int = 10, minsize: int = 0, name: str = "fake") -> None:
        self.name = name
        self.maxsize = maxsize
        self.minsize = minsize
        self.closed = False
        self.executed: list[tuple[str, Any]] = []
        self.results: list[Any] = []
        self.commits = 0
        self.rollbacks = 0
        self.acquire_count = 0
        self.release_count = 0
        self.next_rowcount = 1
        self.fail_acquire: Exception | None = None
        self.fail_execute: Exception | None = None
        self._size = 0
        self._in_use = 0
        self._waiters = 0

    @property
    def size(self) -> int:
        return self._size

    @property
    def freesize(self) -> int:
        return max(self._size - self._in_use, 0)

    @property
    def used(self) -> int:
        return self._in_use

    @property
    def waiters(self) -> int:
        return self._waiters

    def acquire(self) -> _FakeAcquireContext:
        return _FakeAcquireContext(self)

    async def _acquire(self) -> FakeMySQLConnection:
        if self.closed:
            raise RuntimeError("fake mysql pool: pool is closed")
        if self.fail_acquire is not None:
            raise self.fail_acquire
        # 空闲连接优先复用；没有空闲且未达上限时才新建（对齐 aiomysql 池语义）。
        if self._size - self._in_use <= 0 and self._size < self.maxsize:
            self._size += 1
        self._in_use += 1
        self.acquire_count += 1
        return FakeMySQLConnection(self)

    async def release(self, conn: FakeMySQLConnection) -> None:
        if not conn.closed:
            conn.closed = True
            self._in_use = max(self._in_use - 1, 0)
            self.release_count += 1

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None

    async def terminate(self) -> None:
        self.closed = True

    def next_result(self) -> Any:
        return self.results.pop(0) if self.results else None


class FakeTaskQueue:
    """手写任务队列发布端替身（WP3 任务队列测试用）。

    与 ``TaskQueuePublisher`` 同一异步发布面：``publish(task_type, payload,
    *, headers=None, message_id=None)`` 记录到 ``published``；``close()``
    置 ``closed``。``fail_publish`` 置非 None 后 publish 抛它（驱动回退 /
    重试路径）。
    """

    def __init__(self, *, fail_publish: Exception | None = None) -> None:
        self.published: list[dict[str, Any]] = []
        self.fail_publish = fail_publish
        self.closed = False

    async def publish(
        self,
        task_type: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        message_id: str | None = None,
    ) -> str:
        if self.fail_publish is not None:
            raise self.fail_publish
        mid = message_id or f"fake-{len(self.published) + 1}"
        self.published.append(
            {
                "task_type": task_type,
                "payload": dict(payload),
                "headers": dict(headers or {}),
                "message_id": mid,
            }
        )
        return mid

    async def close(self) -> None:
        self.closed = True

    @property
    def task_types(self) -> list[str]:
        return [item["task_type"] for item in self.published]


class FakeLogQueuePublisher:
    """手写 RabbitMQ 发布端替身（ADR-015 测试用）。

    与 ``LogQueuePublisher`` 同一阻塞式接口（connect / publish / keepalive /
    close），构造签名也与 ``RabbitMqPublisher(settings)`` 一致（settings
    被忽略）。记录每次 ``publish`` 的批次；``connect_failures`` /
    ``publish_failures`` 表示**前几次**调用抛异常、之后恢复——用来驱动
    转发器的退避重连与"发送失败不丢批"路径。真连语义走 integration 标记。
    """

    def __init__(
        self,
        settings: Any = None,
        *,
        connect_failures: int = 0,
        publish_failures: int = 0,
    ) -> None:
        self.connect_calls = 0
        self.publish_calls = 0
        self.keepalive_calls = 0
        self.connect_failures = connect_failures
        self.publish_failures = publish_failures
        self.closed = False
        # 置非 None 后 keepalive 抛该异常（模拟空闲期被 broker 单方面断开）。
        self.keepalive_error: Exception | None = None
        # 每次 publish 成功送达的批次（按调用顺序）。
        self.batches: list[list[str]] = []

    def connect(self) -> None:
        self.connect_calls += 1
        if self.connect_failures > 0:
            self.connect_failures -= 1
            raise ConnectionError("fake broker: connection refused")

    def publish(self, messages: Sequence[str]) -> None:
        self.publish_calls += 1
        if self.publish_failures > 0:
            self.publish_failures -= 1
            raise ConnectionError("fake broker: publish failed")
        self.batches.append(list(messages))

    def keepalive(self) -> None:
        self.keepalive_calls += 1
        if self.keepalive_error is not None:
            raise self.keepalive_error

    def close(self) -> None:
        self.closed = True

    @property
    def shipped(self) -> list[str]:
        """按到达顺序展开的全部消息。"""
        return [line for batch in self.batches for line in batch]


class FakeMessageSource:
    """手写 RabbitMQ 消费端替身（ADR-015 消费程序测试用）。

    预置若干批消息，``fetch`` 按顺序吐出（取完回空批）；``reject_ack``
    置真后 ``ack`` 抛异常。记录 ``acked`` / ``nacked`` 的 delivery_tag。
    """

    def __init__(self, batches: Sequence[Sequence[Any]]) -> None:
        self._batches: list[list[Any]] = [list(batch) for batch in batches]
        self.acked: list[int] = []
        self.nacked: list[int] = []
        self.reject_ack = False
        self.closed = False
        self.fetch_calls = 0

    def open(self) -> None:
        self.closed = False

    def fetch(self, timeout: float) -> list[Any]:
        self.fetch_calls += 1
        return self._batches.pop(0) if self._batches else []

    def ack(self, messages: Sequence[Any]) -> None:
        if self.reject_ack:
            raise ConnectionError("fake broker: ack failed")
        self.acked.extend(m.delivery_tag for m in messages)

    def nack(self, messages: Sequence[Any]) -> None:
        self.nacked.extend(m.delivery_tag for m in messages)

    def close(self) -> None:
        self.closed = True


class MemorySink:
    """内存日志落盘替身：保存写入的行；``error`` 置非 None 后 ``write`` 抛它。"""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.error: Exception | None = None

    def write(self, lines: Sequence[str]) -> None:
        if self.error is not None:
            raise self.error
        self.lines.extend(lines)


class _AwaitableNone:
    """同步执行副作用、又可被 ``await`` 的返回值（兼容测试里的同步 close 调用）。"""

    def __await__(self) -> Any:
        if False:  # pragma: no cover - 让函数成为生成器
            yield None
        return None


class _FakeDeclareOk:
    """``queue_declare`` 返回值替身：带 message_count / consumer_count。"""

    def __init__(self, message_count: int = 0, consumer_count: int = 0) -> None:
        self.message_count = message_count
        self.consumer_count = consumer_count


class FakePlainCredentials:
    def __init__(self, username: str, password: str) -> None:
        self.username = username
        self.password = password


class FakeURLParameters:
    """AMQP URL 解析替身：只解析适配器用到的 host / port / 凭据 / vhost。"""

    def __init__(self, url: str) -> None:
        from urllib.parse import unquote, urlsplit

        parts = urlsplit(url)
        self.url = url
        self.host = parts.hostname
        self.port = parts.port or (5671 if parts.scheme == "amqps" else 5672)
        self.credentials = FakePlainCredentials(
            unquote(parts.username or "guest"), unquote(parts.password or "")
        )
        self.virtual_host = unquote(parts.path.lstrip("/")) or "/"


class FakeAioPikaMessage:
    """``aio_pika.Message`` 替身：保留适配器写入的属性。"""

    def __init__(
        self,
        body: bytes | str,
        *,
        headers: dict[str, Any] | None = None,
        content_type: str | None = None,
        delivery_mode: Any = None,
        message_id: str | None = None,
        timestamp: Any = None,
        app_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = headers
        self.content_type = content_type
        self.delivery_mode = int(delivery_mode) if delivery_mode is not None else None
        self.message_id = message_id
        self.timestamp = timestamp
        self.app_id = app_id
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeDeliveryError(Exception):
    """``aio_pika.exceptions.DeliveryError`` 替身（nack / 不可路由）。"""


class FakeAioPikaIncomingMessage:
    """``aio_pika.IncomingMessage`` 替身：ack/nack 记录到 broker。"""

    def __init__(
        self,
        broker: FakeAmqpBroker,
        channel: FakeAioPikaChannel,
        *,
        delivery_tag: int,
        body: bytes,
        headers: dict[str, Any] | None,
        message_id: str | None,
        routing_key: str,
    ) -> None:
        self.broker = broker
        self.channel = channel
        self.delivery_tag = delivery_tag
        self.body = body
        self.headers = headers
        self.message_id = message_id
        self.routing_key = routing_key
        self.processed = False

    async def ack(self, multiple: bool = False) -> None:
        if self.processed:
            raise RuntimeError("message already processed")
        self.processed = True
        self.broker.acked.append(self.delivery_tag)

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        if self.processed:
            raise RuntimeError("message already processed")
        self.processed = True
        self.broker.nacked.append((self.delivery_tag, requeue))


class FakeAmqpBroker:
    """内存 AMQP broker 替身：拓扑声明 + 队列，供 ``FakeAioPika`` 的连接/信道读写。

    行为开关（全部默认关闭）：``connect_error`` 建连抛；``channel_error``
    开信道抛；``declare_error`` 声明拓扑时抛；``nack_next`` 下一条 publish
    的 confirm 是 Nack；``withhold_confirm`` 扣住 confirm 不回（模拟确认
    超时）；``close_error`` 关连接时抛。
    """

    def __init__(self) -> None:
        self.exchanges: set[str] = set()
        # 队列名 → 声明参数。
        self.queues: dict[str, dict[str, Any]] = {}
        # (queue, exchange, routing_key)。
        self.bindings: set[tuple[str, str, str]] = set()
        # 队列名 → 尚无消费者时暂存的 (body, properties, routing_key)。
        self.backlog: dict[str, list[tuple[Any, Any, str]]] = {}
        # (exchange, routing_key, body, properties)，按发布顺序。
        self.published: list[tuple[str, str, str, Any]] = []
        self.acked: list[int] = []
        self.nacked: list[tuple[int, bool]] = []
        self.connections: list[FakeAioPikaConnection] = []
        self.prefetch: int | None = None
        self.connect_error: Exception | None = None
        self.channel_error: Exception | None = None
        self.declare_error: Exception | None = None
        self.close_error: Exception | None = None
        self.nack_next = False
        self.withhold_confirm = False
        # 队列名 → (ready, consumers)：passive declare 返回的深度（WP3 指标测试）。
        self.queue_depths: dict[str, tuple[int, int]] = {}
        # 队列名 → 消费回调（由 FakeAioPikaQueue.consume 登记）。
        self._consumers: dict[str, Callable[[FakeAioPikaIncomingMessage], Any]] = {}

    def consumer_channel(self, queue: str) -> FakeAioPikaChannel | None:
        """取正在消费该队列的那个信道（没有则 None）。"""
        for connection in self.connections:
            for channel in connection.channels:
                if queue in channel.consumers.values():
                    return channel
        return None

    async def deliver(self, queue: str, body: Any, properties: Any, routing_key: str) -> None:
        """把一条消息投给该队列的消费者；没有消费者就留在 backlog 里。"""
        payload = body.encode("utf-8") if isinstance(body, str) else body
        consumer = self._consumers.get(queue)
        if consumer is None:
            self.backlog.setdefault(queue, []).append((payload, properties, routing_key))
            return
        channel = self.consumer_channel(queue)
        if channel is None:
            return
        channel._seq += 1
        headers = getattr(properties, "headers", None) if properties is not None else None
        message_id = getattr(properties, "message_id", None) if properties is not None else None
        incoming = FakeAioPikaIncomingMessage(
            self,
            channel,
            delivery_tag=channel._seq,
            body=payload,
            headers=headers,
            message_id=message_id,
            routing_key=routing_key,
        )
        await consumer(incoming)


class FakeAioPikaExchange:
    """``aio_pika.Exchange`` 替身：publish 等 confirm 并投递到绑定队列。"""

    def __init__(self, broker: FakeAmqpBroker, channel: FakeAioPikaChannel, name: str) -> None:
        self.broker = broker
        self.channel = channel
        self.name = name

    async def publish(
        self,
        message: FakeAioPikaMessage,
        routing_key: str,
        *,
        mandatory: bool = True,
        immediate: bool = False,
        timeout: Any = None,
    ) -> None:
        if self.broker.withhold_confirm:
            await asyncio.sleep(float(timeout) if timeout is not None else 0.05)
            raise TimeoutError("publisher confirm withheld")
        if self.broker.nack_next:
            self.broker.nack_next = False
            raise FakeDeliveryError("broker nacked the publish")
        body = message.body
        body_text = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else str(body)
        self.broker.published.append((self.name, routing_key, body_text, message))
        if self.name == "":
            if routing_key in self.broker.queues or routing_key in self.broker._consumers:
                await self.broker.deliver(routing_key, body, message, routing_key)
            return
        for bound_queue, bound_exchange, bound_key in list(self.broker.bindings):
            if (bound_exchange, bound_key) == (self.name, routing_key):
                await self.broker.deliver(bound_queue, body, message, routing_key)


class FakeAioPikaQueue:
    """``aio_pika.Queue`` 替身：声明、绑定、消费与积压回放。"""

    def __init__(
        self,
        broker: FakeAmqpBroker,
        channel: FakeAioPikaChannel,
        name: str,
        declaration_result: _FakeDeclareOk | None = None,
    ) -> None:
        self.broker = broker
        self.channel = channel
        self.name = name
        self.declaration_result = declaration_result or _FakeDeclareOk()

    async def declare(self, timeout: Any = None) -> _FakeDeclareOk:
        return self.declaration_result

    async def bind(
        self,
        exchange: Any,
        routing_key: str | None = None,
        *,
        arguments: Any = None,
        timeout: Any = None,
    ) -> None:
        exchange_name = getattr(exchange, "name", str(exchange))
        self.channel.declared_binds.append((self.name, exchange_name, routing_key))
        self.broker.bindings.add((self.name, exchange_name, routing_key or ""))

    async def consume(
        self,
        callback: Callable[[FakeAioPikaIncomingMessage], Any],
        no_ack: bool = False,
        exclusive: bool = False,
        arguments: Any = None,
        consumer_tag: str | None = None,
        timeout: Any = None,
    ) -> str:
        self.channel._tags += 1
        tag = consumer_tag or f"ctag-{self.channel._tags}"
        self.channel.consumers[tag] = self.name
        self.broker._consumers[self.name] = callback
        backlog = self.broker.backlog.get(self.name, [])
        while backlog:
            body, properties, routing_key = backlog.pop(0)
            await self.broker.deliver(self.name, body, properties, routing_key)
        return tag

    async def cancel(self, consumer_tag: str | None = None) -> None:
        if consumer_tag is not None:
            self.channel.consumers.pop(consumer_tag, None)


class FakeAioPikaChannel:
    """``aio_pika.Channel`` 替身（异步、单事件循环）。"""

    def __init__(self, broker: FakeAmqpBroker, connection: FakeAioPikaConnection) -> None:
        self.broker = broker
        self.connection = connection
        self.closed = False
        self.publisher_confirms = True
        self.declared_exchanges: list[tuple[str, str, dict[str, Any]]] = []
        self.declared_queues: list[tuple[str, dict[str, Any]]] = []
        self.declared_binds: list[tuple[str, str, str | None]] = []
        self.deleted_queues: list[str] = []
        # 消费者标签 → 队列名。
        self.consumers: dict[str, str] = {}
        self._seq = 0
        self._tags = 0

    def __await__(self) -> Any:
        if False:  # pragma: no cover
            yield None
        return self

    async def declare_exchange(
        self,
        name: str,
        type: str = "direct",
        *,
        durable: bool = False,
        auto_delete: bool = False,
        internal: bool = False,
        passive: bool = False,
        arguments: Any = None,
        timeout: Any = None,
    ) -> FakeAioPikaExchange:
        if self.broker.declare_error is not None:
            raise self.broker.declare_error
        self.declared_exchanges.append((name, type, {"durable": durable}))
        self.broker.exchanges.add(name)
        return FakeAioPikaExchange(self.broker, self, name)

    async def declare_queue(
        self,
        name: str,
        *,
        durable: bool = False,
        exclusive: bool = False,
        passive: bool = False,
        auto_delete: bool = False,
        arguments: Any = None,
        timeout: Any = None,
    ) -> FakeAioPikaQueue:
        if self.broker.declare_error is not None:
            raise self.broker.declare_error
        if passive:
            ready, consumers = self.broker.queue_depths.get(name, (0, 0))
            return FakeAioPikaQueue(self.broker, self, name, _FakeDeclareOk(ready, consumers))
        record: dict[str, Any] = {"durable": durable}
        if arguments is not None:
            record["arguments"] = arguments
        self.declared_queues.append((name, record))
        self.broker.queues[name] = record
        self.broker.backlog.setdefault(name, [])
        return FakeAioPikaQueue(self.broker, self, name)

    async def get_exchange(self, name: str, *, ensure: bool = True) -> FakeAioPikaExchange:
        if ensure and name and name not in self.broker.exchanges:
            raise ConnectionError(f"exchange {name!r} not found")
        return FakeAioPikaExchange(self.broker, self, name)

    async def set_qos(
        self,
        prefetch_count: int = 0,
        prefetch_size: int = 0,
        global_: bool = False,
        timeout: Any = None,
        all_channels: bool | None = None,
    ) -> None:
        self.broker.prefetch = prefetch_count

    def close(self, exc: Any = None) -> _AwaitableNone:
        self.closed = True
        if self.broker.close_error is not None:
            raise self.broker.close_error
        return _AwaitableNone()

    @property
    def is_closed(self) -> bool:
        return self.closed

    @property
    def is_open(self) -> bool:
        return not self.closed


class FakeAioPikaConnection:
    """``aio_pika.Connection`` 替身。"""

    def __init__(self, url: str, timeout: Any = None, *, broker: FakeAmqpBroker) -> None:
        if broker.connect_error is not None:
            raise broker.connect_error
        self.url = url
        self.parameters = FakeURLParameters(url)
        self.broker = broker
        self.channels: list[FakeAioPikaChannel] = []
        self.closed = False
        broker.connections.append(self)

    def channel(
        self, publisher_confirms: bool = True, on_return_raises: bool = False
    ) -> FakeAioPikaChannel:
        if self.broker.channel_error is not None:
            raise self.broker.channel_error
        channel = FakeAioPikaChannel(self.broker, self)
        channel.publisher_confirms = publisher_confirms
        self.channels.append(channel)
        return channel

    @property
    def is_closed(self) -> bool:
        return self.closed

    @property
    def is_open(self) -> bool:
        return not self.closed

    def close(self, exc: Any = None) -> _AwaitableNone:
        self.closed = True
        if self.broker.close_error is not None:
            raise self.broker.close_error
        return _AwaitableNone()


class FakeAioPika:
    """``aio_pika`` 模块的手写替身（ADR-015/017 适配器测试用，不碰网络）。"""

    class DeliveryMode:
        TRANSIENT = 1
        PERSISTENT = 2

    exceptions = SimpleNamespace(
        DeliveryError=FakeDeliveryError,
        PublishError=FakeDeliveryError,
    )
    Message = FakeAioPikaMessage

    def __init__(self, broker: FakeAmqpBroker) -> None:
        self.broker = broker

    async def connect(
        self, url: str, *, timeout: Any = None, **kwargs: Any
    ) -> FakeAioPikaConnection:
        return FakeAioPikaConnection(url, timeout=timeout, broker=self.broker)

    async def connect_robust(
        self, url: str, *, timeout: Any = None, **kwargs: Any
    ) -> FakeAioPikaConnection:
        return await self.connect(url, timeout=timeout, **kwargs)


class FakePlanStore:
    """plan_snapshots 旁路表替身（miner 候选级续跑测试用）。

    与 CoreStore 的 save_plan/get_plan 同形；记录每次 save 便于断言
    "逐候选落表"的节奏。
    """

    def __init__(self) -> None:
        self._plans: dict[str, dict[str, Any]] = {}
        self.save_count = 0

    async def save_plan(
        self,
        *,
        thread_id: str,
        module: str,
        tasks: list[dict[str, Any]],
        cursor: int,
        replans: int,
    ) -> None:
        self.save_count += 1
        self._plans[thread_id] = {
            "thread_id": thread_id,
            "module": module,
            "tasks": [dict(t) for t in tasks],
            "cursor": cursor,
            "replans": replans,
        }

    async def get_plan(self, thread_id: str) -> dict[str, Any] | None:
        plan = self._plans.get(thread_id)
        return dict(plan) if plan is not None else None

    async def delete_plan(self, thread_id: str) -> None:
        self._plans.pop(thread_id, None)


class CancellableChatModel(BaseChatModel):
    """挂起直到被取消；记录取消是否到达了模型。

    供 SSE 取消测试使用：如果客户端断开没有被传播，``cancelled`` 会一直
    为 False，测试就会失败。
    """

    cancelled: bool = False

    @property
    def _llm_type(self) -> str:
        return "cancellable-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        try:
            await asyncio.sleep(10)
            yield ChatGenerationChunk(message=AIMessageChunk(content="late"))
        except asyncio.CancelledError:
            self.cancelled = True
            raise
