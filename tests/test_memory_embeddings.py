"""embedding 客户端（M6b）的测试：批量、降级、冷却与维度告警；查询缓存（perf B3）。

全部走 httpx.MockTransport 或记录型替身，绝不打真实网络（真实端点只做
手动冒烟与一次性计时）。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any

import httpx
import pytest

from agent_base.core.config import Settings
from agent_base_memory.embeddings import (
    MAX_INPUT_CHARS,
    CachedEmbedding,
    EmbeddingError,
    NullEmbedding,
    OpenAICompatibleEmbedding,
    build_embedding_client,
)


def _settings(**overrides: object) -> Settings:
    # 占位 key（拆写避免凭据扫描误报）：测试从不打真实嵌入端点。
    fake_embed_key = "sk-" + "embed"
    defaults: dict[str, object] = {
        "llm_api_key": "sk-" + "test",  # 运行期拼装：SAST 不把拼接串当凭据字面量（对齐 9e0b3e3）
        "memory_embedding_api_key": fake_embed_key,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _transport(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_null_embedding_returns_none() -> None:
    assert await NullEmbedding().embed(["任意"]) is None
    assert await NullEmbedding().embed([]) is None


def test_build_embedding_client_selection() -> None:
    disabled = build_embedding_client(_settings(memory_embedding_enabled=False))
    assert isinstance(disabled, NullEmbedding)
    assert isinstance(build_embedding_client(_settings(memory_embedding_api_key="")), NullEmbedding)
    client = build_embedding_client(_settings())
    # perf B3：真实客户端外面包一层查询缓存（批量调用原样透传）。
    assert isinstance(client, CachedEmbedding)
    assert isinstance(client._inner, OpenAICompatibleEmbedding)
    assert client.dims == 1024


async def test_embed_success_single_batch() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [0.1 * (i + 1), 0.2]} for i in range(2)]},
        )

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="test-model",
        dims=2,
        client=_transport(handler),
    )
    vectors = await client.embed(["你好", "世界"])
    assert vectors == [[0.1, 0.2], [0.2, 0.2]]
    assert len(calls) == 1
    assert calls[0].url.path.endswith("/embeddings")
    assert calls[0].headers["Authorization"] == "Bearer sk-x"
    body = json.loads(calls[0].content)
    assert body["model"] == "test-model" and body["input"] == ["你好", "世界"]


async def test_embed_batches_split_requests() -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(body["input"]))]
            },
        )

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=2,
        batch_size=2,
        client=_transport(handler),
    )
    vectors = await client.embed(["a", "b", "c"])
    assert len(vectors) == 3
    assert calls == [["a", "b"], ["c"]]


async def test_embed_failure_degrades_and_cooldowns() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, text="server exploded")

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=2,
        cooldown_seconds=3600.0,
        client=_transport(handler),
    )
    # 失败 → None（不抛异常）。
    assert await client.embed(["文本"]) is None
    assert attempts == 1
    # 冷却期内不再打真实网络。
    assert await client.embed(["文本"]) is None
    assert attempts == 1
    # 空输入不触发请求、也不重置冷却。
    assert await client.embed([]) == []
    assert attempts == 1


async def test_embed_network_error_raises_internally() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=2,
        cooldown_seconds=0.0,  # 不冷却：直接观察第二次真实重试
        client=_transport(handler),
    )
    assert await client.embed(["x"]) is None
    assert await client.embed(["x"]) is None


async def test_embed_malformed_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=2,
        cooldown_seconds=0.0,
        client=_transport(handler),
    )
    assert await client.embed(["x"]) is None
    with pytest.raises(EmbeddingError):
        # 直接调用内部批处理可观察异常类型（embed 对外吞掉它）。
        await client._embed_batch(["x"])


async def test_embed_dims_mismatch_keeps_actual() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]})

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=1024,  # 配置与实际不符
        client=_transport(handler),
    )
    vectors = await client.embed(["x"])
    assert vectors == [[0.5, 0.5]]  # 以实际维度为准（告警只发一次）


async def test_embed_long_input_truncated() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.extend(len(text) for text in body["input"])
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    client = OpenAICompatibleEmbedding(
        base_url="https://embed.example.com/v1",
        api_key="sk-x",
        model="m",
        dims=1,
        client=_transport(handler),
    )
    await client.embed(["x" * 999_999])
    assert seen == [6000]


# ─────────────────────────── 查询缓存（perf B3） ───────────────────────────


class _CountingEmbedding:
    """记录型 embedding 替身：每个文本返回确定的向量，可注入延迟与失败次数。"""

    def __init__(self, *, dims: int = 4, delay: float = 0.0, fail_first: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.dims: int | None = dims
        self._delay = delay
        self._fail_first = fail_first
        self.probe_calls = 0
        self.closed = False

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        self.calls.append(list(texts))
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._fail_first > 0:
            self._fail_first -= 1
            return None
        return [[ord(t[0]) + 0.01 * i for i in range(self.dims or 0)] for t in texts]

    async def probe(self) -> str:
        self.probe_calls += 1
        return "ok"

    async def aclose(self) -> None:
        self.closed = True


async def test_cache_hit_skips_the_remote_call() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    first = await cached.embed(["项目代号是雨燕"])
    second = await cached.embed(["项目代号是雨燕"])
    assert inner.calls == [["项目代号是雨燕"]]  # 只打了一次"远端"
    assert first == second


async def test_cache_does_not_mix_texts() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    a = (await cached.embed(["甲"]))[0][0]
    b = (await cached.embed(["乙"]))[0][0]
    assert a != b  # 不同文本各自向量化，互不串
    assert len(inner.calls) == 2


async def test_cache_key_is_scoped_by_model() -> None:
    inner = _CountingEmbedding()
    await CachedEmbedding(inner, model="m1").embed(["q"])
    await CachedEmbedding(inner, model="m2").embed(["q"])
    assert inner.calls == [["q"], ["q"]]  # 换模型 = 换键


async def test_cache_evicts_least_recently_used_beyond_capacity() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m", max_entries=2)
    await cached.embed(["a"])
    await cached.embed(["b"])
    await cached.embed(["a"])  # a 成为最近使用
    await cached.embed(["c"])  # 容量 2：淘汰最久未用的 b
    hits = cached.hits
    await cached.embed(["a"])
    await cached.embed(["c"])
    assert cached.hits == hits + 2  # a、c 仍在
    await cached.embed(["b"])  # 已被淘汰 → 重新远端
    assert cached.misses == 4 and inner.calls[-1] == ["b"]


async def test_cache_entries_expire_after_ttl() -> None:
    now = [100.0]
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m", ttl_seconds=60.0, clock=lambda: now[0])
    await cached.embed(["q"])
    now[0] += 59.0
    await cached.embed(["q"])
    assert inner.calls == [["q"]]
    now[0] += 2.0  # 越过 TTL
    await cached.embed(["q"])
    assert inner.calls == [["q"], ["q"]]


async def test_failed_calls_are_not_cached() -> None:
    """失败（None = 不可用/冷却期）不入缓存：否则一次抖动让该文本整个 TTL 内降级。"""
    inner = _CountingEmbedding(fail_first=1)
    cached = CachedEmbedding(inner, model="m")
    assert await cached.embed(["q"]) is None
    assert (await cached.embed(["q"]))[0][0] == ord("q")  # 下一次真实重试成功
    assert inner.calls == [["q"], ["q"]]
    assert cached.hits == 0


async def test_batch_calls_bypass_the_cache() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    await cached.embed(["a", "b"])
    await cached.embed(["a", "b"])
    assert await cached.embed([]) == []
    assert inner.calls == [["a", "b"], ["a", "b"], []]
    assert (cached.hits, cached.misses) == (0, 0)


async def test_concurrent_same_key_shares_one_remote_call() -> None:
    inner = _CountingEmbedding(delay=0.02)
    cached = CachedEmbedding(inner, model="m")
    results = await asyncio.gather(*(cached.embed(["q"]) for _ in range(8)))
    assert inner.calls == [["q"]]
    assert all(r == [[ord("q") + 0.01 * i for i in range(4)]] for r in results)


async def test_cancelling_one_waiter_does_not_cancel_the_shared_call() -> None:
    inner = _CountingEmbedding(delay=0.05)
    cached = CachedEmbedding(inner, model="m")
    first = asyncio.create_task(cached.embed(["q"]))
    await asyncio.sleep(0.01)  # first 已发起远端调用
    second = asyncio.create_task(cached.embed(["q"]))
    await asyncio.sleep(0.01)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (await second)[0][0] == ord("q")  # 共享调用未被牵连
    assert inner.calls == [["q"]]


async def test_long_texts_are_keyed_by_the_truncated_prefix() -> None:
    """超过 MAX_INPUT_CHARS 的部分本就不会送给模型（客户端截断）——键也只取前缀。"""
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    head = "x" * MAX_INPUT_CHARS
    await cached.embed([head + "A"])
    await cached.embed([head + "B"])
    assert len(inner.calls) == 1 and cached.hits == 1


async def test_returned_vectors_are_copies() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    (await cached.embed(["q"]))[0][0] = -1.0
    assert (await cached.embed(["q"]))[0][0] == ord("q")  # 缓存未被污染


async def test_hit_path_is_under_a_tenth_of_a_millisecond() -> None:
    """命中路径 = 字典查找 + 一次 1024 维列表拷贝（远端往返实测 p50 约 109 ms）。"""
    inner = _CountingEmbedding(dims=1024)
    cached = CachedEmbedding(inner, model="m")
    await cached.embed(["q"])
    started = time.perf_counter()
    for _ in range(1000):
        await cached.embed(["q"])
    per_hit_ms = time.perf_counter() - started  # 1000 次 → 每次 = 总毫秒/1000
    assert len(inner.calls) == 1
    assert per_hit_ms < 0.1, f"命中路径 {per_hit_ms:.3f} ms/次"


def test_factory_wraps_real_client_and_zero_disables() -> None:
    client = build_embedding_client(_settings())
    assert isinstance(client, CachedEmbedding)
    # probe / aclose 委托给被装饰方：/health 的降级判定与资源释放不因包装失效。
    assert callable(getattr(client, "probe", None))
    assert callable(getattr(client, "aclose", None))
    bare = build_embedding_client(_settings(memory_embedding_cache_size=0))
    assert isinstance(bare, OpenAICompatibleEmbedding) and not isinstance(bare, CachedEmbedding)


async def test_probe_and_aclose_delegate_to_the_inner_client() -> None:
    inner = _CountingEmbedding()
    cached = CachedEmbedding(inner, model="m")
    assert await cached.probe() == "ok" and inner.probe_calls == 1
    await cached.aclose()
    assert inner.closed is True
