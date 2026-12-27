"""语义向量客户端（M6b）：openai 兼容 /embeddings + 关键词降级。

对话 LLM（如 DeepSeek）与 embedding 服务是两套独立配置：默认指向
硅基流动（``https://api.siliconflow.cn/v1``，BAAI/bge-m3，1024 维，
中英双语）。降级链（enterprise 语义）：

- ``MEMORY_EMBEDDING_API_KEY`` 未配置 → ``NullEmbedding``，检索退化为
  BM25 关键词 + 时间衰减 + 显著度，其余功能不受影响；
- 调用失败（网络/HTTP/响应异常）→ 本次返回 ``None`` 并进入短暂冷却
  （默认 60s 内不再打真实网络），之后自动恢复——一个挂掉的 embedding
  端点绝不能拖垮对话主流程，也不能被每个请求反复重试打爆。

``embed`` 因此**不抛异常**：返回 ``None`` 即"当前不可用"，调用方据此
走无向量路径。
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx

from agent_base.core import redis_keys
from agent_base.extensions.metrics import CACHE_METRICS

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# 单条输入的字符封顶：bge-m3 的窗口是 8192 token，超长文本截断即可
# （记忆与文档分块的正常长度远小于此；截断是防御而非常规路径）。
MAX_INPUT_CHARS = 6000

# 请求体/响应体的日志截断长度：绝不让 embedding 原文或整包响应进日志。
_LOG_BODY_LIMIT = 200


class EmbeddingError(RuntimeError):
    """embedding 调用失败（网络/HTTP/响应异常）；由客户端内部捕获并降级。"""


@runtime_checkable
class EmbeddingClient(Protocol):
    """embedding 客户端的最小接口。"""

    #: 已配置/已知的向量维度；None 表示不向量化（NullEmbedding）。
    dims: int | None

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None: ...


class NullEmbedding:
    """不向量化：embedding 未配置时的常驻实现，检索走关键词路径。"""

    dims: int | None = None

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        return None


class OpenAICompatibleEmbedding:
    """openai 兼容 /embeddings 端点客户端（硅基流动/智谱/自建均可）。

    失败冷却：一次失败后 ``cooldown_seconds`` 内的调用直接返回 None，
    不打真实网络——避免半死不活的端点把每轮对话都拖慢一个超时周期。
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dims: int,
        batch_size: int = 16,
        timeout_seconds: float = 10.0,
        cooldown_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self.dims: int | None = dims
        self._batch_size = max(1, batch_size)
        self._timeout_seconds = timeout_seconds
        self._cooldown_seconds = cooldown_seconds
        self._client = client
        self._owns_client = client is None
        self._blocked_until = 0.0
        self._dims_warned = False
        self._probe_result: tuple[float, str] | None = None

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_seconds)
        return self._client

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        """向量化一组文本；失败返回 None（含冷却期内的快速返回）。"""
        if not texts:
            return []
        if time.monotonic() < self._blocked_until:
            return None
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = [t[:MAX_INPUT_CHARS] for t in texts[start : start + self._batch_size]]
                vectors.extend(await self._embed_batch(batch))
        except EmbeddingError as exc:
            self._blocked_until = time.monotonic() + self._cooldown_seconds
            logger.warning(
                "memory: embedding 不可用，%ss 内走关键词降级：%s", self._cooldown_seconds, exc
            )
            return None
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        client = await self._http()
        try:
            response = await client.post(
                f"{self._base_url}/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": batch, "encoding_format": "float"},
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"网络错误：{type(exc).__name__}") from exc
        if response.status_code != 200:
            raise EmbeddingError(f"HTTP {response.status_code}：{response.text[:_LOG_BODY_LIMIT]}")
        try:
            payload: dict[str, Any] = response.json()
            data = payload["data"]
        except (ValueError, KeyError) as exc:
            raise EmbeddingError(f"响应格式异常：{response.text[:_LOG_BODY_LIMIT]}") from exc
        if not isinstance(data, list) or len(data) != len(batch):
            raise EmbeddingError(
                f"响应条数不符：期望 {len(batch)}，实际"
                f" {len(data) if isinstance(data, list) else '非列表'}"
            )
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors: list[list[float]] = []
        for item in ordered:
            vector = item.get("embedding")
            if not isinstance(vector, list):
                raise EmbeddingError("响应缺少 embedding 数组")
            self._check_dims(len(vector))
            vectors.append([float(x) for x in vector])
        return vectors

    def _check_dims(self, actual: int) -> None:
        """配置维度与实际不符只告警一次：以实际维度为准（逐行记录）。"""
        if self.dims is not None and actual != self.dims and not self._dims_warned:
            self._dims_warned = True
            logger.warning(
                "memory: embedding 维度与配置不符（配置 %s，实际 %s）——"
                "历史向量如与新维度混存将无法做余弦相似，建议清库重建",
                self.dims,
                actual,
            )

    async def probe(self) -> str:
        """轻量可达性探测（/health 用，锐评 #19）。

        与 LLM 探活同一语义：任何 HTTP 应答都算 ok（网络可达即证明），
        配额/鉴权不属于健康判定。结果缓存 60s——/health 会被负载均衡
        轮询，不能每次都打真实网络。
        """
        now = time.monotonic()
        if self._probe_result is not None and now - self._probe_result[0] < 60.0:
            return self._probe_result[1]
        status = "error"
        try:
            client = await self._http()
            await client.get(
                f"{self._base_url}/models",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout_seconds,
            )
            status = "ok"
        except httpx.HTTPError:
            logger.warning("memory: embedding 端点探活失败 %s", self._base_url)
        self._probe_result = (now, status)
        return status

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None


# 单条查询向量的缓存 TTL（秒）：嵌入模型不变时同文本向量不变，TTL 只防
# 提供方静默更换模型版本。1 小时内同一会话的重复查询（召回、工具路由、
# few-shot、画像）全部命中。
EMBEDDING_CACHE_TTL_SECONDS = 3600.0


class CachedEmbedding:
    """单条查询向量的有界 LRU + TTL 缓存（perf B3），装饰任意 ``EmbeddingClient``。

    ``embed`` 的调用点全部传列表、「单条」是 ``[x]`` 包裹——其中查询侧
    （召回 / 工具路由 / few-shot / 画像）每次对话逐条远端调用，本机实测
    单条往返 p50 约 109 ms（10 次真实调用）；而同一用户的提问、工具描述
    与画像文本大量重复。**只缓存 ``len(texts) == 1`` 的调用**；摄取/建
    索引的批量调用原样透传（一次性文本，缓存无益还占位）。

    - 键 = ``(model, sha256(text[:MAX_INPUT_CHARS]))``：键里不落原文。
    - 失败不缓存：底层返回 ``None``（不可用/冷却期）不入缓存，冷却期后
      仍会真实重试——否则一次抖动让该文本在整个 TTL 内降级。
    - 并发去重：同键进行中的调用共享同一个任务（一个等待方被取消不
      影响其他等待方）。
    - 有界 LRU：超容量淘汰最久未用；TTL 到期即失效。模型切换需重启，
      重启即清空。
    - 其余属性（``probe`` / ``aclose`` …）委托给被装饰方：/health 的
      降级判定与资源释放不因包装而失效。
    """

    def __init__(
        self,
        inner: EmbeddingClient,
        *,
        model: str,
        max_entries: int = 2048,
        ttl_seconds: float = EMBEDDING_CACHE_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
        redis: Any = None,
        redis_ttl_seconds: float = EMBEDDING_CACHE_TTL_SECONDS,
    ) -> None:
        self._inner = inner
        self._model = model
        self._max_entries = max(1, max_entries)
        self._ttl = ttl_seconds
        self._clock = clock or time.monotonic
        # key -> (过期时刻, 向量)；OrderedDict 按最近使用排序（末尾最新）。
        self._entries: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[list[float] | None]] = {}
        # Redis 二级缓存（WP1 条目 31/111）：多 worker 共享命中；故障回退本地。
        self._redis = redis
        self._redis_ttl = redis_ttl_seconds
        self.redis_hits = 0
        self.redis_misses = 0
        self.redis_errors = 0
        # 协议要求的维度属性：取被装饰方构造时的值（其 dims 只在配置时
        # 确定，_check_dims 对实际维度不符只告警、不改写）。
        self.dims: int | None = inner.dims
        self.hits = 0
        self.misses = 0

    def __getattr__(self, name: str) -> Any:
        # 未在本类定义的属性（probe / aclose / …）委托给被装饰方；被装饰方
        # 也没有时照常抛 AttributeError（getattr(..., default) 语义不变）。
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        if len(texts) != 1:
            return await self._inner.embed(texts)
        text = texts[0][:MAX_INPUT_CHARS]
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = f"{self._model}:{digest}"
        cached = self._entries.get(key)
        if cached is not None:
            expires_at, cached_vector = cached
            if self._clock() < expires_at:
                self._entries.move_to_end(key)
                self.hits += 1
                CACHE_METRICS.hit("embedding")
                return [list(cached_vector)]  # 副本：调用方改返回值不污染缓存
            del self._entries[key]  # 过期
        lock_key: str | None = None
        if self._redis is not None:
            redis_vector = await self._redis_get(digest)
            if redis_vector is not None:
                self._store_local(key, redis_vector)
                self.hits += 1
                CACHE_METRICS.hit("embedding")
                return [list(redis_vector)]
            # 防击穿（条目 39）：抢重建锁；拿不到则短暂等待其他实例回填。
            lock_key = redis_keys.embedding_lock(digest)
            acquired = False
            lock_error = False
            try:
                acquired = await self._redis.set_nx(lock_key, "1", ttl_seconds=10)
            except Exception:
                lock_error = True
                self.redis_errors += 1
                CACHE_METRICS.error("embedding")
                logger.warning("memory: Redis embedding 重建锁失败（直接回源）", exc_info=True)
            if not acquired:
                lock_key = None
                # 只有健康锁冲突才轮询等待；Redis 不可用时直接回源，避免
                # 每次读都等满 socket timeout 拖慢检索。
                if not lock_error:
                    for _ in range(5):
                        await asyncio.sleep(0.05)
                        errors_before = self.redis_errors
                        waited_vector = await self._redis_get(digest)
                        if self.redis_errors > errors_before:
                            break
                        if waited_vector is not None:
                            self._store_local(key, waited_vector)
                            self.hits += 1
                            CACHE_METRICS.hit("embedding")
                            return [list(waited_vector)]
        self.misses += 1
        CACHE_METRICS.miss("embedding")
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(self._fetch(key, digest, text, lock_key))
            self._inflight[key] = task
            task.add_done_callback(functools.partial(self._forget, key))
        # shield：直接 await 任务时，取消一个等待方会连带取消它正在等待的
        # 任务（Task.cancel 取消的是 _fut_waiter）——共享的远端调用就被
        # 第一个等待方的取消牵连了。经 shield 等待，取消只落在各自的
        # 外层 future 上，共享调用跑完并入缓存。
        fetched = await asyncio.shield(task)
        return None if fetched is None else [list(fetched)]

    def _forget(self, key: str, done: asyncio.Task[list[float] | None]) -> None:
        """进行中登记在任务结束后撤掉（成功、失败、取消都一样）。"""
        self._inflight.pop(key, None)

    def _store_local(self, key: str, vector: list[float]) -> None:
        self._entries[key] = (self._clock() + self._ttl, vector)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    async def _redis_get(self, digest: str) -> list[float] | None:
        assert self._redis is not None
        try:
            raw = await self._redis.get(redis_keys.embedding(self._model, digest))
        except Exception:
            self.redis_errors += 1
            CACHE_METRICS.error("embedding")
            logger.warning("memory: Redis embedding 缓存读取失败（回退本地/远端）", exc_info=True)
            return None
        if not raw:
            self.redis_misses += 1
            return None
        try:
            parsed = json.loads(raw)
            vector = [float(x) for x in parsed]
        except (TypeError, ValueError):
            return None
        if not vector:
            return None
        self.redis_hits += 1
        return vector

    async def _store_redis(self, digest: str, vector: list[float]) -> None:
        if self._redis is None:
            return
        # TTL ±10% 抖动（条目 40）：避免多实例整点集中过期。
        ttl = max(1, int(self._redis_ttl * (0.9 + 0.2 * random.random())))
        try:
            await self._redis.set_ex(
                redis_keys.embedding(self._model, digest),
                json.dumps(vector),
                ttl_seconds=ttl,
            )
        except Exception:
            self.redis_errors += 1
            CACHE_METRICS.error("embedding")
            logger.warning("memory: Redis embedding 缓存写回失败（下轮重建）", exc_info=True)

    async def _fetch(
        self, key: str, digest: str, text: str, lock_key: str | None = None
    ) -> list[float] | None:
        try:
            try:
                vectors = await self._inner.embed([text])
            except Exception:
                # 契约上 embed 不抛；万一抛了也只降级，不把异常留给共享任务。
                logger.warning("memory: embedding 调用异常（不入缓存）", exc_info=True)
                return None
            if not vectors or vectors[0] is None:
                return None  # 失败/不可用：不入缓存
            vector = vectors[0]
            self._store_local(key, vector)
            await self._store_redis(digest, vector)
            return vector
        finally:
            if lock_key is not None and self._redis is not None:
                try:
                    await self._redis.delete(lock_key)
                except Exception:
                    logger.warning("memory: embedding 重建锁释放失败（TTL 兜底）", exc_info=True)


def build_embedding_client(settings: Settings, *, redis: Any = None) -> EmbeddingClient:
    """按 settings 装配 embedding 客户端：未启用/未配 key 一律降级。

    ``redis``（WP1 条目 31/111）：在场时 ``CachedEmbedding`` 增加 Redis 二级
    缓存（多 worker 共享命中，故障回退本地 LRU）。
    """
    if not settings.memory.embedding_enabled:
        logger.info("memory: 语义检索已禁用（MEMORY_EMBEDDING_ENABLED=false）")
        return NullEmbedding()
    api_key = settings.memory.embedding_api_key.get_secret_value().strip()
    if not api_key:
        logger.info("memory: 未配置 MEMORY_EMBEDDING_API_KEY，检索走关键词降级")
        return NullEmbedding()
    client = OpenAICompatibleEmbedding(
        base_url=settings.memory.embedding_base_url,
        api_key=api_key,
        model=settings.memory.embedding_model,
        dims=settings.memory.embedding_dims,
        batch_size=settings.memory.embedding_batch_size,
        timeout_seconds=settings.memory.embedding_timeout_seconds,
    )
    cache_size = settings.memory.embedding_cache_size
    if cache_size <= 0:
        return client
    return CachedEmbedding(
        client,
        model=settings.memory.embedding_model,
        max_entries=cache_size,
        redis=redis,
    )


__all__ = [
    "EMBEDDING_CACHE_TTL_SECONDS",
    "MAX_INPUT_CHARS",
    "CachedEmbedding",
    "EmbeddingClient",
    "EmbeddingError",
    "NullEmbedding",
    "OpenAICompatibleEmbedding",
    "build_embedding_client",
]
