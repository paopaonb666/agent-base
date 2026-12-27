"""Redis 键命名规范（WP1 条目 38）：集中定义逻辑键与 TTL 口径。

所有键由 ``RedisService`` 统一拼接 ``REDIS_KEY_PREFIX``；调用方只使用
这里的函数，不散落硬编码前缀。键空间与 TTL 约定：

| 函数 | 逻辑键 | 用途 | TTL |
| --- | --- | --- | --- |
| ``nonce`` | ``nonce:{user_id}:{nonce}`` | 防重放 nonce | 2×重放窗口 |
| ``run_lock`` | ``lock:run:{thread_id}`` | 同线程运行互斥 | 60s（TTL/3 续租） |
| ``tree_lock`` | ``lock:tree:{thread_id}`` | 消息树写锁 | 60s（TTL/3 续租） |
| ``capture_lock`` | ``lock:capture:{user_id}`` | 记忆捕获串行锁 | 捕获锁 TTL |
| ``scheduler_lock`` | ``lock:{name}`` | 调度任务全局锁 | 任务 TTL |
| ``snapshot`` | ``snap:{thread_id}/{user_id}/{agent_id}`` | 冻结注入段缓存 | 快照 TTL |
| ``sse_channel`` | ``sse:{thread_id}`` | SSE 事件镜像频道 | 无（Pub/Sub） |
| ``embedding`` | ``emb:{model}:{sha256}`` | 查询 embedding 缓存 | 3600s |
| ``embedding_lock`` | ``lock:emb:{sha256}`` | embedding 回源重建锁 | 10s |
| ``rate_limit`` | ``rl:{scope}:{key}`` | 令牌桶计数 | 窗口长度 |
| ``idempotency`` | ``idem:{user_id}:{key}`` | 幂等键占位 / 结果指针（按认证主体隔离） | 幂等 TTL |
"""

from __future__ import annotations

NONCE_PREFIX = "nonce:"
RUN_LOCK_PREFIX = "lock:run:"
TREE_LOCK_PREFIX = "lock:tree:"
CAPTURE_LOCK_PREFIX = "lock:capture:"
SCHEDULER_LOCK_PREFIX = "lock:"
SNAPSHOT_PREFIX = "snap:"
SSE_PREFIX = "sse:"
EMBEDDING_PREFIX = "emb:"
EMBEDDING_LOCK_PREFIX = "lock:emb:"
RATE_LIMIT_PREFIX = "rl:"
IDEMPOTENCY_PREFIX = "idem:"


def nonce(user_id: str, nonce: str) -> str:
    """防重放 nonce 键（与 ``auth.py`` 历史格式一致）。"""
    return f"{NONCE_PREFIX}{user_id}:{nonce}"


def run_lock(thread_id: str) -> str:
    """同线程运行互斥锁键（WP1 条目 27）。"""
    return f"{RUN_LOCK_PREFIX}{thread_id}"


def tree_lock(thread_id: str) -> str:
    """消息树写锁键（与 ``core/storage/tree.py`` 历史格式一致）。"""
    return f"{TREE_LOCK_PREFIX}{thread_id}"


def capture_lock(user_id: str) -> str:
    """记忆捕获串行锁键（与 ``orchestrator.RedisCaptureLocks`` 历史格式一致）。"""
    return f"{CAPTURE_LOCK_PREFIX}{user_id}"


def scheduler_lock(name: str) -> str:
    """调度任务全局锁键（``name`` 如 ``nightly_capture`` / ``thread_retention``）。"""
    return f"{SCHEDULER_LOCK_PREFIX}{name}"


def snapshot(user_id: str, agent_id: str, thread_id: str, summary_node: str = "") -> str:
    """冻结注入段缓存键（线程在前，``purge_thread`` 按前缀清理）。"""
    base = f"{SNAPSHOT_PREFIX}{thread_id}/{user_id}/{agent_id}"
    return f"{base}/{summary_node}" if summary_node else base


def sse_channel(thread_id: str) -> str:
    """SSE 事件镜像频道名。"""
    return f"{SSE_PREFIX}{thread_id}"


def embedding(model: str, digest: str) -> str:
    """查询 embedding 缓存键（``digest`` 为文本的 sha256 十六进制）。"""
    return f"{EMBEDDING_PREFIX}{model}:{digest}"


def embedding_lock(digest: str) -> str:
    """embedding 缓存回源重建锁键（防击穿，WP1 条目 39）。"""
    return f"{EMBEDDING_LOCK_PREFIX}{digest}"


def rate_limit(scope: str, key: str) -> str:
    """限流令牌桶键（``scope`` 如端点模板，``key`` 如 user_id）。"""
    return f"{RATE_LIMIT_PREFIX}{scope}:{key}"


def idempotency(key: str, *, user_id: str = "") -> str:
    """幂等键占位 / 结果指针键；传入 user_id 时按认证主体隔离。"""
    if user_id:
        return f"{IDEMPOTENCY_PREFIX}{user_id}:{key}"
    return f"{IDEMPOTENCY_PREFIX}{key}"


__all__ = [
    "CAPTURE_LOCK_PREFIX",
    "EMBEDDING_LOCK_PREFIX",
    "EMBEDDING_PREFIX",
    "IDEMPOTENCY_PREFIX",
    "NONCE_PREFIX",
    "RATE_LIMIT_PREFIX",
    "RUN_LOCK_PREFIX",
    "SCHEDULER_LOCK_PREFIX",
    "SNAPSHOT_PREFIX",
    "SSE_PREFIX",
    "TREE_LOCK_PREFIX",
    "capture_lock",
    "embedding",
    "embedding_lock",
    "idempotency",
    "nonce",
    "rate_limit",
    "run_lock",
    "scheduler_lock",
    "snapshot",
    "sse_channel",
    "tree_lock",
]
