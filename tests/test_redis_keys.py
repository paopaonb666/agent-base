"""Redis 键命名规范（WP1 条目 38）：集中定义、前缀稳定、无散落硬编码。"""

from __future__ import annotations

from agent_base.core import redis_keys


def test_key_functions_match_documented_format() -> None:
    assert redis_keys.nonce("u1", "n1") == "nonce:u1:n1"
    assert redis_keys.run_lock("t1") == "lock:run:t1"
    assert redis_keys.tree_lock("t1") == "lock:tree:t1"
    assert redis_keys.capture_lock("u1") == "lock:capture:u1"
    assert redis_keys.scheduler_lock("nightly_capture") == "lock:nightly_capture"
    assert redis_keys.snapshot("u1", "chat", "t1") == "snap:t1/u1/chat"
    assert redis_keys.snapshot("u1", "chat", "t1", "n9") == "snap:t1/u1/chat/n9"
    assert redis_keys.sse_channel("t1") == "sse:t1"
    assert redis_keys.embedding("bge-m3", "abc") == "emb:bge-m3:abc"
    assert redis_keys.embedding_lock("abc") == "lock:emb:abc"
    assert redis_keys.rate_limit("invoke", "u1") == "rl:invoke:u1"
    assert redis_keys.idempotency("k1") == "idem:k1"
    assert redis_keys.idempotency("k1", user_id="u1") == "idem:u1:k1"


def test_prefixes_are_exported_for_scan_cleanup() -> None:
    assert redis_keys.SNAPSHOT_PREFIX == "snap:"
    assert redis_keys.EMBEDDING_PREFIX == "emb:"
    assert redis_keys.IDEMPOTENCY_PREFIX == "idem:"
    assert redis_keys.RATE_LIMIT_PREFIX == "rl:"
    assert redis_keys.NONCE_PREFIX == "nonce:"
    assert redis_keys.RUN_LOCK_PREFIX == "lock:run:"
    assert redis_keys.TREE_LOCK_PREFIX == "lock:tree:"
    assert redis_keys.CAPTURE_LOCK_PREFIX == "lock:capture:"
    assert redis_keys.SCHEDULER_LOCK_PREFIX == "lock:"
    assert redis_keys.EMBEDDING_LOCK_PREFIX == "lock:emb:"
