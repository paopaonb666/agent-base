"""中间件配置节（WP0 条目 135/136）与 .env.example 契约的回归锁。

覆盖：
- ``MYSQL_POOL_*`` / ``RATE_LIMIT_*`` / ``TASK_QUEUE_*`` 三个新配置节的默认值、
  env 归位、节/点号传参、历史平铺读取；
- 校验器（负数、非有限时长、非法后端 / URL / 队列名 / 任务类型 / 重试退避）；
- 默认关闭纪律（条目 136）：新功能默认 ``enabled=false``；
- ``.env.example`` 契约对齐：三个新节的未注释键恰好是配置节全部字段；
- production 占位密码校验（``TASK_QUEUE`` 与 ``LOG_QUEUE`` 同口径）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_base.core.config import (
    IdempotencySettings,
    LogQueueSettings,
    MysqlPoolSettings,
    RateLimitSettings,
    RetentionSettings,
    Settings,
    SettingsError,
    TaskQueueSettings,
)


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"_env_file": None, "llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# ── 默认值（条目 135/136） ────────────────────────────────────────────


def test_middleware_sections_default_disabled() -> None:
    """默认关闭纪律：限流 / 任务队列默认 enabled=false；池配置不覆盖既有默认。"""
    s = _settings()
    assert s.rate_limit.enabled is False
    assert s.idempotency.enabled is False
    assert s.task_queue.enabled is False
    assert s.retention.audit_enabled is False
    assert s.mysql_pool.size == 0
    assert s.mysql_pool.min_size == 0


def test_mysql_pool_defaults() -> None:
    pool = _settings().mysql_pool
    assert pool.size == 0
    assert pool.min_size == 0
    assert pool.acquire_timeout_seconds == 10.0
    assert pool.connect_timeout_seconds == 10.0
    assert pool.core_size == 0
    assert pool.toollog_size == 0
    assert pool.memory_size == 0
    assert pool.filestore_size == 0


def test_rate_limit_defaults() -> None:
    rl = _settings().rate_limit
    assert rl.enabled is False
    assert rl.requests_per_minute == 60
    assert rl.burst == 10
    assert rl.fail_open is True
    assert rl.protected_prefixes == ["/v1/agents/"]


def test_idempotency_defaults() -> None:
    idem = _settings().idempotency
    assert idem.enabled is False
    assert idem.ttl_seconds == 300
    assert idem.protected_prefixes == ["/v1/agents/"]


def test_retention_audit_defaults() -> None:
    retention = _settings().retention
    assert retention.audit_enabled is False
    assert retention.audit_days == 90


def test_task_queue_defaults() -> None:
    tq = _settings().task_queue
    assert tq.enabled is False
    assert tq.embedded_worker is True
    assert tq.backend == "rabbitmq"
    assert tq.url.get_secret_value() == "amqp://agentbase:agentbase@127.0.0.1:5672/%2F"
    assert tq.password.get_secret_value() == ""
    assert tq.vhost == ""
    assert tq.exchange == "agent-base.tasks"
    assert tq.events_exchange == "agent-base.events"
    assert tq.dead_letter_exchange == "agent-base.dlx"
    assert tq.capture_queue == "tasks.memory_capture"
    assert tq.ingest_queue == "tasks.ingest"
    assert tq.scheduler_queue == "tasks.scheduler"
    assert tq.retention_queue == "tasks.retention"
    assert tq.task_types == ["memory_capture", "ingest", "scheduler", "retention"]
    assert tq.retry_delays_seconds == [30, 120, 600]
    assert tq.max_attempts == 3
    assert tq.prefetch_count == 1
    assert tq.task_timeout_seconds == 300.0
    assert tq.reconnect_max_seconds == 30.0


def test_log_queue_vhost_default_empty() -> None:
    assert _settings().log_queue.vhost == ""


# ── env 归位（平铺契约） ──────────────────────────────────────────────


def test_mysql_pool_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYSQL_POOL_SIZE", "12")
    monkeypatch.setenv("MYSQL_POOL_MIN", "2")
    monkeypatch.setenv("MYSQL_POOL_ACQUIRE_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("MYSQL_POOL_CONNECT_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("MYSQL_POOL_CORE_SIZE", "3")
    monkeypatch.setenv("MYSQL_POOL_TOOLLOG_SIZE", "4")
    monkeypatch.setenv("MYSQL_POOL_MEMORY_SIZE", "5")
    monkeypatch.setenv("MYSQL_POOL_FILESTORE_SIZE", "6")
    pool = _settings().mysql_pool
    assert pool.size == 12
    assert pool.min_size == 2
    assert pool.acquire_timeout_seconds == 2.5
    assert pool.connect_timeout_seconds == 3.5
    assert pool.core_size == 3
    assert pool.toollog_size == 4
    assert pool.memory_size == 5
    assert pool.filestore_size == 6


def test_rate_limit_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "120")
    monkeypatch.setenv("RATE_LIMIT_BURST", "20")
    monkeypatch.setenv("RATE_LIMIT_FAIL_OPEN", "false")
    monkeypatch.setenv("RATE_LIMIT_PROTECTED_PREFIXES", "/v1/agents/,/v1/memory/")
    rl = _settings().rate_limit
    assert rl.enabled is True
    assert rl.requests_per_minute == 120
    assert rl.burst == 20
    assert rl.fail_open is False
    assert rl.protected_prefixes == ["/v1/agents/", "/v1/memory/"]


def test_idempotency_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMPOTENCY_ENABLED", "true")
    monkeypatch.setenv("IDEMPOTENCY_TTL_SECONDS", "600")
    monkeypatch.setenv("IDEMPOTENCY_PROTECTED_PREFIXES", "/v1/agents/chat/invoke")
    idem = _settings().idempotency
    assert idem.enabled is True
    assert idem.ttl_seconds == 600
    assert idem.protected_prefixes == ["/v1/agents/chat/invoke"]


def test_retention_audit_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETENTION_AUDIT_ENABLED", "true")
    monkeypatch.setenv("RETENTION_AUDIT_DAYS", "30")
    retention = _settings().retention
    assert retention.audit_enabled is True
    assert retention.audit_days == 30


def test_task_queue_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASK_QUEUE_ENABLED", "true")
    monkeypatch.setenv("TASK_QUEUE_EMBEDDED_WORKER", "false")
    monkeypatch.setenv("TASK_QUEUE_URL", "amqp://user:pw@rabbit:5672/prod")
    monkeypatch.setenv("TASK_QUEUE_PASSWORD", "secret")
    monkeypatch.setenv("TASK_QUEUE_VHOST", "staging")
    monkeypatch.setenv("TASK_QUEUE_EXCHANGE", "agent-base.tasks")
    monkeypatch.setenv("TASK_QUEUE_EVENTS_EXCHANGE", "agent-base.events")
    monkeypatch.setenv("TASK_QUEUE_DEAD_LETTER_EXCHANGE", "agent-base.dlx")
    monkeypatch.setenv("TASK_QUEUE_CAPTURE_QUEUE", "tasks.memory_capture")
    monkeypatch.setenv("TASK_QUEUE_INGEST_QUEUE", "tasks.ingest")
    monkeypatch.setenv("TASK_QUEUE_SCHEDULER_QUEUE", "tasks.scheduler")
    monkeypatch.setenv("TASK_QUEUE_RETENTION_QUEUE", "tasks.retention")
    monkeypatch.setenv("TASK_QUEUE_TASK_TYPES", "memory_capture,ingest")
    monkeypatch.setenv("TASK_QUEUE_RETRY_DELAYS_SECONDS", "10,20,30")
    monkeypatch.setenv("TASK_QUEUE_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("TASK_QUEUE_PREFETCH_COUNT", "4")
    monkeypatch.setenv("TASK_QUEUE_TASK_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("TASK_QUEUE_RECONNECT_MAX_SECONDS", "5")
    tq = _settings().task_queue
    assert tq.enabled is True
    assert tq.embedded_worker is False
    assert tq.url.get_secret_value() == "amqp://user:pw@rabbit:5672/prod"
    assert tq.password.get_secret_value() == "secret"
    assert tq.effective_password == "secret"
    assert tq.vhost == "staging"
    assert tq.task_types == ["memory_capture", "ingest"]
    assert tq.retry_delays_seconds == [10, 20, 30]
    assert tq.max_attempts == 5
    assert tq.prefetch_count == 4
    assert tq.task_timeout_seconds == 60.0
    assert tq.reconnect_max_seconds == 5.0


def test_task_queue_json_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASK_QUEUE_TASK_TYPES", '["memory_capture","retention"]')
    monkeypatch.setenv("TASK_QUEUE_RETRY_DELAYS_SECONDS", "[5, 15]")
    tq = _settings().task_queue
    assert tq.task_types == ["memory_capture", "retention"]
    assert tq.retry_delays_seconds == [5, 15]


def test_task_queue_effective_password_prefers_explicit() -> None:
    tq = TaskQueueSettings(password="override")
    assert tq.effective_password == "override"
    tq2 = TaskQueueSettings(url="amqp://u:embedded@host:5672/%2F")
    assert tq2.effective_password == "embedded"


def test_log_queue_vhost_env_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_QUEUE_VHOST", "prod")
    assert _settings().log_queue.vhost == "prod"


# ── 节传参 / 点号键 / 历史平铺读取 ────────────────────────────────────


def test_new_sections_accept_section_kwargs_and_dotted_keys() -> None:
    s = _settings(
        task_queue={"enabled": True, "max_attempts": 2},
        rate_limit={"enabled": True, "burst": 3},
        mysql_pool={"size": 8, "min_size": 1},
    )
    assert s.task_queue.enabled is True
    assert s.task_queue.max_attempts == 2
    assert s.rate_limit.enabled is True
    assert s.rate_limit.burst == 3
    assert s.mysql_pool.size == 8
    assert s.mysql_pool.min_size == 1

    dotted = Settings(
        _env_file=None,
        llm_api_key="sk-test",
        **{
            "task_queue.enabled": True,
            "rate_limit.burst": 4,
            "mysql_pool.size": 9,
        },
    )
    assert dotted.task_queue.enabled is True
    assert dotted.rate_limit.burst == 4
    assert dotted.mysql_pool.size == 9


def test_new_sections_legacy_flat_read_proxy() -> None:
    s = _settings(
        task_queue_enabled=True,
        rate_limit_burst=5,
        idempotency_enabled=True,
        mysql_pool_size=7,
    )
    assert s.task_queue_enabled is True
    assert s.rate_limit_burst == 5
    assert s.idempotency_enabled is True
    assert s.mysql_pool_size == 7


# ── 校验器 ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mysql_pool": {"size": -1}},
        {"mysql_pool": {"min_size": -1}},
        {"mysql_pool": {"core_size": -1}},
        {"mysql_pool": {"toollog_size": -1}},
        {"mysql_pool": {"memory_size": -1}},
        {"mysql_pool": {"filestore_size": -1}},
        {"mysql_pool": {"acquire_timeout_seconds": 0}},
        {"mysql_pool": {"connect_timeout_seconds": float("inf")}},
        {"mysql_pool": {"size": 2, "min_size": 3}},
    ],
)
def test_mysql_pool_validation_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate_limit": {"requests_per_minute": 0}},
        {"rate_limit": {"burst": 0}},
        {"rate_limit": {"protected_prefixes": ["v1/agents"]}},
        {"idempotency": {"ttl_seconds": 0}},
        {"idempotency": {"protected_prefixes": ["v1/agents"]}},
        {"retention": {"audit_days": 0}},
    ],
)
def test_rate_limit_validation_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task_queue": {"backend": "kafka"}},
        {"task_queue": {"url": "http://rabbit:5672/%2F"}},
        {"task_queue": {"exchange": "amq.tasks"}},
        {"task_queue": {"capture_queue": "bad name"}},
        {"task_queue": {"events_exchange": "amq.events"}},
        {"task_queue": {"vhost": "bad vhost"}},
        {"task_queue": {"task_types": ["unknown"]}},
        {"task_queue": {"task_types": ["ingest", "ingest"]}},
        {"task_queue": {"retry_delays_seconds": []}},
        {"task_queue": {"retry_delays_seconds": [0]}},
        {"task_queue": {"retry_delays_seconds": ["abc"]}},
        {"task_queue": {"max_attempts": 0}},
        {"task_queue": {"prefetch_count": 0}},
        {"task_queue": {"task_timeout_seconds": float("inf")}},
        {"task_queue": {"reconnect_max_seconds": 0}},
        {"log_queue": {"vhost": "bad vhost"}},
    ],
)
def test_task_queue_validation_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(**kwargs)


def test_task_queue_invalid_url_does_not_echo_password() -> None:
    """护栏：scheme 报错只写 scheme，不回显 URL（URL 可能内嵌密码）。

    与 ``test_logqueue.py::test_config_url_error_reports_scheme_only`` 同口径：
    pydantic 在错误文本末尾附 ``input_value=...`` 是框架行为，这里断言
    校验器自己的 msg 不含密码，且 repr / model_dump 掩码。
    """
    with pytest.raises(ValidationError) as exc_info:
        _settings(task_queue={"url": "http://user:supersecret@rabbit:5672/%2F"})
    msg = str(exc_info.value.errors()[0]["msg"])
    assert "TASK_QUEUE_URL must start with" in msg
    assert "supersecret" not in msg

    section = TaskQueueSettings(url="amqp://user:supersecret@rabbit:5672/%2F")
    assert "supersecret" not in repr(section)
    assert "supersecret" not in str(section.model_dump())


# ── .env.example 契约对齐 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("prefix", "model", "aliases"),
    [
        ("MYSQL_POOL_", MysqlPoolSettings, {"min_size": "MIN"}),
        ("RATE_LIMIT_", RateLimitSettings, {}),
        ("IDEMPOTENCY_", IdempotencySettings, {}),
        ("TASK_QUEUE_", TaskQueueSettings, {}),
    ],
)
def test_env_example_declares_exactly_the_new_section_fields(
    prefix: str, model: type[Any], aliases: dict[str, str]
) -> None:
    """契约面：.env.example 里未注释的键恰好是配置节全部字段——不声明死键，也不漏字段。"""
    text = Path(".env.example").read_text(encoding="utf-8")
    declared = set(re.findall(rf"(?m)^({prefix}[A-Z_]+)\s*=", text))
    expected = {f"{prefix}{aliases.get(name, name.upper())}" for name in model.model_fields}
    assert declared == expected


def test_env_example_new_features_default_disabled() -> None:
    """默认关闭纪律（条目 136）：契约文件里新功能的开关默认值必须是 false。"""
    text = Path(".env.example").read_text(encoding="utf-8")
    defaults = {m.group(1): m.group(2) for m in re.finditer(r"(?m)^([A-Z_]+)=(.*)$", text)}
    assert defaults["RATE_LIMIT_ENABLED"] == "false"
    assert defaults["IDEMPOTENCY_ENABLED"] == "false"
    assert defaults["TASK_QUEUE_ENABLED"] == "false"
    assert defaults["RETENTION_AUDIT_ENABLED"] == "false"
    assert defaults["MYSQL_POOL_SIZE"] == "0"


def test_retention_settings_audit_defaults_and_validation() -> None:
    section = RetentionSettings()
    assert section.audit_enabled is False
    assert section.audit_days == 90
    with pytest.raises(ValidationError, match="RETENTION_AUDIT_DAYS"):
        RetentionSettings(audit_days=0)


# ── production 占位密码校验（与 LOG_QUEUE 同口径） ────────────────────


def _production(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "env": "production",
        "llm_api_key": "sk-test",
        "memory_auth_secret": "sig-secret",
        "checkpointer_backend": "mysql",
        "checkpointer_mysql_user": "app",
        "checkpointer_mysql_database": "agent_base",
        "checkpointer_mysql_password": "pw",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_production_task_queue_placeholder_password_rejected() -> None:
    settings = _production(task_queue_enabled=True)
    with pytest.raises(SettingsError, match="TASK_QUEUE_PASSWORD") as exc_info:
        settings.ensure_production_ready()
    assert "agentbase" not in str(exc_info.value)


def test_production_task_queue_real_password_accepted() -> None:
    _production(
        task_queue_enabled=True, task_queue_password="s3cret-not-placeholder"
    ).ensure_production_ready()
    _production(
        task_queue_enabled=True,
        task_queue_url="amqp://agentbase:real-one@127.0.0.1:5672/%2F",
    ).ensure_production_ready()


def test_production_task_queue_placeholder_allowed_when_disabled() -> None:
    _production().ensure_production_ready()


def test_log_queue_settings_accepts_valid_vhost() -> None:
    assert LogQueueSettings(vhost="prod").vhost == "prod"
    assert LogQueueSettings(vhost="/").vhost == "/"
