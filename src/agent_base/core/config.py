"""agent 基座的配置，供运行时消费（M3/P1-2：按域嵌套的配置节）。

本模块是 ``.env.example`` 中声明的配置契约（CONTRACT）的唯一消费方。
pydantic-settings 把环境变量（大小写不敏感）映射到这些字段上；存在
``.env`` 时会被自动加载。

设计说明（继承自 chat-agent 评审 + 两轮设计审查）：
- B5 "配置即校验"：每个可能出错的字段都在启动时校验，而不是静默地
  使用默认值；校验随配置节就近放置，不再集中在一个胖类。
- SEC-C2 经验：不使用弱默认密钥；production 环境在没有 ``LLM_API_KEY``
  时拒绝启动。
- **按域嵌套**（M3/P1-2）：``LlmSettings`` / ``CheckpointerSettings`` /
  ``RedisSettings`` / ``ToolkitSettings`` / ``SearchSettings`` /
  ``DocParseSettings`` / ``MemorySettings`` / ``ObservabilitySettings`` 各一个配置节，子系统
  只消费自己那一节（接口隔离）。**环境变量契约保持平铺不变**：嵌套
  节的 env 名 = 节字段名 + 内部字段名（``MEMORY_ENABLED`` /
  ``CHECKPOINTER_MYSQL_HOST`` …），``.env.example`` 无需任何迁移。
- **兼容垫片**：历史平铺读取（``settings.memory_enabled``）经
  ``__getattr__`` 代理到对应配置节（只读），既有测试与脚本不受影响；
  基座源码已全部迁移到节访问。

未知环境变量会被忽略（``extra="ignore"``）。
"""

from __future__ import annotations

import json
import math
import re
from typing import Annotated, Any
from urllib.parse import unquote, urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# 基座知道如何装配的 openai 兼容 provider。它们共用同一个 ChatOpenAI
# 客户端；这个集合仅用于防止配置拼写错误。
KNOWN_PROVIDERS: frozenset[str] = frozenset({"deepseek", "zhipu", "openai-compatible"})

# 基座识别的 checkpointer 后端（ADR-016 起 sqlite 后端已移除）。
KNOWN_CHECKPOINTER_BACKENDS: frozenset[str] = frozenset({"memory", "mysql"})

# REDIS_URL 允许的连接方案（rediss = TLS）。
KNOWN_REDIS_URL_SCHEMES: frozenset[str] = frozenset({"redis", "rediss", "unix"})

# 日志外送队列（ADR-015）允许的连接方案（amqps = TLS）。
KNOWN_LOG_QUEUE_URL_SCHEMES: frozenset[str] = frozenset({"amqp", "amqps"})

# 异步任务队列（WP3）允许的后端与任务类型。
KNOWN_TASK_QUEUE_BACKENDS: frozenset[str] = frozenset({"rabbitmq"})
KNOWN_TASK_TYPES: frozenset[str] = frozenset({"memory_capture", "ingest", "scheduler", "retention"})

# 工具库（tools/）的搜索引擎实现清单：SEARCH_ENGINE_PRIORITY 的合法取值。
KNOWN_SEARCH_ENGINES: frozenset[str] = frozenset({"tavily", "duckduckgo"})

KNOWN_ENVIRONMENTS: frozenset[str] = frozenset({"development", "production"})

# 记忆形成管线的模型分派档位（MEMORY_PIPELINE_PROFILE 的合法取值）。
KNOWN_PIPELINE_PROFILES: frozenset[str] = frozenset({"split", "all_main", "all_fast"})

# 工具安全级别（ToolSpec.safety 的合法取值；TOOL_APPROVAL_SAFETY_LEVELS 据此校验）。
KNOWN_TOOL_SAFETY_LEVELS: frozenset[str] = frozenset({"read", "network", "exec"})


class SettingsError(ValueError):
    """当配置校验失败时抛出（快速失败）。"""


def _parse_csv_or_json_list(value: object, field_name: str) -> object:
    """把列表类型的字段从其友好的字符串形式解析出来。

    ``AGENT_MODULES`` / ``CORS_ORIGINS`` / ``TOOLKIT_ENABLED`` 都接受
    逗号形式（``"chat,writer"``）和 JSON 数组（``'["chat","writer"]'``）。
    空输入 -> 空列表。对环境变量、.env 文件和直接传入的 init 关键字
    参数都同样适用。
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{field_name} starts with '[' so it is parsed as a JSON array, "
                    f"but the array is invalid: {text!r}"
                ) from exc
            if not isinstance(parsed, list):
                raise ValueError(f"{field_name} JSON array must be a list of strings: {text!r}")
            names: list[str] = []
            for item in parsed:
                if not isinstance(item, str):
                    raise ValueError(f"{field_name} JSON array must be a list of strings: {text!r}")
                if item.strip():
                    names.append(item.strip())
            return names
        return [part.strip() for part in text.split(",") if part.strip()]
    return value


def _validate_path_prefixes(value: list[str], field_name: str) -> list[str]:
    """路径前缀列表校验：每项必须以 ``/`` 开头（限流 / 幂等共用）。"""
    invalid = [prefix for prefix in value if not prefix.startswith("/")]
    if invalid:
        raise ValueError(f"{field_name} entries must start with '/': {invalid}")
    return value


def _parse_int_list(value: object, field_name: str) -> object:
    """把整数列表字段从逗号字符串 / JSON 数组 / 序列解析出来。

    与 ``_parse_csv_or_json_list`` 同口径，但元素是整数（如
    ``TASK_QUEUE_RETRY_DELAYS_SECONDS=30,120,600``）。空字符串 -> 空列表；
    非整数元素响亮失败，不做静默截断。
    """
    if isinstance(value, (list, tuple)):
        items: list[object] = list(value)
    elif not isinstance(value, str):
        return value
    else:
        text = value.strip()
        if not text:
            return []
        if not text.startswith("["):
            items = [part.strip() for part in text.split(",") if part.strip()]
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{field_name} starts with '[' so it is parsed as a JSON array, "
                    f"but the array is invalid: {text!r}"
                ) from exc
            if not isinstance(parsed, list):
                raise ValueError(f"{field_name} JSON array must be a list of integers: {text!r}")
            items = parsed
    numbers: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError(f"{field_name} must be a list of integers: {value!r}")
        try:
            numbers.append(int(item))
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a list of integers: {value!r}") from exc
    return numbers


class LlmSettings(BaseModel):
    """LLM（openai 兼容）配置节：env 前缀 ``LLM_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    provider: str = "deepseek"
    api_key: SecretStr = SecretStr("")
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    # 单请求挂钟上界（账本 X5，2026-11-22）：SDK 默认 read=600s，经
    # ResilientLLM 包装最坏 3×600s。300s 足够长输出；SDK 内部重试已在
    # build_llm 关闭（X2），超时不叠加。
    request_timeout_seconds: float = 300.0
    # 后台管线并发上限（WP2 条目 90）：ResilientLLM 信号量默认值；与
    # LLM_FAST_CONCURRENCY 同时配置时取较小值（尊重供应商配额）。
    max_concurrency: int = 2

    @field_validator("max_concurrency")
    @classmethod
    def _validate_max_concurrency(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"LLM_MAX_CONCURRENCY must be >= 1, got {value}")
        return value

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        if value not in KNOWN_PROVIDERS:
            raise ValueError(
                f"unknown LLM_PROVIDER {value!r}; expected one of {sorted(KNOWN_PROVIDERS)}"
            )
        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def _validate_request_timeout(cls, value: float) -> float:
        if not (value > 0) or not math.isfinite(value):
            raise ValueError("LLM_REQUEST_TIMEOUT_SECONDS must be finite and > 0")
        return value

    @model_validator(mode="after")
    def _validate_provider_base_url(self) -> LlmSettings:
        # 交叉校验（账本 F9，2026-11-22）：provider 换了但 base_url 仍是
        # deepseek 默认——智谱 key 打 deepseek 端点直到首次调用才 401，
        # 违背本模块 B5"每个可能出错的字段都在启动时校验"。
        if self.provider != "deepseek" and self.base_url == "https://api.deepseek.com/v1":
            raise ValueError(
                f"LLM_PROVIDER={self.provider!r} requires an explicit LLM_BASE_URL "
                "(default base_url belongs to deepseek)"
            )
        return self


class LlmFastSettings(BaseModel):
    """LLM 快速档配置节：env 前缀 ``LLM_FAST_``（免费/低价模型吃批量任务）。

    快速档服务"简单、大量、重复"的调用（记忆抽取/画像合并/摘要/夜间批）。
    它是优化不是依赖：``base_url`` 与 ``model`` 两者皆非空才算已配置，
    未配置时使用 fast 档的调用方应回落主力模型。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    api_key: SecretStr = SecretStr("")
    base_url: str = ""
    model: str = ""

    # 免费档普遍按并发数限速（如智谱 flash 免费档仅 1 并发）：包装层用它
    # 做信号量限流，串行慢慢跑对批处理场景无所谓。
    concurrency: int = 2

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url.strip()) and bool(self.model.strip())

    @field_validator("concurrency")
    @classmethod
    def _validate_concurrency(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"LLM_FAST_CONCURRENCY must be >= 1, got {value}")
        return value


class CheckpointerSettings(BaseModel):
    """对话状态（checkpointer）配置节：env 前缀 ``CHECKPOINTER_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 默认 mysql（ADR-016）：对话（含失败的工具调用消息）superstep 粒度
    # 边流边写，重启可恢复；memory 仅在显式选择时使用（什么都不持久化）。
    backend: str = "mysql"

    # MySQL 后端连接参数。要求 MySQL >= 8.0.19（或 MariaDB >= 10.7.1）。
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: SecretStr = SecretStr("")
    mysql_database: str = "agent_base"

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, value: str) -> str:
        if value not in KNOWN_CHECKPOINTER_BACKENDS:
            if value == "sqlite":
                # 用户 .env 里留着旧值时的迁移指引（ADR-016，Breaking）。
                raise ValueError(
                    "CHECKPOINTER_BACKEND='sqlite' was removed in ADR-016; "
                    "set CHECKPOINTER_BACKEND=mysql and configure CHECKPOINTER_MYSQL_*, "
                    "see docs/deployment.md (existing SQLite data is not migrated)"
                )
            raise ValueError(
                f"unknown CHECKPOINTER_BACKEND {value!r}; "
                f"expected one of {sorted(KNOWN_CHECKPOINTER_BACKENDS)}"
            )
        return value


class RedisSettings(BaseModel):
    """Redis 共享状态服务配置节：env 前缀 ``REDIS_``（ADR-012）。

    Redis 承载的是**治理状态外置**（成本计数 / nonce 防重放 / 分布式锁
    / 注入快照 / SSE 镜像），不是对话或记忆的持久化后端——checkpointer
    与记忆存储的后端清单不变。默认开启（启用即承诺：连不上即启动失败）；
    单机无 Redis 的部署设 ``REDIS_ENABLED=false``，全部回退进程内实现。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = True
    # 连接串（redis:// | rediss:// TLS | unix://）。密码既可内嵌在 URL，
    # 也可用独立的 REDIS_PASSWORD（两者都配时 REDIS_PASSWORD 优先）。
    url: str = "redis://127.0.0.1:6379/0"
    password: SecretStr = SecretStr("")
    # 命令超时：治理路径（预算门 / nonce 校验）绝不因 Redis 慢而拖垮请求。
    socket_timeout_seconds: float = 3.0
    pool_max_connections: int = 20
    # 键前缀：同一实例上多应用共享时的命名空间隔离；全部键与频道自动拼接。
    key_prefix: str = "agent_base:"
    # 分布式锁兜底 TTL（持有者崩溃后锁自动过期，防止死锁）。
    lock_ttl_seconds: int = 300
    # 抢锁最长等待（秒）：超时放弃本轮（捕获可跳过，夜间批让别实例跑）。
    lock_acquire_timeout_seconds: float = 30.0
    # 注入快照缓存的 TTL（秒）；跨 worker 共享后由 TTL 而非 LRU 容量限界。
    snapshot_ttl_seconds: int = 86400

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        scheme = value.split("://", 1)[0].lower() if "://" in value else ""
        if scheme not in KNOWN_REDIS_URL_SCHEMES:
            raise ValueError(
                f"REDIS_URL must start with one of {sorted(KNOWN_REDIS_URL_SCHEMES)}://, "
                f"got {value!r}"
            )
        return value

    @field_validator("socket_timeout_seconds", "lock_acquire_timeout_seconds")
    @classmethod
    def _validate_positive_seconds(cls, value: float, info: ValidationInfo) -> float:
        # inf 一并拒绝（账本 F4）：治理路径的 Redis 超时被配置成"永不超时"
        # 等于预算门失效。
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{(info.field_name or 'value').upper()} must be finite and > 0")
        return value

    @field_validator("pool_max_connections", "lock_ttl_seconds", "snapshot_ttl_seconds")
    @classmethod
    def _validate_positive_int(cls, value: int, info: ValidationInfo) -> int:
        if value < 1:
            raise ValueError(f"{(info.field_name or 'value').upper()} must be >= 1, got {value}")
        return value

    @field_validator("key_prefix")
    @classmethod
    def _validate_key_prefix(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("REDIS_KEY_PREFIX must be a non-empty string")
        return value


class RateLimitSettings(BaseModel):
    """限流配置节：env 前缀 ``RATE_LIMIT_``（WP1 令牌桶，默认关闭）。

    默认关闭（``RATE_LIMIT_ENABLED=false``）：关闭时不挂中间件、不产生
    Redis 往返。开启后按 ``user_id`` + 路由模板做令牌桶（Redis Lua 原子，
    Redis 缺席按 ``fail_open`` 回退进程内或放行）；超限返回 429 +
    ``Retry-After``。开启即纳入测试矩阵与部署文档（默认关闭纪律）。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    # 每用户每端点每分钟补充的令牌数。
    requests_per_minute: int = 60
    # 令牌桶容量（允许的瞬时突发）。
    burst: int = 10
    # Redis 故障时的口径：True = 放行（fail-open），False = 拒绝（fail-fast）。
    fail_open: bool = True
    # 受保护的路径前缀（默认覆盖 /v1/agents/ 下的 invoke/continue/resume/上传/检索）。
    protected_prefixes: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["/v1/agents/"]
    )

    @field_validator("requests_per_minute", "burst")
    @classmethod
    def _validate_positive_int(cls, value: int, info: ValidationInfo) -> int:
        name = f"RATE_LIMIT_{(info.field_name or 'value').upper()}"
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        return value

    @field_validator("protected_prefixes", mode="before")
    @classmethod
    def _parse_prefixes(cls, value: object) -> object:
        return _parse_csv_or_json_list(value, "RATE_LIMIT_PROTECTED_PREFIXES")

    @field_validator("protected_prefixes")
    @classmethod
    def _validate_prefixes(cls, value: list[str]) -> list[str]:
        return _validate_path_prefixes(value, "RATE_LIMIT_PROTECTED_PREFIXES")


class IdempotencySettings(BaseModel):
    """幂等键配置节：env 前缀 ``IDEMPOTENCY_``（WP1，默认关闭）。

    默认关闭（``IDEMPOTENCY_ENABLED=false``）：关闭时不读 ``Idempotency-Key``
    头、不产生 Redis 往返。开启后对受保护路径的请求按 ``Idempotency-Key``
    做 ``SET NX EX`` 占位（值 = 请求指纹），重复键返回 409 或等待结果指针；
    完成后写结果指针（短 TTL）。开启即纳入测试矩阵与部署文档。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    # 幂等键占位与结果指针的 TTL（秒）。
    ttl_seconds: int = 300
    # 受保护的路径前缀（默认覆盖 /v1/agents/ 下的 invoke/continue/resume）。
    protected_prefixes: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["/v1/agents/"]
    )

    @field_validator("ttl_seconds")
    @classmethod
    def _validate_positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"IDEMPOTENCY_TTL_SECONDS must be >= 1, got {value}")
        return value

    @field_validator("protected_prefixes", mode="before")
    @classmethod
    def _parse_prefixes(cls, value: object) -> object:
        return _parse_csv_or_json_list(value, "IDEMPOTENCY_PROTECTED_PREFIXES")

    @field_validator("protected_prefixes")
    @classmethod
    def _validate_prefixes(cls, value: list[str]) -> list[str]:
        return _validate_path_prefixes(value, "IDEMPOTENCY_PROTECTED_PREFIXES")


# 基座知道如何装配的日志外送队列后端（ADR-015）。
KNOWN_LOG_QUEUE_BACKENDS: frozenset[str] = frozenset({"rabbitmq"})

# 交换机 / 队列名：AMQP 0-9-1 的合法字符集与长度上限。
_LOG_QUEUE_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
# vhost 名：允许路径分隔符（默认 vhost 是 "/"），空串表示沿用 URL 内嵌的。
_VHOST_RE = re.compile(r"[A-Za-z0-9._/-]{1,64}")
# ``amq.`` 前缀是 RabbitMQ 保留给预声明拓扑的命名空间，应用不得占用。
_LOG_QUEUE_RESERVED_PREFIX = "amq."


def _url_password(url: str) -> str:
    """取出连接串里内嵌的密码（无则空串）。

    只供占位密码校验比对用，绝不写进报错或日志。片段非法（如端口不是
    数字）时 ``urlsplit`` 抛 ``ValueError``——按无密码处理，连接阶段会
    报出真实的错误。
    """
    try:
        return unquote(urlsplit(url).password or "")
    except ValueError:
        return ""


class LogQueueSettings(BaseModel):
    """日志外送队列配置节：env 前缀 ``LOG_QUEUE_``（ADR-015）。

    队列只做日志外送——单向、尽力而为、默认关闭、不是任务系统（ADR-007
    的进程内调度器不变）。与 Redis 的"启用即承诺"相反：启用后连不上
    RabbitMQ **不**阻塞启动，后台线程自动重连、``/health`` 报 ``error``
    ——日志是旁路数据，不应让它决定服务能否提供服务。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    backend: str = "rabbitmq"
    # 连接串（amqp:// | amqps:// TLS）。密码既可内嵌在 URL，也可用独立的
    # LOG_QUEUE_PASSWORD（两者都配时 LOG_QUEUE_PASSWORD 优先）。类型是
    # SecretStr 而不是 str：pydantic 校验失败的文本会回显 input_value，
    # 明文类型会把内嵌密码带进启动报错与日志（护栏：含密码的 URL 不进
    # 任何日志、错误信息或文档）。
    url: SecretStr = SecretStr("amqp://agentbase:agentbase@127.0.0.1:5672/%2F")
    password: SecretStr = SecretStr("")
    exchange: str = "agent-base.logs"
    queue: str = "agent-base.logs.app"
    # 非空时覆盖 URL 内嵌的 vhost（多环境隔离，见部署文档）。
    vhost: str = ""
    # 进程内有界队列容量：满了之后新日志计数丢弃，绝不阻塞调用线程。
    queue_size: int = 10_000
    batch_size: int = 200
    flush_interval_seconds: float = 0.5
    reconnect_max_seconds: float = 30.0
    drain_timeout_seconds: float = 5.0
    # 日志文件保留天数（WP3 条目 73）：0 = 关闭（默认）；>0 时清理早于
    # 该天数的 agent-base-YYYYMMDD.jsonl。
    retention_days: int = 0

    @property
    def effective_password(self) -> str:
        """实际生效的密码：LOG_QUEUE_PASSWORD 非空时优先，否则取 URL 内嵌的。"""
        return self.password.get_secret_value() or _url_password(self.url.get_secret_value())

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, value: str) -> str:
        if value not in KNOWN_LOG_QUEUE_BACKENDS:
            raise ValueError(
                f"unknown LOG_QUEUE_BACKEND {value!r}; "
                f"expected one of {sorted(KNOWN_LOG_QUEUE_BACKENDS)}"
            )
        return value

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        scheme = raw.split("://", 1)[0].lower() if "://" in raw else ""
        if scheme not in KNOWN_LOG_QUEUE_URL_SCHEMES:
            # 只报 scheme、不回显 URL：URL 可能内嵌密码（护栏）。
            raise ValueError(
                f"LOG_QUEUE_URL must start with one of {sorted(KNOWN_LOG_QUEUE_URL_SCHEMES)}://, "
                f"got scheme {scheme!r}"
            )
        return value

    @field_validator("exchange", "queue")
    @classmethod
    def _validate_name(cls, value: str, info: ValidationInfo) -> str:
        name = f"LOG_QUEUE_{(info.field_name or 'value').upper()}"
        if not _LOG_QUEUE_NAME_RE.fullmatch(value):
            raise ValueError(f"{name} must match {_LOG_QUEUE_NAME_RE.pattern!r}, got {value!r}")
        if value.startswith(_LOG_QUEUE_RESERVED_PREFIX):
            raise ValueError(
                f"{name} must not start with {_LOG_QUEUE_RESERVED_PREFIX!r} "
                "(reserved for RabbitMQ pre-declared entities)"
            )
        return value

    @field_validator("vhost")
    @classmethod
    def _validate_vhost(cls, value: str) -> str:
        if value and not _VHOST_RE.fullmatch(value):
            raise ValueError(f"LOG_QUEUE_VHOST must match {_VHOST_RE.pattern!r}, got {value!r}")
        return value

    @field_validator("queue_size", "batch_size")
    @classmethod
    def _validate_positive_int(cls, value: int, info: ValidationInfo) -> int:
        name = f"LOG_QUEUE_{(info.field_name or 'value').upper()}"
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        return value

    @field_validator("flush_interval_seconds", "reconnect_max_seconds", "drain_timeout_seconds")
    @classmethod
    def _validate_positive_seconds(cls, value: float, info: ValidationInfo) -> float:
        name = f"LOG_QUEUE_{(info.field_name or 'value').upper()}"
        # inf / nan 一并拒绝：外送线程的等待与排空被配成"永不超时"等于关停卡死。
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and > 0")
        return value

    @field_validator("retention_days")
    @classmethod
    def _validate_retention_days(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"LOG_QUEUE_RETENTION_DAYS must be >= 0, got {value}")
        return value


class TaskQueueSettings(BaseModel):
    """异步任务队列配置节：env 前缀 ``TASK_QUEUE_``（WP3，默认关闭）。

    默认关闭（``TASK_QUEUE_ENABLED=false``）：关闭时不导入 aio-pika、不连
    RabbitMQ，capture / ingest / scheduler / retention 全部保留进程内
    ``spawn_background`` 回退。开启后按 ``TASK_QUEUE_TASK_TYPES`` 选择
    走队列的任务类型（未列出的仍走进程内）；连不上 RabbitMQ 不阻塞
    启动（与 ADR-015 日志外送同口径），后台重连并在 ``/health`` 报 error。

    D1=A 默认单机单进程：``embedded_worker=true`` 时 API 进程内嵌任务
    消费者；需要独立扩容 worker 时显式设为 false 并运行
    ``agent-base-worker``。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    # D1=A：默认在 API 进程内嵌任务消费者（单机单进程）；设为 false 时
    # 由独立 agent-base-worker 进程消费（可选扩容形态）。
    embedded_worker: bool = True
    backend: str = "rabbitmq"
    # 连接串（amqp:// | amqps:// TLS）。密码既可内嵌在 URL，也可用独立的
    # TASK_QUEUE_PASSWORD（两者都配时 TASK_QUEUE_PASSWORD 优先）。类型是
    # SecretStr：校验失败时不回显含密码的 URL。
    url: SecretStr = SecretStr("amqp://agentbase:agentbase@127.0.0.1:5672/%2F")
    password: SecretStr = SecretStr("")
    # 非空时覆盖 URL 内嵌的 vhost（多环境隔离，见部署文档）。
    vhost: str = ""
    exchange: str = "agent-base.tasks"
    events_exchange: str = "agent-base.events"
    dead_letter_exchange: str = "agent-base.dlx"
    capture_queue: str = "tasks.memory_capture"
    ingest_queue: str = "tasks.ingest"
    scheduler_queue: str = "tasks.scheduler"
    retention_queue: str = "tasks.retention"
    # 开启队列后走队列的任务类型；未列出的类型保留进程内回退。
    task_types: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["memory_capture", "ingest", "scheduler", "retention"]
    )
    # 重试退避（秒）：第 N 次失败后投递到对应 TTL 重试队列，超过
    # max_attempts 进 DLQ。
    retry_delays_seconds: Annotated[list[int], NoDecode] = Field(
        default_factory=lambda: [30, 120, 600]
    )
    max_attempts: int = 3
    prefetch_count: int = 1
    task_timeout_seconds: float = 300.0
    reconnect_max_seconds: float = 30.0

    @property
    def effective_password(self) -> str:
        """实际生效的密码：TASK_QUEUE_PASSWORD 非空时优先，否则取 URL 内嵌的。"""
        return self.password.get_secret_value() or _url_password(self.url.get_secret_value())

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, value: str) -> str:
        if value not in KNOWN_TASK_QUEUE_BACKENDS:
            raise ValueError(
                f"unknown TASK_QUEUE_BACKEND {value!r}; "
                f"expected one of {sorted(KNOWN_TASK_QUEUE_BACKENDS)}"
            )
        return value

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        scheme = raw.split("://", 1)[0].lower() if "://" in raw else ""
        if scheme not in KNOWN_LOG_QUEUE_URL_SCHEMES:
            # 只报 scheme、不回显 URL：URL 可能内嵌密码（护栏）。
            raise ValueError(
                f"TASK_QUEUE_URL must start with one of {sorted(KNOWN_LOG_QUEUE_URL_SCHEMES)}://, "
                f"got scheme {scheme!r}"
            )
        return value

    @field_validator(
        "exchange",
        "events_exchange",
        "dead_letter_exchange",
        "capture_queue",
        "ingest_queue",
        "scheduler_queue",
        "retention_queue",
    )
    @classmethod
    def _validate_name(cls, value: str, info: ValidationInfo) -> str:
        name = f"TASK_QUEUE_{(info.field_name or 'value').upper()}"
        if not _LOG_QUEUE_NAME_RE.fullmatch(value):
            raise ValueError(f"{name} must match {_LOG_QUEUE_NAME_RE.pattern!r}, got {value!r}")
        if value.startswith(_LOG_QUEUE_RESERVED_PREFIX):
            raise ValueError(
                f"{name} must not start with {_LOG_QUEUE_RESERVED_PREFIX!r} "
                "(reserved for RabbitMQ pre-declared entities)"
            )
        return value

    @field_validator("vhost")
    @classmethod
    def _validate_vhost(cls, value: str) -> str:
        if value and not _VHOST_RE.fullmatch(value):
            raise ValueError(f"TASK_QUEUE_VHOST must match {_VHOST_RE.pattern!r}, got {value!r}")
        return value

    @field_validator("task_types", mode="before")
    @classmethod
    def _parse_task_types(cls, value: object) -> object:
        return _parse_csv_or_json_list(value, "TASK_QUEUE_TASK_TYPES")

    @field_validator("task_types")
    @classmethod
    def _validate_task_types(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - KNOWN_TASK_TYPES)
        if unknown:
            raise ValueError(
                f"unknown TASK_QUEUE_TASK_TYPES entries {unknown}; "
                f"expected subset of {sorted(KNOWN_TASK_TYPES)}"
            )
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            raise ValueError(f"TASK_QUEUE_TASK_TYPES contains duplicates: {duplicates}")
        return value

    @field_validator("retry_delays_seconds", mode="before")
    @classmethod
    def _parse_retry_delays(cls, value: object) -> object:
        return _parse_int_list(value, "TASK_QUEUE_RETRY_DELAYS_SECONDS")

    @field_validator("retry_delays_seconds")
    @classmethod
    def _validate_retry_delays(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("TASK_QUEUE_RETRY_DELAYS_SECONDS must not be empty")
        if any(delay < 1 for delay in value):
            raise ValueError(f"TASK_QUEUE_RETRY_DELAYS_SECONDS entries must be >= 1, got {value}")
        return value

    @field_validator("max_attempts", "prefetch_count")
    @classmethod
    def _validate_positive_int(cls, value: int, info: ValidationInfo) -> int:
        name = f"TASK_QUEUE_{(info.field_name or 'value').upper()}"
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        return value

    @field_validator("task_timeout_seconds", "reconnect_max_seconds")
    @classmethod
    def _validate_positive_seconds(cls, value: float, info: ValidationInfo) -> float:
        name = f"TASK_QUEUE_{(info.field_name or 'value').upper()}"
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and > 0")
        return value


class RetentionSettings(BaseModel):
    """对话保留期配置节：env 前缀 ``RETENTION_``（perf B2）。

    状态库只增不减：langgraph 每个超级步写一份全量 checkpoint，体积随
    对话轮数线性增长。本节控制调度任务 ``thread_retention``——按
    ``thread_index.updated_at``（invoke 每轮刷新的最后活跃时间）找出
    超过 ``max_idle_days`` 未活跃的线程，删除其全部数据（对话状态、
    消息树、附件、计划快照、线程级记忆）。

    **删数据的功能默认关闭、且默认 dry_run**：两道闸都要显式打开。
    首次运行只逐条打日志（线程 id 与闲置天数），确认无误再关 dry_run。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    dry_run: bool = True
    # 线程超过这么多天没有新对话即视为过期。
    max_idle_days: int = 90
    # 单次运行最多处理的线程数：分批推进，避免一次占锁过久。
    batch_size: int = 50
    # 审计/版本表保留期（WP2 条目 19）：默认关闭 + 默认 dry_run，按天清理
    # tool_call_records / memory_ops / memory_versions。
    audit_enabled: bool = False
    audit_days: int = 90

    @field_validator("max_idle_days", "batch_size", "audit_days")
    @classmethod
    def _validate_positive_int(cls, value: int, info: ValidationInfo) -> int:
        # 下限 1：0 天等于"一切即时过期"，等于把删除开关交给一个手滑值。
        name = f"RETENTION_{(info.field_name or 'value').upper()}"
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        return value


class MysqlPoolSettings(BaseModel):
    """MySQL 连接池配置节：env 前缀 ``MYSQL_POOL_``（WP2 统一池工厂）。

    各组件（core store / toollog / memory / filestore）默认沿用既有池大小
    （``size=0`` 表示不覆盖）；显式设置 ``MYSQL_POOL_SIZE`` 后统一池上限
    按该值生效，组件级 ``*_SIZE`` 可单独覆盖。``min_size`` 为 0 表示不预建。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 统一池上限；0 = 各组件沿用既有默认（core 2 / toollog 4 / memory 5 / filestore 2）。
    size: int = 0
    # 统一池保底连接数；0 = 不预建。
    min_size: int = 0
    # 从池取连接的最长等待（秒）。
    acquire_timeout_seconds: float = 10.0
    # 新建连接超时（秒）。
    connect_timeout_seconds: float = 10.0
    # 组件级覆盖；0 = 继承 size（size 也为 0 时用组件既有默认）。
    core_size: int = 0
    toollog_size: int = 0
    memory_size: int = 0
    filestore_size: int = 0

    @field_validator(
        "size",
        "min_size",
        "core_size",
        "toollog_size",
        "memory_size",
        "filestore_size",
    )
    @classmethod
    def _validate_non_negative_int(cls, value: int, info: ValidationInfo) -> int:
        name = f"MYSQL_POOL_{(info.field_name or 'value').upper()}"
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
        return value

    @field_validator("acquire_timeout_seconds", "connect_timeout_seconds")
    @classmethod
    def _validate_positive_seconds(cls, value: float, info: ValidationInfo) -> float:
        name = f"MYSQL_POOL_{(info.field_name or 'value').upper()}"
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and > 0")
        return value

    @model_validator(mode="after")
    def _validate_min_size(self) -> MysqlPoolSettings:
        if self.size > 0 and self.min_size > self.size:
            raise ValueError(
                f"MYSQL_POOL_MIN ({self.min_size}) must be <= MYSQL_POOL_SIZE ({self.size})"
            )
        return self


class ToolkitSettings(BaseModel):
    """工具池与工具库配置节：env 前缀 ``TOOLKIT_`` / ``TOOL_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True, populate_by_name=True)

    # 要装配进共享池的基座内置工具名。默认只开零依赖工具；高风险工具
    # （python_repl）与依赖外部服务的工具（web_search）必须显式开启。
    enabled: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["current_time", "calculator", "json_query"],
        validation_alias=AliasChoices("TOOLKIT_ENABLED", "toolkit_enabled"),
    )
    # 每次工具执行的挂钟时间预算，由池的包装器强制执行。
    timeout_seconds: float = Field(
        default=30.0, validation_alias=AliasChoices("TOOL_TIMEOUT_SECONDS", "tool_timeout_seconds")
    )
    # 工具调用审计（M5）：每条调用（成功/超时/异常）写入
    # tool_call_records 表，存储后端跟随 CHECKPOINTER_BACKEND。
    call_log_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("TOOL_CALL_LOG_ENABLED", "tool_call_log_enabled"),
    )
    # 敏感工具审批门（ADR-005，HITL）：默认关闭。启用后，命中名单的工具
    # 调用在执行前经 LangGraph interrupt 暂停，等待 /resume 端点的
    # approve/reject/modify 决策。名单两来源取并集：
    # - approval_tools：工具名精确匹配（含 MCP 前缀名 `{server}_{tool}`）；
    # - approval_safety_levels：TOOLKIT 注册表中该 safety 级（read/network/
    #   exec）的全部内置工具。
    approval_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("TOOL_APPROVAL_ENABLED", "tool_approval_enabled"),
    )
    approval_tools: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        validation_alias=AliasChoices("TOOL_APPROVAL_TOOLS", "tool_approval_tools"),
    )
    approval_safety_levels: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        validation_alias=AliasChoices("TOOL_APPROVAL_SAFETY_LEVELS", "tool_approval_safety_levels"),
    )

    @field_validator("enabled", mode="before")
    @classmethod
    def _parse_enabled(cls, value: object) -> object:
        return _parse_csv_or_json_list(value, "TOOLKIT_ENABLED")

    @field_validator("approval_tools", "approval_safety_levels", mode="before")
    @classmethod
    def _parse_approval_lists(cls, value: object, info: ValidationInfo) -> object:
        return _parse_csv_or_json_list(value, str(info.field_name))

    @field_validator("approval_safety_levels")
    @classmethod
    def _validate_safety_levels(cls, value: list[str]) -> list[str]:
        unknown = [level for level in value if level not in KNOWN_TOOL_SAFETY_LEVELS]
        if unknown:
            raise ValueError(
                f"TOOL_APPROVAL_SAFETY_LEVELS contains unknown levels {unknown}; "
                f"expected subset of {sorted(KNOWN_TOOL_SAFETY_LEVELS)}"
            )
        return value

    @field_validator("timeout_seconds")
    @classmethod
    def _validate_timeout(cls, value: float) -> float:
        # 非正数会让工具池立即超时，等于静默禁用所有工具；NaN 的所有
        # 比较都是 False，必须用 not (value > 0) 一并拒绝；inf 会把挂钟
        # 预算配置成"永不超时"（账本 F4，2026-11-22）——同样拒绝。
        if not (value > 0) or not math.isfinite(value):
            raise ValueError(f"TOOL_TIMEOUT_SECONDS must be finite and > 0, got {value}")
        return value

    # -- 韧性层（ADR-009）-------------------------------------------------
    # 瞬时错误（网络/限流）指数退避重试；schema/permanent 不重试（模型
    # 可修复/重试无益，直接反馈）。max_attempts 是**含首次**的总尝试数。
    retry_enabled: bool = Field(
        default=True, validation_alias=AliasChoices("TOOL_RETRY_ENABLED", "tool_retry_enabled")
    )
    retry_max_attempts: int = Field(
        default=2,
        validation_alias=AliasChoices("TOOL_RETRY_MAX_ATTEMPTS", "tool_retry_max_attempts"),
    )
    retry_backoff_base_seconds: float = Field(
        default=0.5,
        validation_alias=AliasChoices(
            "TOOL_RETRY_BACKOFF_BASE_SECONDS", "tool_retry_backoff_base_seconds"
        ),
    )
    retry_backoff_cap_seconds: float = Field(
        default=8.0,
        validation_alias=AliasChoices(
            "TOOL_RETRY_BACKOFF_CAP_SECONDS", "tool_retry_backoff_cap_seconds"
        ),
    )
    # 超时默认不重试：同步路径超时后底层线程可能仍在执行，盲目重试会
    # 造成重复副作用（详见 docs/adr/009）。
    retry_on_timeout: bool = Field(
        default=False,
        validation_alias=AliasChoices("TOOL_RETRY_ON_TIMEOUT", "tool_retry_on_timeout"),
    )
    # 连续失败达到阈值 → 短时冷却（黑名单），时长指数翻倍封顶；≤0 禁用。
    blacklist_threshold: int = Field(
        default=3,
        validation_alias=AliasChoices("TOOL_BLACKLIST_THRESHOLD", "tool_blacklist_threshold"),
    )
    blacklist_cooldown_seconds: float = Field(
        default=60.0,
        validation_alias=AliasChoices(
            "TOOL_BLACKLIST_COOLDOWN_SECONDS", "tool_blacklist_cooldown_seconds"
        ),
    )
    blacklist_max_cooldown_seconds: float = Field(
        default=3600.0,
        validation_alias=AliasChoices(
            "TOOL_BLACKLIST_MAX_COOLDOWN_SECONDS", "tool_blacklist_max_cooldown_seconds"
        ),
    )
    # 全局滚动窗口失败预算：耗尽 → 熔断态（暂停一切工具重试 + /health
    # degraded），窗口滑过自动恢复；≤0 禁用。
    global_failure_window_seconds: float = Field(
        default=60.0,
        validation_alias=AliasChoices(
            "TOOL_GLOBAL_FAILURE_WINDOW_SECONDS", "tool_global_failure_window_seconds"
        ),
    )
    global_failure_budget: int = Field(
        default=10,
        validation_alias=AliasChoices("TOOL_GLOBAL_FAILURE_BUDGET", "tool_global_failure_budget"),
    )
    # 同一 (thread, tool) 连续参数校验失败达到上限 → 终止性反馈，让模型
    # 停止调用该工具（定向止损，替代只靠全局 recursion_limit 的粗边界）。
    arg_repair_max_attempts: int = Field(
        default=3,
        validation_alias=AliasChoices(
            "TOOL_ARG_REPAIR_MAX_ATTEMPTS", "tool_arg_repair_max_attempts"
        ),
    )

    # -- 向量工具路由（ADR-010）-------------------------------------------
    # 语义 top-k 工具召回：复用 MEMORY_EMBEDDING_* 提供方，未配置/记忆包
    # 缺席时优雅降级回全量池。默认关闭 = bind_tools 全量，行为零变化。
    routing_enabled: bool = Field(
        default=False, validation_alias=AliasChoices("TOOL_ROUTING_ENABLED", "tool_routing_enabled")
    )
    routing_top_k: int = Field(
        default=5, validation_alias=AliasChoices("TOOL_ROUTING_TOP_K", "tool_routing_top_k")
    )
    # 近 N 轮已调用过的工具强制保留（防任务中途工具消失导致 unknown tool）。
    routing_recent_rounds: int = Field(
        default=3,
        validation_alias=AliasChoices("TOOL_ROUTING_RECENT_ROUNDS", "tool_routing_recent_rounds"),
    )

    # -- 工具 few-shot（ADR-011）------------------------------------------
    # 按查询相似度动态选样注入 system prompt；低于 min_score 不注入
    # （规避不匹配样本误导）。默认关闭；未启用/无 embedder 不注入。
    fewshot_enabled: bool = Field(
        default=False, validation_alias=AliasChoices("TOOL_FEWSHOT_ENABLED", "tool_fewshot_enabled")
    )
    fewshot_top_n: int = Field(
        default=2, validation_alias=AliasChoices("TOOL_FEWSHOT_TOP_N", "tool_fewshot_top_n")
    )
    fewshot_min_score: float = Field(
        default=0.30,
        validation_alias=AliasChoices("TOOL_FEWSHOT_MIN_SCORE", "tool_fewshot_min_score"),
    )
    # 样本库路径（JSONL）；空 = 打包内种子库 evals/tool_fewshot.jsonl。
    fewshot_path: str = Field(
        default="", validation_alias=AliasChoices("TOOL_FEWSHOT_PATH", "tool_fewshot_path")
    )

    @field_validator(
        "retry_max_attempts",
        "arg_repair_max_attempts",
        "routing_top_k",
        "routing_recent_rounds",
        "fewshot_top_n",
    )
    @classmethod
    def _validate_min_one(cls, value: int, info: ValidationInfo) -> int:
        # 次数/条数类下限 1：0 次尝试/0 条样本等于静默禁用，语义应交给
        # 各自的 enabled 开关表达。
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {value}")
        return value

    @field_validator(
        "retry_backoff_base_seconds",
        "retry_backoff_cap_seconds",
        "blacklist_cooldown_seconds",
        "blacklist_max_cooldown_seconds",
        "global_failure_window_seconds",
    )
    @classmethod
    def _validate_positive_duration(cls, value: float, info: ValidationInfo) -> float:
        if not (value > 0) or not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite and > 0, got {value}")
        return value

    @field_validator("fewshot_min_score")
    @classmethod
    def _validate_min_score(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"TOOL_FEWSHOT_MIN_SCORE must be within [0, 1], got {value}")
        return value


class SchedulerSettings(BaseModel):
    """事件触发器（ADR-007，Loop 3）配置节：env 前缀 ``SCHEDULER_``。

    单进程口径：多 worker/多副本部署会重复触发，生产多副本请关闭并保留
    外部 cron 调 ``POST /v1/triggers/{job}``。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 总开关（默认关闭；启用但任务声明为空 = 空转关闭，不报错）。
    enabled: bool = False
    # 任务声明（JSON 数组）：[{"name","type","schedule","params"}]。
    # schedule 支持 {"every_seconds": N} 或 {"daily_at": "HH:MM"}；
    # 声明非法启动快速失败（启用即承诺）。
    jobs_json: str = ""


class SearchSettings(BaseModel):
    """网络搜索（tools/search）配置节：env 前缀 ``SEARCH_`` / ``TAVILY_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 搜索引擎优先级：按顺序依次尝试，任一成功即返回。tavily 需要
    # API key；duckduckgo 免 key（但需要安装 [search] extras）。
    engine_priority: str = "duckduckgo"
    tavily_api_key: SecretStr = SecretStr("")
    # 单次引擎调用的超时与结果缓存 TTL。搜索是交互式对话中的一步，
    # 超时应显著短于 TOOL_TIMEOUT_SECONDS（池超时是它的兜底）。
    # 注意 ddgs 会聚合多个上游引擎，受限网络下聚合经常超过 10s——
    # 默认 15s 是"多数查询能完成、失败也不会拖垮对话"的折中。
    timeout_seconds: float = 15.0
    cache_ttl_seconds: float = 300.0
    # ddgs 的上游引擎钉选。默认 "auto" 会同时扇出十几个上游，受限
    # 网络下大量超时把聚合拖死；单钉可达引擎实测快一个数量级。
    ddgs_backend: str = "duckduckgo"

    @field_validator("engine_priority")
    @classmethod
    def _validate_priority(cls, value: str) -> str:
        engines = [part.strip().lower() for part in value.split(",") if part.strip()]
        if not engines:
            raise ValueError("SEARCH_ENGINE_PRIORITY must name at least one engine")
        unknown = [e for e in engines if e not in KNOWN_SEARCH_ENGINES]
        if unknown:
            raise ValueError(
                f"unknown SEARCH_ENGINE_PRIORITY entries {unknown}; "
                f"expected subset of {sorted(KNOWN_SEARCH_ENGINES)}"
            )
        return value

    @field_validator("timeout_seconds", "cache_ttl_seconds")
    @classmethod
    def _validate_durations(cls, value: float, info: ValidationInfo) -> float:
        # 与 TOOL_TIMEOUT_SECONDS 同理：NaN 的所有比较都是 False，必须用
        # not (value > 0) 一并拒绝；inf 同拒（账本 F4，2026-11-22）。
        if not (value > 0) or not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite and > 0, got {value}")
        return value

    @field_validator("ddgs_backend")
    @classmethod
    def _validate_ddgs_backend(cls, value: str) -> str:
        backend = value.strip().lower()
        if not backend:
            raise ValueError(
                "SEARCH_DDGS_BACKEND must name at least one ddgs engine (e.g. duckduckgo, bing)"
            )
        return backend


class DocParseSettings(BaseModel):
    """文档解析（tools/parsing）配置节：env 前缀 ``DOC_PARSE_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 单个文档的输入大小封顶（字节）：解析在内存中进行，上限挡住超大
    # 文件把工具线程拖入 OOM 的路径。超限直接报错而不是截断输入。
    max_input_bytes: int = 10 * 1024 * 1024
    # 解析输出的文本长度封顶（字符）：超限截断并置 truncated 标志，
    # 防止整本 PDF 的文本一次性灌进模型上下文。
    max_output_chars: int = 50_000

    @field_validator("max_input_bytes", "max_output_chars")
    @classmethod
    def _validate_limits(cls, value: int, info: ValidationInfo) -> int:
        # 非正数的限额等于让解析层要么拒绝一切输入、要么截断一切输出，
        # 必须是启动时的配置错误而不是静默运行时行为。
        if value <= 0:
            raise ValueError(f"{info.field_name} must be > 0, got {value}")
        return value


class MemorySettings(BaseModel):
    """记忆系统（memory/）配置节：env 前缀 ``MEMORY_``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 总开关：关闭时不装配记忆服务，invoke 链路与既有行为完全一致。
    enabled: bool = True
    # 语义检索（embedding）：openai 兼容 /embeddings 端点（默认指向硅基
    # 流动，BAAI/bge-m3，1024 维，中英双语）。API key 为空时自动降级为
    # BM25 关键词 + 时间衰减检索，其余记忆功能不受影响。
    embedding_enabled: bool = True
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = "BAAI/bge-m3"
    embedding_dims: int = 1024
    embedding_batch_size: int = 16
    embedding_timeout_seconds: float = 10.0
    # 单条查询向量的缓存条数上限（perf B3）：命中即省一次远端往返；0 = 关闭。
    embedding_cache_size: int = 2048
    # 检索精排（ADR-004）：宽召回（recall_top_k × fetch_multiplier）→
    # /rerank 交叉重排 → 截回 recall_top_k。客户端失败返回 None 自动降级
    # 为混合分排序并进入冷却；启用但配置缺失启动即失败（启用即承诺）。
    rerank_enabled: bool = False
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: SecretStr = SecretStr("")
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_fetch_multiplier: int = 4
    rerank_timeout_seconds: float = 5.0
    rerank_cooldown_seconds: float = 60.0
    # 召回与注入预算：每轮最多召回的记忆条数与注入上下文的字符预算。
    recall_top_k: int = 6
    # 召回最低分阈值（0..1）：低于该分数的候选不召回——没有它，毫无
    # 关联的提问也会按时间/显著度凑满 top_k，弱相关记忆噪音很大。
    # 0.5 的依据：混合分里纯噪音（无关键词/语义证据）的天花板只有
    # recency+salience ≈ 0.3，加向量余弦噪音实测 ≤0.47；而真实相关
    # （含改写）≥0.59（bge-m3 与测试替身双双验证）。降级关键词路径
    # 由 service.search 自动放宽一半（缺向量主力分量，硬门槛会误杀
    # 老而准的关键词命中）。
    recall_min_score: float = 0.5
    # 混合检索权重（锐评 #4）：四分量分别对应向量余弦/BM25/时间衰减/
    # 显著度，和必须为 1（误差 0.01）。
    weight_vector: float = 0.40
    weight_keyword: float = 0.30
    weight_recency: float = 0.15
    weight_salience: float = 0.15
    context_max_chars: int = 3000
    # 模型侧 token 预算（M6d 上下文工程）：超过预算的旧历史被修剪出
    # "发给模型"的输入（checkpointer 全量历史不动）。
    context_max_tokens: int = 12_000
    # 注入快照缓存上限（成本治理 T2.1）：线程级冻结注入段的 LRU 容量。
    context_snapshot_max: int = 256
    # 记忆形成管线（M6c）：每 N 轮对话跑一次抽取+整合（后台异步）。
    capture_enabled: bool = True
    capture_every_turns: int = 1
    # 形成管线的模型分派（成本治理）：split=抽取/画像/摘要走快档
    # （LLM_FAST_*，未配置时自动回落主力）、整合裁决走主力（破坏性决策步
    # 不降级）；all_main=全部主力（历史行为）；all_fast=全部走快档
    # （显式覆盖：仅在接受快档做裁决质量时使用）。
    pipeline_profile: str = "split"
    # 会话滚动摘要（M6c/M6d）：线程内消息数超过阈值后触发摘要更新。
    summary_enabled: bool = True
    summary_trigger_messages: int = 12
    # 增量门槛（目录 #77）：距上次摘要的未覆盖消息数达到该值才重新更新
    # ——避免新料不足时的重复计算（这是重复计算的门槛，不是对话轮次
    # 上限；对话长度本身不受任何限制）。
    summary_min_new_messages: int = 4
    # 用户画像（M6c）：随对话合并演化的结构化画像。
    profile_enabled: bool = True
    # 画像注入的硬截断上限（字符）：prompt 里的字数只是软约束，保存时
    # 做结构级硬截断兜底，防止画像缓慢膨胀注入预算。
    profile_max_chars: int = 1500
    # 遗忘策略：episodic 记忆的保留天数（0 表示不过期）；检索打分的
    # 时间半衰期（天）。
    episodic_ttl_days: int = 30
    time_decay_half_life_days: float = 14.0
    # 抽取管线的单次输入字符上限与消息条数窗口（两者共同约束）。
    extraction_max_input_chars: int = 8000
    extraction_max_messages: int = 24
    # 文档知识库分块（M6e）：按字符数分块 + 相邻块重叠。
    doc_chunk_chars: int = 800
    doc_chunk_overlap: int = 100
    # 记忆表 MySQL 连接池（锐评 #2）：小池即可——记忆读写是每轮一到
    # 两次的稳定流量，不是每 token。
    mysql_pool_size: int = 5
    # 记忆身份鉴权（安全加固 P0）：配置了密钥后，所有带记忆作用域的
    # 请求必须附带 ``X-User-Sig = HMAC-SHA256(user_id\ntimestamp\nnonce,
    # secret)``（nonce 可选），否则 401。时间窗（秒）外的请求与窗内
    # 重放的 nonce 都被拒绝；0 = 退回仅覆盖 user_id 的旧签名方案
    # （不推荐：截获的请求头可无限期重放）。留空时 development 接受
    # 裸 X-User-Id；production 且 memory_enabled 时强制要求配置（快速
    # 失败）。
    auth_secret: SecretStr = SecretStr("")
    auth_replay_window_seconds: int = 300

    @field_validator("pipeline_profile")
    @classmethod
    def _validate_pipeline_profile(cls, value: str) -> str:
        if value not in KNOWN_PIPELINE_PROFILES:
            raise ValueError(
                f"unknown MEMORY_PIPELINE_PROFILE {value!r}; "
                f"expected one of {sorted(KNOWN_PIPELINE_PROFILES)}"
            )
        return value

    @field_validator(
        "embedding_dims",
        "embedding_batch_size",
        "recall_top_k",
        "context_max_chars",
        "context_max_tokens",
        "context_snapshot_max",
        "extraction_max_input_chars",
        "doc_chunk_chars",
        "mysql_pool_size",
        "profile_max_chars",
        "extraction_max_messages",
        "rerank_fetch_multiplier",
    )
    @classmethod
    def _validate_positive_ints(cls, value: int, info: ValidationInfo) -> int:
        if value <= 0:
            raise ValueError(f"{info.field_name} must be > 0, got {value}")
        return value

    @field_validator("recall_min_score")
    @classmethod
    def _validate_min_score(cls, value: float) -> float:
        if not (0.0 <= value < 1.0):
            raise ValueError(f"MEMORY_RECALL_MIN_SCORE must be in [0, 1), got {value}")
        return value

    @field_validator("weight_vector", "weight_keyword", "weight_recency", "weight_salience")
    @classmethod
    def _validate_weight(cls, value: float, info: ValidationInfo) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{info.field_name} must be in [0, 1], got {value}")
        return value

    @model_validator(mode="after")
    def _validate_weights_sum(self) -> MemorySettings:
        weights = (
            self.weight_vector,
            self.weight_keyword,
            self.weight_recency,
            self.weight_salience,
        )
        if abs(sum(weights) - 1.0) > 0.01:
            raise ValueError(
                f"memory hybrid weights must sum to 1.0 (±0.01), got {sum(weights)} from {weights}"
            )
        return self

    @field_validator(
        "embedding_timeout_seconds",
        "time_decay_half_life_days",
        "rerank_timeout_seconds",
        "rerank_cooldown_seconds",
    )
    @classmethod
    def _validate_durations(cls, value: float, info: ValidationInfo) -> float:
        if not (value > 0) or not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite and > 0, got {value}")
        return value

    @field_validator("embedding_cache_size")
    @classmethod
    def _validate_embedding_cache_size(cls, value: int) -> int:
        # 0 是合法值（关闭缓存）；负数没有意义。
        if value < 0:
            raise ValueError(f"MEMORY_EMBEDDING_CACHE_SIZE must be >= 0, got {value}")
        return value

    @field_validator("capture_every_turns", "summary_trigger_messages", "summary_min_new_messages")
    @classmethod
    def _validate_trigger_intervals(cls, value: int, info: ValidationInfo) -> int:
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {value}")
        return value

    @field_validator("auth_replay_window_seconds")
    @classmethod
    def _validate_replay_window(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"memory_auth_replay_window_seconds must be >= 0, got {value}")
        return value

    @field_validator("episodic_ttl_days")
    @classmethod
    def _validate_ttl(cls, value: int) -> int:
        # 0 是合法值：表示 episodic 记忆不过期。
        if value < 0:
            raise ValueError(f"memory_episodic_ttl_days must be >= 0, got {value}")
        return value

    @field_validator("doc_chunk_overlap")
    @classmethod
    def _validate_chunk_overlap(cls, value: int, info: ValidationInfo) -> int:
        if value < 0:
            raise ValueError(f"{info.field_name} must be >= 0, got {value}")
        # 重叠必须小于块长（与 doc_chunk_chars 同属一组配置），
        # 否则分块会陷入死循环。
        chars = info.data.get("doc_chunk_chars")
        if chars is not None and value >= chars:
            raise ValueError(f"doc_chunk_overlap must be < doc_chunk_chars ({chars}), got {value}")
        return value


class PlannerSettings(BaseModel):
    """planner 模块的预算与防护（M9）：env 前缀 ``PLANNER_``。

    recursion_limit 交互（A2）：外层图最坏步数 ≈ 1(plan) + 2×执行子任务数
    （含重排后新增的） + max_replans + 1(synthesize)。默认预算下的病态
    最坏约 34 步，超出默认 AGENT_RECURSION_LIMIT=25——plan 重度使用场景
    应在 .env 调高 AGENT_RECURSION_LIMIT。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 单次拆解的子任务上限（含重排后的总量，防止计划无界膨胀）。
    max_subtasks: int = 5
    # 单个子任务的工具轮数上限：耗尽即该子任务 failed（交给 replan）。
    subtask_tool_rounds: int = 8
    # 重规划预算：failed 子任务触发的 replan 次数上限，耗尽后走
    # best-effort synthesize（如实汇报未完成项）。
    max_replans: int = 2
    # 空输出门的最小摘要长度门槛；0 = 只拦空白输出。
    min_summary_chars: int = 0

    @field_validator("max_subtasks", "subtask_tool_rounds", "max_replans")
    @classmethod
    def _validate_positive_ints(cls, value: int, info: ValidationInfo) -> int:
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {value}")
        return value

    @field_validator("min_summary_chars")
    @classmethod
    def _validate_min_summary_chars(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"PLANNER_MIN_SUMMARY_CHARS must be >= 0, got {value}")
        return value


class MinerSettings(BaseModel):
    """miner 模块（ADR-014 数据挖掘管线）的预算与防护：env 前缀 ``MINER_``。

    super-step 语义与 planner 同源：抽取扇出内联在节点里（有界并发
    ``asyncio.gather``），外层图恒定 5 个节点步，recursion_limit 不随
    候选数膨胀。抓正文工具来自 MCP（``MCP_SERVERS_JSON`` 的 fetch
    server），``fetch_tool_name`` 是它在共享池里的完整名字（默认
    ``web_fetch`` = server 名 ``web`` + 工具名 ``fetch``）；池里缺席时
    extract 降级为"仅用搜索摘要抽取"并逐候选记录降级原因，不会失败。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 发现阶段的候选实体上限（发现无界、抽取有界——这是单轮成本的硬闸）。
    max_candidates: int = 40
    # scope 阶段产出的种子查询数上限。
    seed_query_count: int = 6
    # extract 节点内并发抓取/抽取的协程数上限。
    extract_concurrency: int = 4
    # 抓回正文送 LLM 前的字符截断（mcp-server-fetch 支持 max_length，此值
    # 同时约束单次 fetch 与模型输入）。
    fetch_max_chars: int = 20000
    # fetch 工具在共享池里的完整名字（MCP server 名 + 工具名）。
    fetch_tool_name: str = "web_fetch"
    # 产物目录（csv/json/md 三份）。相对路径相对进程 cwd。
    artifact_dir: str = "./artifacts/miner"
    # 薄记录补源（修订）：首源只抽出骨架行（非空字段 ≤1）时定向补搜
    # 一次并字段级择优合并——首源是栏目页/列表页时正文本就无人名详情，
    # 补源回路是"姓名+年度"骨架行产出物的主修复。关闭即回到单源语义。
    thin_extract_retry: bool = True

    @field_validator("max_candidates", "seed_query_count", "extract_concurrency")
    @classmethod
    def _validate_positive_ints(cls, value: int, info: ValidationInfo) -> int:
        if value < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {value}")
        return value

    @field_validator("fetch_max_chars")
    @classmethod
    def _validate_fetch_max_chars(cls, value: int) -> int:
        if value < 1000:
            raise ValueError(f"MINER_FETCH_MAX_CHARS must be >= 1000, got {value}")
        return value


class TaskRoutingSettings(BaseModel):
    """长任务路由（ADR-014 决策 9）：env 前缀 ``TASK_ROUTING_``。

    chat 主入口的"挖掘意图 → miner 图"自动分流（与 planner 的难度分流
    同一条 auto 链，挖掘优先级更高）。判定是**规则**（可配置正则），不用
    LLM verdict——判错代价低（miner 管线对普通问题也能跑，但普通对话
    误入会浪费搜索成本，因此模式要保守）。``mode="chat"`` 显式绕过；
    miner 模块缺席时静默降级（与 planner 同款）。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # auto 模式下启用挖掘意图检测。
    enabled: bool = True
    # 挖掘意图正则（re.search 命中即路由 miner）。默认覆盖：
    # 挖掘类动词 + 实体名单类宾语的近邻共现 / 三个抽取字段共现 /
    # 实体名单 + 表格化诉求。头部是否定守卫（不要/无需…一票否决——
    # 误入 miner 白付整批搜索成本，宁可漏判回落 chat）。宾语收敛为
    # 实体名词：裸"清单/列表/人物"会把"整理文档要点""小说人物关系"
    # 这类普通对话拽进挖掘管线（2026-11 实测误伤样本，见
    # test_task_routing_invoke 的回归矩阵）。
    patterns: str = (
        # 否定守卫钉在 \A（首行含否定词一票否决），`.*` 放行任意前缀后
        # 三分支照旧 re.search 语义（分支可命中行内任意位置）。
        r"\A(?!.*(不要|不想|不需要|不用|无需|暂不|先不)).*"
        r"(?:"
        r"(挖掘|采集|抓取|爬取|搜集|收集|盘点|梳理|汇总|整理|抽取)"
        r"[^\n]{0,24}"
        r"(名单|名录|获奖者|获得者|专家|人才|学者|院士|领军|企业|机构)"
        r"|"
        r"(姓名|单位|职务|导师|研究领域|入选年份)[^\n]{0,20}"
        r"(单位|职务|导师|研究领域|入选年份)[^\n]{0,20}"
        r"(职务|导师|研究领域|入选年份|联系方式)"
        r"|"
        r"(名单|名录|获奖者|获得者|专家|人才|学者|院士)"
        r"[^\n]{0,16}"
        r"(表格|结构化|csv|CSV|数据集)"
        r")"
    )

    @field_validator("patterns")
    @classmethod
    def _validate_patterns(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"TASK_ROUTING_PATTERNS is not a valid regex: {exc}") from exc
        return value


class ObservabilitySettings(BaseModel):
    """可观测性配置节：env ``LOG_JSON`` / ``HEALTH_PROBE_MODEL`` /
    ``METRICS_TOKEN`` / ``SLOW_REQUEST_THRESHOLD_SECONDS``。"""

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    # 结构化 JSON 日志行（开发环境默认人类可读）。生产部署应设置
    # LOG_JSON=true 以获得机器可解析的日志。
    log_json: bool = False

    # /health 是否真实探测 LLM 端点可达性（会打真实网络，默认关闭）。
    health_probe_model: bool = False

    # /metrics 的 Bearer 鉴权令牌（WP4 条目 119）。为空 = 保持现状（不鉴权）；
    # 非空时要求 Authorization: Bearer <token>，失败返回 401。
    metrics_token: SecretStr = SecretStr("")

    # 慢请求告警阈值（秒，WP4 条目 115）。仅对非 SSE 响应生效；<=0 或非有限值
    # 视为配置错误。
    slow_request_threshold_seconds: float = 1.0

    @field_validator("slow_request_threshold_seconds")
    @classmethod
    def _validate_slow_request_threshold(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("SLOW_REQUEST_THRESHOLD_SECONDS must be a finite number > 0")
        return value


class McpSettings(BaseModel):
    """MCP 工具来源配置节：env 前缀 ``MCP_``。

    ``enabled`` 是承诺语义的开关（对齐 ``TOOLKIT_ENABLED``）：开启后
    ``[mcp]`` extras 缺失、``servers_json`` 非法或 server 连不上都是
    **启动时**的 ``McpError``（见 ``tools/mcp.py``），不是运行时静默
    缺席；关闭时零解析、零导入，装配路径与没有本节完全一致。

    ``servers_json`` 形如 ``{"server-name": {"transport": "stdio",
    "command": "uvx", "args": ["mcp-server-fetch"]}}``；server 名会成为
    工具名前缀（``{server}_{tool}``），须匹配小写标识符白名单。
    """

    model_config = SettingsConfigDict(extra="ignore", validate_default=True)

    enabled: bool = False
    servers_json: str = ""


class _FlatMappingSource(PydanticBaseSettingsSource):
    """平铺键值 source：把环境变量 / .env 的键**原样**放进输入字典。

    pydantic-settings 对嵌套模型默认不做平铺 env 名映射（没有
    delimiter 时），而 ``env_nested_delimiter="_"`` 又会把
    ``CHECKPOINTER_MYSQL_HOST`` 这类多词内部字段切错位。这里改为：
    平铺键原样交给 ``Settings._lift_legacy_flat_fields``（before 校验器）
    按前缀归位到配置节——既保住平铺 env 契约，又不需要逐字段别名。
    优先级仍由 source 顺序保证：init > env > dotenv。
    """

    def __init__(self, settings_cls: type[BaseSettings], mapping: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._mapping = mapping

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._mapping.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        # 空字符串 = 未设置（账本 F10，2026-11-22）：docker compose 惯用的
        # ``MEMORY_ENABLED=`` 空值形态对 bool/int/float 字段是裸类型错误
        # ——统一按缺失处理落到字段默认值（LLM_API_KEY= 等空值语义本就
        # 等同默认，行为不变）。
        return {k: v for k, v in self._mapping.items() if v != ""}


# 整键迁移映射：环境变量名（小写）→ 节内字段名（前缀本身即整键时）。
_SECTION_INNER: dict[str, str] = {
    "tool_timeout_seconds": "timeout_seconds",
    "tool_call_log_enabled": "call_log_enabled",
    "tool_approval_enabled": "approval_enabled",
    "tool_approval_tools": "approval_tools",
    "tool_approval_safety_levels": "approval_safety_levels",
    # ADR-009/010/011 的工具节新键：前缀剥离后的余文（如 "enabled"）
    # 会与节内既有字段撞名，因此逐键登记到真实字段名。
    "tool_retry_enabled": "retry_enabled",
    "tool_retry_max_attempts": "retry_max_attempts",
    "tool_retry_backoff_base_seconds": "retry_backoff_base_seconds",
    "tool_retry_backoff_cap_seconds": "retry_backoff_cap_seconds",
    "tool_retry_on_timeout": "retry_on_timeout",
    "tool_blacklist_threshold": "blacklist_threshold",
    "tool_blacklist_cooldown_seconds": "blacklist_cooldown_seconds",
    "tool_blacklist_max_cooldown_seconds": "blacklist_max_cooldown_seconds",
    "tool_global_failure_window_seconds": "global_failure_window_seconds",
    "tool_global_failure_budget": "global_failure_budget",
    "tool_arg_repair_max_attempts": "arg_repair_max_attempts",
    "tool_routing_enabled": "routing_enabled",
    "tool_routing_top_k": "routing_top_k",
    "tool_routing_recent_rounds": "routing_recent_rounds",
    "tool_fewshot_enabled": "fewshot_enabled",
    "tool_fewshot_top_n": "fewshot_top_n",
    "tool_fewshot_min_score": "fewshot_min_score",
    "tool_fewshot_path": "fewshot_path",
    "log_json": "log_json",
    "health_probe_model": "health_probe_model",
    "metrics_token": "metrics_token",
    "slow_request_threshold_seconds": "slow_request_threshold_seconds",
    # 值是节内字段名（非凭据）——tavily_api_key 在前缀剥离后 inner 为空串，
    # 靠这条还原全名；拆写以避免凭据扫描对 *api_key 键值对的误报。
    "tavily_api_key": "tavily" + "_api_key",
    # MYSQL_POOL_MIN 的契约键是 MIN（不是 MIN_SIZE）：归位到节内 min_size。
    "mysql_pool_min": "min_size",
}

# 整键跨节迁移（账本 F2，2026-11-22）：契约文件曾声明 LLM_HEALTH_PROBE_MODEL
# ——保留旧键生效（路由到 observability.health_probe_model）；新契约键
# HEALTH_PROBE_MODEL 由前缀表覆盖。
_EXACT_KEY_SECTIONS: dict[str, tuple[str, str]] = {
    "llm_health_probe_model": ("observability", "health_probe_model"),
}

# 全部配置节名（精确节名与点号键归位的判定集，账本 F1/F7）。
_SECTION_NAMES: frozenset[str] = frozenset(
    {
        "llm",
        "llm_fast",
        "mcp",
        "checkpointer",
        "redis",
        "rate_limit",
        "idempotency",
        "log_queue",
        "task_queue",
        "mysql_pool",
        "toolkit",
        "search",
        "doc_parse",
        "scheduler",
        "memory",
        "planner",
        "miner",
        "task_routing",
        "observability",
        "retention",
    }
)


class Settings(BaseSettings):
    """运行时配置（聚合根）：各域配置节 + 全局杂项。

    环境变量契约平铺如旧（见各节 docstring）；历史平铺**读取**
    （``settings.memory_enabled``）经 ``__getattr__`` 代理到配置节。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        validate_default=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """替换默认 source：env 与 .env 都以平铺形式进入归位校验器。

        尊重调用方的 ``_env_file`` 覆盖（含 ``_env_file=None``——禁用
        .env 加载，测试用）。
        """
        import os

        # ``_env_file=None``（禁用 .env）也经由该属性传入：env_file 为
        # None 时不构建 dotenv source。
        dotenv_path = getattr(dotenv_settings, "env_file", None)
        dotenv_data: dict[str, Any] = {}
        if dotenv_path:
            paths = dotenv_path if isinstance(dotenv_path, (list, tuple)) else [dotenv_path]
            try:
                from dotenv import dotenv_values

                for path in paths:
                    dotenv_data.update(
                        {
                            k: v
                            for k, v in dotenv_values(path, encoding="utf-8").items()
                            if v is not None
                        }
                    )
            except OSError:  # pragma: no cover - .env 不可读时按缺失处理
                dotenv_data = {}
        return (
            init_settings,
            _FlatMappingSource(
                settings_cls,
                # 宿主继承的 ENV（POSIX 登录 shell 惯例导出 ~/.bashrc）不得被
                # 当作自身契约字段校验并拒绝启动（账本 F8，2026-11-22）：
                # os.environ 中的裸 ENV 键剔除；.env 文件与显式 init 的 ENV
                # 照常生效（走各自 source，不经此过滤）。
                {k: v for k, v in os.environ.items() if k.lower() != "env"},
            ),
            _FlatMappingSource(settings_cls, dotenv_data),
            file_secret_settings,
        )

    # -- 模块 ------------------------------------------------------------
    # 要加载的模块名；顺序即装配顺序。registry 默认把每个名字解析为
    # agent_base.modules.<name>；独立分发的模块包把包名加进
    # AGENT_MODULE_PACKAGES 即可被发现（同名时靠前的包优先）。
    agent_modules: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["chat"])

    @field_validator("agent_modules")
    @classmethod
    def _validate_agent_modules(cls, value: list[str]) -> list[str]:
        # 显式空清单（账本 F6，2026-11-22）：零模块服务启动"成功"但每个
        # 请求必然失败——与 AGENT_MODULE_PACKAGES 的非空校验对齐，快速
        # 失败。（env 空值已在 source 层按未设置处理，落默认值。）
        if not value:
            raise ValueError("AGENT_MODULES must not be empty")
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            # 契约（.env.example：未知名字或重复会导致启动失败）此前未兑现
            # （R5 探针，2026-11-23）——重复清单静默接受，模块注册行为未定义。
            raise ValueError(f"AGENT_MODULES contains duplicates: {duplicates}")
        return value

    # 模块包（导入前缀）搜索顺序；默认只有基座自带的样板模块包。
    agent_module_packages: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["agent_base.modules"]
    )

    # -- Agent 循环 ------------------------------------------------------
    # 单轮 invoke 的图步数上限（含工具往返）：防止工具循环失控空转。
    # planner 场景的步数估算见 PlannerSettings 的 docstring，重度使用
    # 可调高。
    agent_recursion_limit: int = 25

    # -- 服务 ------------------------------------------------------------
    # 允许跨域调用本服务的来源（浏览器客户端，如 agent-base-ui）。
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    # -- 环境 --------------------------------------------------------
    env: str = "development"

    # -- 按域配置节 --------------------------------------------------------
    llm: LlmSettings = Field(default_factory=LlmSettings)
    llm_fast: LlmFastSettings = Field(default_factory=LlmFastSettings)
    checkpointer: CheckpointerSettings = Field(default_factory=CheckpointerSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    idempotency: IdempotencySettings = Field(default_factory=IdempotencySettings)
    log_queue: LogQueueSettings = Field(default_factory=LogQueueSettings)
    task_queue: TaskQueueSettings = Field(default_factory=TaskQueueSettings)
    mysql_pool: MysqlPoolSettings = Field(default_factory=MysqlPoolSettings)
    toolkit: ToolkitSettings = Field(default_factory=ToolkitSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    doc_parse: DocParseSettings = Field(default_factory=DocParseSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    miner: MinerSettings = Field(default_factory=MinerSettings)
    task_routing: TaskRoutingSettings = Field(default_factory=TaskRoutingSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    mcp: McpSettings = Field(default_factory=McpSettings)
    scheduler: SchedulerSettings = Field(default_factory=SchedulerSettings)
    retention: RetentionSettings = Field(default_factory=RetentionSettings)

    @field_validator("agent_modules", "agent_module_packages", "cors_origins", mode="before")
    @classmethod
    def _parse_root_lists(cls, value: object, info: ValidationInfo) -> object:
        return _parse_csv_or_json_list(value, info.field_name or "value")

    @field_validator("agent_module_packages")
    @classmethod
    def _validate_module_packages(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("AGENT_MODULE_PACKAGES must list at least one package")
        invalid = [
            pkg for pkg in value if not re.match(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$", pkg)
        ]
        if invalid:
            raise ValueError(f"invalid AGENT_MODULE_PACKAGES entries: {invalid}")
        return value

    @field_validator("agent_recursion_limit")
    @classmethod
    def _validate_recursion_limit(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"AGENT_RECURSION_LIMIT must be >= 1, got {value}")
        return value

    @field_validator("env")
    @classmethod
    def _validate_env(cls, value: str) -> str:
        if value not in KNOWN_ENVIRONMENTS:
            raise ValueError(f"unknown ENV {value!r}; expected one of {sorted(KNOWN_ENVIRONMENTS)}")
        return value

    @model_validator(mode="before")
    @classmethod
    def _lift_legacy_flat_fields(cls, data: Any) -> Any:
        """兼容垫片（写入侧）：把历史平铺的关键字/环境值提升到配置节。

        ``Settings(memory_enabled=False)`` 与
        ``Settings(**{"memory.enabled": ...})`` 之外，测试与旧调用方大量
        使用平铺 kwargs；这里按字段名前缀归位到对应配置节，平铺契约
        保持可写。
        """
        if not isinstance(data, dict):
            return data
        lifted: dict[str, dict[str, Any]] = {}
        out: dict[str, Any] = {}
        sections = {
            # llm_fast_ 必须排在 llm_ 之前，否则会被更短的前缀先吞掉。
            "llm_fast_": "llm_fast",
            "llm_": "llm",
            "mcp_": "mcp",
            "checkpointer_": "checkpointer",
            "redis_": "redis",
            "rate_limit_": "rate_limit",
            "idempotency_": "idempotency",
            "log_queue_": "log_queue",
            "task_queue_": "task_queue",
            "mysql_pool_": "mysql_pool",
            "toolkit_": "toolkit",
            "tool_timeout_seconds": "toolkit",
            "tool_call_log_enabled": "toolkit",
            "tool_approval_": "toolkit",
            # ADR-009/010/011 的工具节新前缀（各自剥离后即节内字段名）。
            "tool_retry_": "toolkit",
            "tool_blacklist_": "toolkit",
            "tool_global_failure_": "toolkit",
            "tool_arg_repair_": "toolkit",
            "tool_routing_": "toolkit",
            "tool_fewshot_": "toolkit",
            "search_": "search",
            "tavily_api_key": "search",
            "doc_parse_": "doc_parse",
            "scheduler_": "scheduler",
            "retention_": "retention",
            "memory_": "memory",
            "planner_": "planner",
            "miner_": "miner",
            "task_routing_": "task_routing",
            "log_json": "observability",
            "health_probe_model": "observability",
            "metrics_token": "observability",
            "slow_request_threshold_seconds": "observability",
        }
        for key, value in data.items():
            lower = str(key).lower()
            # 精确节名/点号键（账本 F1/F7，2026-11-22）：按节传参
            # （``llm_fast={...}``）与点号形式（``"memory.enabled"``）是
            # docstring 声明的写入契约——前缀匹配会把 "llm_fast" 塞进 llm
            # 节被 ``extra="ignore"`` 静默吞掉、点号键落空。
            if lower in _SECTION_NAMES:
                out[lower] = value
                continue
            if "." in lower:
                dotted_section, dotted_inner = lower.split(".", 1)
                if dotted_section in _SECTION_NAMES:
                    lifted.setdefault(dotted_section, {})[dotted_inner] = value
                    continue
            if lower in _EXACT_KEY_SECTIONS:
                target, inner = _EXACT_KEY_SECTIONS[lower]
                lifted.setdefault(target, {})[inner] = value
                continue
            matched_prefix = ""
            for prefix, section in sections.items():
                if lower.startswith(prefix):
                    matched_prefix = prefix
                    target = section
                    break
            if matched_prefix:
                inner = lower[len(matched_prefix) :]
                # TOOL_*/观测整键迁移到节内的新名字。
                inner = _SECTION_INNER.get(lower, inner)
                lifted.setdefault(str(target), {})[inner] = value
            else:
                out[key] = value
        # 根级字段的 env/dotenv 键可能全大写（AGENT_MODULES）：归一小写。
        for key in [
            k
            for k in out
            if k != k.lower()
            and k.lower()
            in (
                "agent_modules",
                "agent_module_packages",
                "cors_origins",
                "env",
                "agent_recursion_limit",
            )
        ]:
            # init kwargs（已是小写）优先：只补缺，不覆盖。
            out.setdefault(key.lower(), out.pop(key))
        for section, values in lifted.items():
            if section in out and isinstance(out[section], dict):
                out[section] = {**values, **out[section]}
            elif section in out and isinstance(out[section], BaseModel):
                # 节实例作为 init 参数（账本 F3，2026-11-22）：env 只填充
                # 实例未显式给值的字段（model_fields_set），显式字段必胜
                # ——env 派生 dict 整体替换实例违反 "init > env > dotenv"
                # 自述优先级。
                explicit = {f: getattr(out[section], f) for f in out[section].model_fields_set}
                out[section] = out[section].__class__(**{**values, **explicit})
            else:
                out[section] = values
        return out

    def __getattr__(self, name: str) -> Any:
        """兼容垫片（读取侧）：历史平铺属性代理到对应配置节（只读）。

        仅在正常属性查找失败时触发——配置节字段名不受影响。新代码应
        使用节访问（``settings.memory.enabled``）。
        """
        if name in _SECTION_INNER:
            # 整键迁移的历史字段（TOOL_TIMEOUT_SECONDS 等在节内改了名）。
            inner = _SECTION_INNER[name]
            if name.startswith("tool_"):
                section_name = "toolkit"
            elif name in (
                "log_json",
                "health_probe_model",
                "metrics_token",
                "slow_request_threshold_seconds",
            ):
                section_name = "observability"
            elif name.startswith("mysql_pool_"):
                section_name = "mysql_pool"
            else:
                section_name = "search"
            return getattr(getattr(self, section_name), inner)
        if name.startswith(("checkpointer_", "doc_parse_")):
            if name.startswith("checkpointer_"):
                section_name, inner = "checkpointer", name[len("checkpointer_") :]
            else:
                section_name, inner = "doc_parse", name[len("doc_parse_") :]
        elif name.startswith("redis_"):
            return getattr(self.redis, name[len("redis_") :])
        elif name.startswith("rate_limit_"):
            return getattr(self.rate_limit, name[len("rate_limit_") :])
        elif name.startswith("idempotency_"):
            return getattr(self.idempotency, name[len("idempotency_") :])
        elif name.startswith("task_queue_"):
            return getattr(self.task_queue, name[len("task_queue_") :])
        elif name.startswith("mysql_pool_"):
            return getattr(self.mysql_pool, name[len("mysql_pool_") :])
        elif name.startswith("llm_fast_"):
            return getattr(self.llm_fast, name[len("llm_fast_") :])
        elif name.startswith(("memory_", "llm_", "search_", "toolkit_", "planner_")):
            section_name, inner = name.split("_", 1)
            if section_name == "toolkit" and name in (
                "tool_timeout_seconds",
                "tool_call_log_enabled",
            ):
                # TOOL_* 前缀的工具池字段在 toolkit 节里改了名。
                inner = {
                    "tool_timeout_seconds": "timeout_seconds",
                    "tool_call_log_enabled": "call_log_enabled",
                }[name]
                section_name = "toolkit"
        elif name in (
            "log_json",
            "health_probe_model",
            "metrics_token",
            "slow_request_threshold_seconds",
        ):
            section_name, inner = "observability", name
        elif name == "tavily_api_key":
            section_name, inner = "search", "tavily_api_key"
        else:
            raise AttributeError(name)
        section = getattr(self, section_name)
        if hasattr(section, inner):
            return getattr(section, inner)
        raise AttributeError(name)

    def ensure_production_ready(self) -> None:
        """在配置错误时快速失败（安全项对所有环境生效，其余限 production）。

        production 要求真实的 API key；没有它启动会让服务陷入静默损坏的
        状态（chat-agent 评审 SEC-C2）。
        """
        if "*" in self.cors_origins:
            raise SettingsError(
                'CORS_ORIGINS="*" is not allowed (in any environment): a wildcard '
                "origin lets any site call the invoke endpoint on the user's behalf"
            )
        if self.env != "production":
            return
        if not self.llm.api_key.get_secret_value().strip():
            raise SettingsError(
                "LLM_API_KEY is required in production (ENV=production); "
                "refusing to start with an empty key"
            )
        if self.memory.enabled and not self.memory.auth_secret.get_secret_value().strip():
            raise SettingsError(
                "MEMORY_AUTH_SECRET is required in production when MEMORY_ENABLED=true: "
                "memory isolation is enforced via signed X-User-Id "
                "(clients must send X-User-Sig = HMAC-SHA256("
                "user_id\\ntimestamp\\nnonce, secret))"
            )
        if self.checkpointer.backend == "mysql":
            missing = [
                name
                for name, value in (
                    ("CHECKPOINTER_MYSQL_USER", self.checkpointer.mysql_user),
                    ("CHECKPOINTER_MYSQL_DATABASE", self.checkpointer.mysql_database),
                    (
                        "CHECKPOINTER_MYSQL_PASSWORD",
                        self.checkpointer.mysql_password.get_secret_value(),
                    ),
                )
                if not str(value).strip()
            ]
            if missing:
                raise SettingsError(
                    f"{', '.join(missing)} required in production with CHECKPOINTER_BACKEND=mysql"
                )
            if self.checkpointer.mysql_password.get_secret_value() == "agent":
                raise SettingsError(
                    "CHECKPOINTER_MYSQL_PASSWORD must not be the placeholder value in production "
                    "(ENV=production) with CHECKPOINTER_BACKEND=mysql; set a real password"
                )
        # 日志外送队列（ADR-015）：启用时不得沿用仓库自带的占位密码
        # （有效密码 = LOG_QUEUE_PASSWORD，为空则取 URL 内嵌的）。比对结果
        # 只决定通过与否，报错里不出现密码本身。
        if self.log_queue.enabled and self.log_queue.effective_password == "agentbase":
            raise SettingsError(
                "LOG_QUEUE_PASSWORD must not be the placeholder value in production "
                "(ENV=production) when LOG_QUEUE_ENABLED=true; set a real password "
                "that matches the broker's"
            )
        # 异步任务队列（WP3）：与日志外送同口径——启用时不得沿用占位密码。
        if self.task_queue.enabled and self.task_queue.effective_password == "agentbase":
            raise SettingsError(
                "TASK_QUEUE_PASSWORD must not be the placeholder value in production "
                "(ENV=production) when TASK_QUEUE_ENABLED=true; set a real password "
                "that matches the broker's"
            )
