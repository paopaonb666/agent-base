"""带路由模板 label 的请求指标（阶段 4）。

继承自 chat-agent 评审中的 B4/B5：计数器和直方图的 label 使用路由模板
（``/v1/agents/{module}/invoke``），绝不用原始请求路径——按对话划分的
路径会为每个 id 创建一条时间序列，让 Prometheus 基数爆炸。

刻意不引入依赖：渲染 Prometheus 文本展示格式只要几十行，而把
prometheus-client 挡在基座之外能让依赖树保持轻薄。业务指标属于模块；
token 用量指标是基座的**纯观测**计数（#89：只记不限，治理路线已随
成本治理模块下线而整体否决——这里没有也不会有任何门）。

结构（M1 治理）：``_LabeledHistogram`` 公共基类承载"计数器 + 滑动窗口
直方图 + bucket 渲染"，三套近乎复制的实现归一为三个薄子类，新指标只
需声明名字模板与 label 集合。

**语义与口径声明**：``*_total`` 是进程启动以来的累计计数；
``*_count`` / bucket 反映滑动窗口（每序列最近 MAX_SAMPLES_PER_ROUTE
个样本）——两者分母口径不同是有意为之的内存权衡，因此本子系统不是
Prometheus 规范意义上的累计直方图；``rate()`` 应基于 ``*_total`` 计算。
所有指标都是**单进程**口径，多 worker 部署下各进程各自计数（聚合需在
采集侧完成，见 README）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

BUCKETS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)

# 每条序列保留的延迟样本上限：长驻进程的直方图只反映最近的窗口，
# 否则样本列表随请求数单调增长（内存 + 渲染成本）。
MAX_SAMPLES_PER_ROUTE = 1000

# 工具执行结果的封闭枚举：label 不接纳任意字符串，与路由模板同源地
# 防基数爆炸。blocked = 韧性黑名单短路（ADR-009：工具未被执行）；
# cancelled = 调用方取消（账本 X3：取消既非成功也非失败，不进韧性
# 注册表，但指标/审计必须如实呈现为独立状态而非 ok）。
TOOL_OUTCOMES: tuple[str, ...] = ("ok", "timeout", "error", "blocked", "cancelled")

# 记忆系统操作的封闭枚举（M6）：与 TOOL_OUTCOMES 同源，label 不接纳
# 任意字符串，防基数爆炸。M6c 的管线操作（extract/consolidate/…）沿用
# 同一个封闭集。
MEMORY_OUTCOMES: tuple[str, ...] = ("ok", "error", "degraded")

# 记忆操作名的封闭枚举（WP4 条目 112）：label 不接纳任意字符串，防基数爆炸。
MEMORY_OPS: tuple[str, ...] = (
    "add",
    "update",
    "delete",
    "search",
    "ingest",
    "revoke",
    "extract",
    "consolidate",
    "profile",
    "summary",
    "rerank",
)


class _LabeledHistogram:
    """计数器 + 滑动窗口延迟直方图的公共基类（M1）。

    子类提供 total/bucket 指标名前缀与两个 label 渲染函数（计数键的
    label 集与延迟序列的 label 集），观测与渲染全部复用基类。
    """

    total_name: str
    bucket_prefix: str

    def __init__(self) -> None:
        self._counts: dict[tuple[str, ...], int] = {}
        self._durations: dict[str, deque[float]] = {}

    def _record(self, key: tuple[str, ...], series: str, duration: float) -> None:
        """记录一次观测：计数累计 + 样本入滑动窗口。"""
        self._counts[key] = self._counts.get(key, 0) + 1
        self._durations.setdefault(series, deque(maxlen=MAX_SAMPLES_PER_ROUTE)).append(duration)

    def _render(
        self,
        counter_labels: Callable[[tuple[str, ...]], str],
        series_labels: Callable[[str], str],
        *,
        # 历史行为：HTTP 指标即使为空也输出一个换行；tool/memory 为空
        # 时输出空串。保持渲染结果逐字节不变。
        trailing_newline_when_empty: bool,
    ) -> str:
        lines: list[str] = []
        for key, count in sorted(self._counts.items()):
            lines.append(f"{self.total_name}{{{counter_labels(key)}}} {count}")
        for series, durations in sorted(self._durations.items()):
            lab = series_labels(series)
            for bound in BUCKETS:
                cum = sum(1 for d in durations if d <= bound)
                lines.append(f'{self.bucket_prefix}_bucket{{{lab},le="{bound}"}} {cum}')
            lines.append(f'{self.bucket_prefix}_bucket{{{lab},le="+Inf"}} {len(durations)}')
            lines.append(f"{self.bucket_prefix}_sum{{{lab}}} {sum(durations):.6f}")
            lines.append(f"{self.bucket_prefix}_count{{{lab}}} {len(durations)}")
        if not lines:
            return "\n" if trailing_newline_when_empty else ""
        return "\n".join(lines) + "\n"


class Metrics(_LabeledHistogram):
    """进程内的请求计数器 + 延迟直方图，事件循环安全。

    服务器在单个 asyncio 循环中记录观测值，所以普通 dict 不需要加锁。
    口径声明见模块 docstring（``*_total`` 累计 vs 窗口 ``*_count``）。
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_name = "http_requests_total"
        self.bucket_prefix = "http_request_duration_seconds"

    def observe(self, method: str, route: str, status: int, duration: float) -> None:
        """在其路由模板下记录一个已完成的请求。"""
        self._record((method, route, str(status)), route, duration)

    def render(self) -> str:
        """渲染 Prometheus 文本展示格式。"""

        def counter_labels(key: tuple[str, ...]) -> str:
            method, route, status = key
            return f'method="{method}",route="{route}",status="{status}"'

        return self._render(
            counter_labels, lambda route: f'route="{route}"', trailing_newline_when_empty=True
        )


class ToolMetrics(_LabeledHistogram):
    """进程内的工具执行计数器 + 延迟直方图，事件循环安全。

    工具名来自代码（注册表条目与模块 ``get_tools`` 的静态定义），不是
    用户输入，因此基数天然有界——这与 HTTP 路由必须用模板 label 的
    道理相同，但无需再设白名单。

    池的 ``_TimeoutTool`` 是所有工具执行的唯一收口（模块工具与工具库
    工具 alike），在它身上挂钩即可覆盖全部工具。
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_name = "tool_executions_total"
        self.bucket_prefix = "tool_duration_seconds"

    def observe_tool(self, name: str, outcome: str, duration: float) -> None:
        """记录一次已完成的工具执行；``outcome`` 必须属于 TOOL_OUTCOMES。"""
        if outcome not in TOOL_OUTCOMES:
            raise ValueError(f"unknown tool outcome {outcome!r}; expected {TOOL_OUTCOMES}")
        self._record((name, outcome), name, duration)

    def render_tool_metrics(self) -> str:
        """渲染工具指标的 Prometheus 文本展示格式（与 Metrics.render 拼接）。"""

        def counter_labels(key: tuple[str, ...]) -> str:
            name, outcome = key
            return f'tool="{name}",outcome="{outcome}"'

        return self._render(
            counter_labels, lambda name: f'tool="{name}"', trailing_newline_when_empty=False
        )


# 进程级单例：工具池在 bootstrap 装配一次，全局挂钩是它的自然对应物；
# 与按应用实例化的 Metrics 不同，它没有"每个应用一套"的需求。
TOOL_METRICS = ToolMetrics()


class MemoryMetrics(_LabeledHistogram):
    """进程内的记忆操作计数器 + 延迟直方图，事件循环安全。

    操作名来自代码（service/pipeline 的静态调用点），不是用户输入，
    基数天然有界。
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_name = "memory_operations_total"
        self.bucket_prefix = "memory_duration_seconds"

    def observe(self, op: str, outcome: str, duration: float) -> None:
        """记录一次已完成的记忆操作；op/outcome 必须属于封闭枚举。"""
        if op not in MEMORY_OPS:
            raise ValueError(f"unknown memory op {op!r}; expected {MEMORY_OPS}")
        if outcome not in MEMORY_OUTCOMES:
            raise ValueError(f"unknown memory outcome {outcome!r}; expected {MEMORY_OUTCOMES}")
        self._record((op, outcome), op, duration)

    def render_memory_metrics(self) -> str:
        """渲染记忆指标的 Prometheus 文本展示格式。"""

        def counter_labels(key: tuple[str, ...]) -> str:
            op, outcome = key
            return f'op="{op}",outcome="{outcome}"'

        return self._render(
            counter_labels, lambda op: f'op="{op}"', trailing_newline_when_empty=False
        )


MEMORY_METRICS = MemoryMetrics()


# LLM 用量观测的封闭枚举：profile 对齐 build_llm 的双档契约（main/fast），
# direction 对齐 usage_metadata 的 input/output 两路——label 不接纳任意
# 字符串，与 TOOL_OUTCOMES 同源防基数爆炸。
LLM_PROFILES: tuple[str, ...] = ("main", "fast")
LLM_TOKEN_DIRECTIONS: tuple[str, ...] = ("input", "output")


class LlmMetrics:
    """进程内的 LLM token 用量纯观测计数器（#89：只记不限）。

    重建自成本治理模块下线（44c5883）后的观测面：预算门/熔断/配额路线
    已整体否决，这里恢复的只是"花多少看得见"——优化轮次（token 效率
    目录 2026-11-20）的收益验收靠它量化。三个口径：

    - ``llm_tokens_total{profile,direction}``：provider 回报的
      ``usage_metadata`` 累计（input/output 分列）；
    - ``llm_calls_total{profile}``：调用次数累计（无回报用量的调用只计
      次数不记 token——观测尽力而为，绝不倒推估算）；
    - 刻意**没有**直方图与阈值判断：本类不可能表达任何限额语义。

    数据源收口在 core/llm.py 的 ``LlmUsageMeter``（BaseCallbackHandler，
    挂 build_llm 构造的客户端——astream/ainvoke/bind_tools/
    with_structured_output 全部经同一 run manager 触发）。
    """

    def __init__(self) -> None:
        self._tokens: dict[tuple[str, str], int] = {}
        self._calls: dict[str, int] = {}

    def observe(self, profile: str, input_tokens: int, output_tokens: int) -> None:
        """记录一次已完成的 LLM 调用（profile 必须属于 LLM_PROFILES）。"""
        if profile not in LLM_PROFILES:
            raise ValueError(f"unknown llm profile {profile!r}; expected {LLM_PROFILES}")
        if input_tokens:
            key = (profile, "input")
            self._tokens[key] = self._tokens.get(key, 0) + input_tokens
        if output_tokens:
            key = (profile, "output")
            self._tokens[key] = self._tokens.get(key, 0) + output_tokens
        self._calls[profile] = self._calls.get(profile, 0) + 1

    def render(self) -> str:
        """渲染 token 用量指标的 Prometheus 文本展示格式（与 Metrics.render 拼接）。"""
        lines: list[str] = []
        for (profile, direction), count in sorted(self._tokens.items()):
            lines.append(
                f'lllm_tokens_total{{direction="{direction}",profile="{profile}"}} {count}'
            )
        for profile, count in sorted(self._calls.items()):
            lines.append(f'lllm_calls_total{{profile="{profile}"}} {count}')
        return ("\n".join(lines) + "\n") if lines else ""


LLM_METRICS = LlmMetrics()


# 缓存名的封闭枚举（WP1 条目 35）：label 不接纳任意字符串，防基数爆炸。
CACHE_NAMES: tuple[str, ...] = ("embedding", "snapshot", "bm25", "tool_vectors")


class CacheMetrics:
    """进程内缓存命中/未命中/错误计数（WP1 条目 35）。

    label 只允许 ``CACHE_NAMES`` 中的封闭集合；未发生的序列不渲染，
    保持 /metrics 输出紧凑。多 worker 下各进程独立计数，聚合在采集侧。
    """

    def __init__(self) -> None:
        self._hits: dict[str, int] = {}
        self._misses: dict[str, int] = {}
        self._errors: dict[str, int] = {}

    @staticmethod
    def _check(cache: str) -> None:
        if cache not in CACHE_NAMES:
            raise ValueError(f"unknown cache {cache!r}; expected {CACHE_NAMES}")

    def hit(self, cache: str) -> None:
        self._check(cache)
        self._hits[cache] = self._hits.get(cache, 0) + 1

    def miss(self, cache: str) -> None:
        self._check(cache)
        self._misses[cache] = self._misses.get(cache, 0) + 1

    def error(self, cache: str) -> None:
        self._check(cache)
        self._errors[cache] = self._errors.get(cache, 0) + 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        """当前各缓存的命中/未命中/错误计数（运维只读 API 用）。"""
        return {
            cache: {
                "hits": self._hits.get(cache, 0),
                "misses": self._misses.get(cache, 0),
                "errors": self._errors.get(cache, 0),
            }
            for cache in CACHE_NAMES
        }

    def render(self) -> str:
        lines: list[str] = []
        for cache in CACHE_NAMES:
            if cache in self._hits:
                lines.append(f'cache_hits_total{{cache="{cache}"}} {self._hits[cache]}')
            if cache in self._misses:
                lines.append(f'cache_misses_total{{cache="{cache}"}} {self._misses[cache]}')
            if cache in self._errors:
                lines.append(f'cache_errors_total{{cache="{cache}"}} {self._errors[cache]}')
        return ("\n".join(lines) + "\n") if lines else ""


CACHE_METRICS = CacheMetrics()


# Redis 命令类别的封闭枚举（WP1 条目 36）。
REDIS_COMMANDS: tuple[str, ...] = (
    "get",
    "set_ex",
    "set_nx",
    "delete",
    "delete_prefix",
    "compare_and_delete",
    "compare_and_set",
    "publish",
    "acquire_lock",
    "release_lock",
    "renew_lock",
    "rate_limit",
    "pipeline",
)


class RedisMetrics(_LabeledHistogram):
    """Redis 命令延迟直方图 + 失败计数（WP1 条目 36）。

    在 ``RedisService`` 原语层统一埋点：``redis_commands_total{cmd,status}``
    与 ``redis_command_duration_seconds{cmd}``；``cmd`` 为封闭枚举。
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_name = "redis_commands_total"
        self.bucket_prefix = "redis_command_duration_seconds"

    def observe(self, cmd: str, duration: float, *, ok: bool = True) -> None:
        if cmd not in REDIS_COMMANDS:
            raise ValueError(f"unknown redis command {cmd!r}; expected {REDIS_COMMANDS}")
        self._record((cmd, "ok" if ok else "error"), cmd, duration)

    def render(self) -> str:
        def counter_labels(key: tuple[str, ...]) -> str:
            cmd, status = key
            return f'cmd="{cmd}",status="{status}"'

        return self._render(
            counter_labels, lambda cmd: f'cmd="{cmd}"', trailing_newline_when_empty=False
        )


REDIS_METRICS = RedisMetrics()


# 锁名的封闭枚举（WP1 条目 45）。
LOCK_NAMES: tuple[str, ...] = ("run", "tree", "capture")


class LockMetrics:
    """锁等待/持有直方图 + 超时计数（WP1 条目 45）。"""

    def __init__(self) -> None:
        self._waits: dict[str, deque[float]] = {}
        self._holds: dict[str, deque[float]] = {}
        self._timeouts: dict[str, int] = {}

    @staticmethod
    def _check(lock: str) -> None:
        if lock not in LOCK_NAMES:
            raise ValueError(f"unknown lock {lock!r}; expected {LOCK_NAMES}")

    def observe_wait(self, lock: str, seconds: float) -> None:
        self._check(lock)
        self._waits.setdefault(lock, deque(maxlen=MAX_SAMPLES_PER_ROUTE)).append(seconds)

    def observe_hold(self, lock: str, seconds: float) -> None:
        self._check(lock)
        self._holds.setdefault(lock, deque(maxlen=MAX_SAMPLES_PER_ROUTE)).append(seconds)

    def timeout(self, lock: str) -> None:
        self._check(lock)
        self._timeouts[lock] = self._timeouts.get(lock, 0) + 1

    @staticmethod
    def _render_histogram(name: str, series: dict[str, deque[float]]) -> list[str]:
        lines: list[str] = []
        for lock, durations in sorted(series.items()):
            for bound in BUCKETS:
                cum = sum(1 for d in durations if d <= bound)
                lines.append(f'{name}_bucket{{lock="{lock}",le="{bound}"}} {cum}')
            lines.append(f'{name}_bucket{{lock="{lock}",le="+Inf"}} {len(durations)}')
            lines.append(f'{name}_sum{{lock="{lock}"}} {sum(durations):.6f}')
            lines.append(f'{name}_count{{lock="{lock}"}} {len(durations)}')
        return lines

    @staticmethod
    def _snapshot_series(series: dict[str, deque[float]]) -> dict[str, dict[str, float]]:
        return {
            lock: {
                "count": len(durations),
                "avg_seconds": (sum(durations) / len(durations)) if durations else 0.0,
            }
            for lock, durations in sorted(series.items())
        }

    def snapshot(self) -> dict[str, object]:
        """当前锁等待/持有样本与超时计数（运维只读 API 用）。"""
        return {
            "waits": self._snapshot_series(self._waits),
            "holds": self._snapshot_series(self._holds),
            "timeouts": dict(sorted(self._timeouts.items())),
        }

    def render(self) -> str:
        lines = self._render_histogram("lock_wait_seconds", self._waits)
        lines += self._render_histogram("lock_hold_seconds", self._holds)
        for lock, count in sorted(self._timeouts.items()):
            lines.append(f'lock_timeouts_total{{lock="{lock}"}} {count}')
        return ("\n".join(lines) + "\n") if lines else ""


LOCK_METRICS = LockMetrics()


# 服务端计数器的封闭枚举（WP1 条目 47/48/29/30）。
SERVER_COUNTERS: tuple[str, ...] = (
    "auth_nonce_replay_total",
    "auth_nonce_redis_fallback_total",
    "sse_mirror_dropped_total",
    "rate_limit_rejected_total",
    "rate_limit_redis_fallback_total",
    "idempotency_conflicts_total",
    "idempotency_redis_fallback_total",
)


class ServerMetrics:
    """服务端零散计数器（nonce 重放 / SSE 镜像丢弃 / 限流 / 幂等）。"""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def inc(self, name: str, value: int = 1) -> None:
        if name not in SERVER_COUNTERS:
            raise ValueError(f"unknown server counter {name!r}; expected {SERVER_COUNTERS}")
        self._counters[name] = self._counters.get(name, 0) + value

    def render(self) -> str:
        lines = [f"{name} {count}" for name, count in sorted(self._counters.items())]
        return ("\n".join(lines) + "\n") if lines else ""


SERVER_METRICS = ServerMetrics()
