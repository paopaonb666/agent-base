"""成本计量（T4.1）："给 Agent 装电表"。

三件套：

- **采集**（``CostMeterHandler``）：模型级 LangChain callback，从
  ``on_llm_end`` 的 usage（``usage_metadata`` 或 OpenAI 风格
  ``llm_output.token_usage``）提取 token 数——``build_llm`` 在
  ``COST_ENABLED=true`` 时把它挂到每个客户端上，是全部 LLM 调用的
  唯一收口（图执行、形成管线、planner alike）；
- **累计**（``CostMeter``）：进程内按日/月聚合 + 价目表计价
  （``COST_PRICES_JSON``，单位 元/百万 tokens；未知模型计 0 并告警
  一次）。同步更新，预算门（T4.2）读它不需要 await；
- **账本**（``MemoryCostLedger`` / ``SqliteCostLedger`` /
  ``MysqlCostLedger``）：pending 行的落库恢复面——进程重启后预算
  累计从账本恢复；后端跟随 ``CHECKPOINTER_BACKEND``（memory 后端
  用内存账本，重启清零，方向安全：只会少记不会误熔断）。

已知局限：meter 聚合与 /metrics 是单进程口径；预算门的跨 worker 判定经
``RedisCostCounters``（ADR-012，REDIS_ENABLED=true 时由装配层注入）共享；
价目手工维护。
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.callbacks import BaseCallbackHandler

from agent_base.extensions.metrics import COST_METRICS
from agent_base.extensions.observability import get_request_id

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings
    from agent_base.extensions.redissvc import RedisService

logger = logging.getLogger(__name__)

# sqlite 账本 DDL（幂等自举）。MySQL 的同名表由 MysqlCostLedger 自建
# （5.7 没有 CREATE INDEX IF NOT EXISTS，索引进 CREATE TABLE）。
_COST_USAGE_DDL = """
CREATE TABLE IF NOT EXISTS cost_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    request_id TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL,
    profile TEXT NOT NULL DEFAULT 'main',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cost_cny REAL NOT NULL DEFAULT 0
);
"""
_COST_USAGE_INDEX_DDL = "CREATE INDEX IF NOT EXISTS idx_cost_usage_ts ON cost_usage (ts);"

_COST_USAGE_MYSQL_DDL = """
CREATE TABLE IF NOT EXISTS cost_usage (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    ts DOUBLE NOT NULL,
    request_id VARCHAR(64) NOT NULL DEFAULT '',
    model VARCHAR(128) NOT NULL,
    profile VARCHAR(16) NOT NULL DEFAULT 'main',
    prompt_tokens BIGINT NOT NULL DEFAULT 0,
    completion_tokens BIGINT NOT NULL DEFAULT 0,
    cache_read_tokens BIGINT NOT NULL DEFAULT 0,
    cost_cny DOUBLE NOT NULL DEFAULT 0,
    INDEX idx_cost_usage_ts (ts)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


@dataclass(frozen=True)
class UsageRecord:
    """一次模型调用的用量行。"""

    ts: float
    request_id: str
    model: str
    profile: str
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cost_cny: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _usage_of(message: Any) -> tuple[int, int, int] | None:
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return None
    details = usage.get("input_token_details") or {}
    return (
        int(usage.get("input_tokens", 0) or 0),
        int(usage.get("output_tokens", 0) or 0),
        int(details.get("cache_read", 0) or 0),
    )


def _iter_generations(response: Any) -> Any:
    """兼容两种形态：真实管线的 ``LLMResult``（嵌套 list）与直接构造的
    ``ChatResult``（扁平 list）。"""
    for group in getattr(response, "generations", None) or []:
        if isinstance(group, (list, tuple)):
            yield from group
        else:
            yield group


def _extract_usage(response: Any) -> tuple[int, int, int]:
    """从 LLMResult / ChatResult 提取 (prompt, completion, cache_read)。

    优先 standard 的 ``usage_metadata``（挂在 generation 消息上，流式
    聚合与非流式一致；astream 路径的生成项本身就是分块对象，两种形态
    都探测）；回退 OpenAI 风格 ``llm_output.token_usage``；都没有就是
    全零（模型不回报 usage，不是错误）。
    """
    for generation in _iter_generations(response):
        try:
            message = getattr(generation, "message", None)
        except AttributeError:
            message = None
        for candidate in (message, generation):
            if candidate is None:
                continue
            usage = _usage_of(candidate)
            if usage is not None:
                return usage
    token_usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    if token_usage:
        details = token_usage.get("prompt_tokens_details") or {}
        return (
            int(token_usage.get("prompt_tokens", 0) or 0),
            int(token_usage.get("completion_tokens", 0) or 0),
            int(details.get("cached_tokens", 0) or 0),
        )
    return 0, 0, 0


def _price_of(
    prices: dict[str, dict[str, float]], model: str, prompt: int, completion: int, cache_read: int
) -> float:
    """按价目表计价（元/百万 tokens）；未知模型 0 元（调用方告警）。"""
    table = prices.get(model)
    if not table:
        return 0.0
    cache_read = min(cache_read, prompt)
    miss = prompt - cache_read
    return (
        miss / 1e6 * float(table.get("input_miss", 0.0))
        + cache_read / 1e6 * float(table.get("input_hit", 0.0))
        + completion / 1e6 * float(table.get("output", 0.0))
    )


class CostMeter:
    """进程内用量累计器：按日/月聚合 + 待落库行队列。

    同步更新（callback 在事件循环内触发），预算门直接读聚合值。
    """

    def __init__(self, prices_json: str = "") -> None:
        self._prices: dict[str, dict[str, float]] = {}
        self._configure(prices_json)
        self._pending: deque[UsageRecord] = deque()
        # day-iso → 当日累计（元）；month-iso → 当月累计。
        self._day_totals: dict[str, float] = {}
        self._month_totals: dict[str, float] = {}
        self._warned_models: set[str] = set()

    def _configure(self, prices_json: str) -> None:
        try:
            data = json.loads(prices_json) if prices_json.strip() else {}
            self._prices = data if isinstance(data, dict) else {}
        except ValueError:
            logger.warning("cost: COST_PRICES_JSON 不是合法 JSON，按空价目运行")
            self._prices = {}

    def configure(self, prices_json: str) -> None:
        """服务装配时注入价目表（覆盖默认单例的空价目）。"""
        self._configure(prices_json)
        self._warned_models.clear()

    def observe(
        self, *, model: str, profile: str, prompt: int, completion: int, cache_read: int
    ) -> None:
        if model not in self._prices and model not in self._warned_models:
            self._warned_models.add(model)
            logger.warning(
                "cost: 模型 %r 不在 COST_PRICES_JSON 价目表中，按 0 元计量（补齐价目后账单才完整）",
                model,
            )
        cost = _price_of(self._prices, model, prompt, completion, cache_read)
        now = time.time()
        day = datetime.fromtimestamp(now).date().isoformat()
        month = day[:7]
        self._day_totals[day] = self._day_totals.get(day, 0.0) + cost
        self._month_totals[month] = self._month_totals.get(month, 0.0) + cost
        self._pending.append(
            UsageRecord(
                ts=now,
                request_id=get_request_id(),
                model=model,
                profile=profile,
                prompt_tokens=prompt,
                completion_tokens=completion,
                cache_read_tokens=cache_read,
                cost_cny=cost,
            )
        )
        COST_METRICS.observe_tokens(model, profile, "input", prompt)
        COST_METRICS.observe_tokens(model, profile, "output", completion)
        COST_METRICS.observe_cost(cost)

    def take_pending(self) -> list[UsageRecord]:
        """取走待落库行（账本 flush 时调用）。"""
        rows = list(self._pending)
        self._pending.clear()
        return rows

    def day_total_cny(self, day: str | None = None) -> float:
        key = day or datetime.fromtimestamp(time.time()).date().isoformat()
        return self._day_totals.get(key, 0.0)

    def month_total_cny(self, month: str | None = None) -> float:
        return self._month_totals.get(
            month or datetime.fromtimestamp(time.time()).date().isoformat()[:7], 0.0
        )

    def restore_day(self, day: str, cost: float) -> None:
        """进程重启后从账本恢复累计（叠加语义：当日 + 当月各加一次）。"""
        self._day_totals[day] = self._day_totals.get(day, 0.0) + cost
        month = day[:7]
        self._month_totals[month] = self._month_totals.get(month, 0.0) + cost

    def reset(self) -> None:
        """清空全部累计与队列（测试隔离用）。"""
        self._day_totals.clear()
        self._month_totals.clear()
        self._pending.clear()
        self._warned_models.clear()


class CostMeterHandler(BaseCallbackHandler):
    """模型级 usage 采集 callback（``build_llm`` 在 cost enabled 时挂载）。"""

    def __init__(self, *, model: str, profile: str, meter: CostMeter) -> None:
        super().__init__()
        self.model = model
        self.profile = profile
        self._meter = meter

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        prompt, completion, cache_read = _extract_usage(response)
        try:
            self._meter.observe(
                model=self.model,
                profile=self.profile,
                prompt=prompt,
                completion=completion,
                cache_read=cache_read,
            )
        except Exception:  # 计量绝不影响调用方
            logger.warning("cost: 用量记录失败", exc_info=True)


class CostLedger(Protocol):
    """成本账本协议（T4.1）：insert 批量写入，totals_* 聚合读取。"""

    async def insert(self, rows: list[UsageRecord]) -> None: ...

    async def totals_since(self, ts: float) -> float: ...

    async def totals_by_day(self) -> dict[str, float]: ...

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[UsageRecord]: ...


class MemoryCostLedger:
    """内存账本（测试与 memory 后端：重启清零，方向安全——只会少记不会误熔断）。"""

    def __init__(self) -> None:
        self._rows: list[UsageRecord] = []

    async def insert(self, rows: list[UsageRecord]) -> None:
        self._rows.extend(rows)

    async def totals_since(self, ts: float) -> float:
        return sum(row.cost_cny for row in self._rows if row.ts >= ts)

    async def totals_by_day(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for row in self._rows:
            day = datetime.fromtimestamp(row.ts).date().isoformat()
            totals[day] = totals.get(day, 0.0) + row.cost_cny
        return totals

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[UsageRecord]:
        matched = [row for row in self._rows if row.ts >= since_ts]
        return matched[-limit:]


class SqliteCostLedger:
    """sqlite 账本：跟随 checkpointer 的 sqlite 库文件，独立连接。"""

    _db: Any  # aiosqlite.Connection（惰性导入，注解用 Any）

    @classmethod
    async def create(cls, db_path: str) -> SqliteCostLedger:
        import aiosqlite

        self = cls()
        self._db = await aiosqlite.connect(db_path)
        await self._db.execute(_COST_USAGE_DDL)
        await self._db.execute(_COST_USAGE_INDEX_DDL)
        await self._db.commit()
        return self

    async def insert(self, rows: list[UsageRecord]) -> None:
        if not rows:
            return
        await self._db.executemany(
            "INSERT INTO cost_usage (ts, request_id, model, profile, prompt_tokens,"
            " completion_tokens, cache_read_tokens, cost_cny)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r.ts,
                    r.request_id,
                    r.model,
                    r.profile,
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.cache_read_tokens,
                    r.cost_cny,
                )
                for r in rows
            ],
        )
        await self._db.commit()

    async def totals_since(self, ts: float) -> float:
        async with self._db.execute(
            "SELECT COALESCE(SUM(cost_cny), 0) FROM cost_usage WHERE ts >= ?", (ts,)
        ) as cursor:
            row = await cursor.fetchone()
            return float(row[0]) if row else 0.0

    async def totals_by_day(self) -> dict[str, float]:
        async with self._db.execute(
            "SELECT date(ts, 'unixepoch', 'localtime'), SUM(cost_cny) FROM cost_usage GROUP BY 1"
        ) as cursor:
            return {str(day): float(cost or 0.0) for day, cost in await cursor.fetchall()}

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[UsageRecord]:
        async with self._db.execute(
            "SELECT ts, request_id, model, profile, prompt_tokens, completion_tokens,"
            " cache_read_tokens, cost_cny FROM cost_usage"
            " WHERE ts >= ? ORDER BY ts DESC LIMIT ?",
            (since_ts, limit),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            UsageRecord(
                ts=float(r[0]),
                request_id=str(r[1]),
                model=str(r[2]),
                profile=str(r[3]),
                prompt_tokens=int(r[4] or 0),
                completion_tokens=int(r[5] or 0),
                cache_read_tokens=int(r[6] or 0),
                cost_cny=float(r[7] or 0.0),
            )
            for r in reversed(rows)
        ]

    async def aclose(self) -> None:
        await self._db.close()


class MysqlCostLedger:
    """MySQL 账本：aiomysql 连接池（跟随 ``CHECKPOINTER_MYSQL_*``）。

    与 ``MysqlMemoryStore`` 同款形态：池在首次操作时惰性创建，
    ``autocommit=True``（账本是低频批量写，无跨语句事务需求）。
    日聚合用 ``FROM_UNIXTIME``（会话时区），与 sqlite 侧的
    ``'localtime'`` 语义对齐。
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: Any = None
        self._table_ready = False

    async def _get_pool(self) -> Any:
        if self._pool is None:
            import aiomysql  # type: ignore[import-untyped]

            s = self._settings.checkpointer
            self._pool = await aiomysql.create_pool(
                host=s.mysql_host,
                port=s.mysql_port,
                user=s.mysql_user,
                password=s.mysql_password.get_secret_value(),
                db=s.mysql_database,
                minsize=1,
                maxsize=2,
                autocommit=True,
            )
        return self._pool

    async def _ensure_table(self, cursor: Any) -> None:
        if not self._table_ready:
            await cursor.execute(_COST_USAGE_MYSQL_DDL)
            self._table_ready = True

    async def insert(self, rows: list[UsageRecord]) -> None:
        if not rows:
            return
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.cursor() as cur:
            await self._ensure_table(cur)
            await cur.executemany(
                "INSERT INTO cost_usage (ts, request_id, model, profile, prompt_tokens,"
                " completion_tokens, cache_read_tokens, cost_cny)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        r.ts,
                        r.request_id,
                        r.model,
                        r.profile,
                        r.prompt_tokens,
                        r.completion_tokens,
                        r.cache_read_tokens,
                        r.cost_cny,
                    )
                    for r in rows
                ],
            )

    async def totals_since(self, ts: float) -> float:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.cursor() as cur:
            await self._ensure_table(cur)
            await cur.execute(
                "SELECT COALESCE(SUM(cost_cny), 0) FROM cost_usage WHERE ts >= %s", (ts,)
            )
            row = await cur.fetchone()
            return float(row[0]) if row else 0.0

    async def totals_by_day(self) -> dict[str, float]:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.cursor() as cur:
            await self._ensure_table(cur)
            await cur.execute(
                "SELECT DATE_FORMAT(FROM_UNIXTIME(ts), '%Y-%m-%d'), SUM(cost_cny)"
                " FROM cost_usage GROUP BY 1"
            )
            return {str(day): float(cost or 0.0) for day, cost in await cur.fetchall()}

    async def list_recent(self, *, since_ts: float, limit: int = 5000) -> list[UsageRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.cursor() as cur:
            await self._ensure_table(cur)
            await cur.execute(
                "SELECT ts, request_id, model, profile, prompt_tokens, completion_tokens,"
                " cache_read_tokens, cost_cny FROM cost_usage"
                " WHERE ts >= %s ORDER BY ts DESC LIMIT %s",
                (since_ts, limit),
            )
            rows = await cur.fetchall()
        return [
            UsageRecord(
                ts=float(r[0]),
                request_id=str(r[1]),
                model=str(r[2]),
                profile=str(r[3]),
                prompt_tokens=int(r[4] or 0),
                completion_tokens=int(r[5] or 0),
                cache_read_tokens=int(r[6] or 0),
                cost_cny=float(r[7] or 0.0),
            )
            for r in reversed(rows)
        ]

    async def aclose(self) -> None:
        if self._pool is not None:
            self._pool.close()
            await self._pool.wait_closed()


# 进程级单例：与 TOOL_METRICS 同理，全部模型客户端共享一份累计。
COST_METER = CostMeter()


class CostBudgetExceeded(Exception):
    """预算熔断（``action="block"``）时抛出；调用方转 429。"""


class RedisCostCounters:
    """跨 worker 的日/月成本计数器（ADR-012 外置方向 1）。

    ``INCRBYFLOAT`` 原子累加，键含日期（``cost:day:{YYYY-MM-DD}`` /
    ``cost:month:{YYYY-MM}``），跨日自然滚动；每次累加都刷新 ``EXPIRE``
    （日键 40 天 / 月键 400 天，过期键自动清理）。

    - ``add``：按行的 ``ts`` 聚合到所属日/月键（flush 批次跨午夜也归位
      正确），合并进**键级积压**后逐键投递——重试粒度是键不是批：成功的
      键清账、失败的键留在积压下轮只重试未完成键。同一 delta 不会被加
      两次（整批重试会把共享预算虚增、提前熔断，违反方向安全不变量——
      审查 P1-1 的修复）；INCRBYFLOAT+EXPIRE 经
      ``incr_by_float_with_ttl`` 单次 pipeline 投递，崩溃窗口不留无 TTL
      的永生键。积压有界（丢最老，方向安全：只会少记不误熔断）；
    - ``totals``：读取**当日/当月**共享累计；Redis 故障返回 None，预算
      门回退进程内聚合值（方向安全：只会少记不误熔断）。

    计数器只承载预算门的**共享判定值**；明细行仍走 SQL 账本
    （``cost_usage``），两个数据面互不替代。
    """

    _DAY_TTL_SECONDS = 40 * 24 * 3600
    _MONTH_TTL_SECONDS = 400 * 24 * 3600
    # 键级积压上限（丢最老；与账本侧重放缓冲同量级）。
    _BACKLOG_MAX = 10_000

    def __init__(self, redis: RedisService) -> None:
        self._redis = redis
        # 键 → (待投递增量, TTL)；dict 保插入序（丢最老语义）。
        self._backlog: dict[str, tuple[float, int]] = {}
        self._dropped_deltas = 0

    async def add(self, rows: list[UsageRecord]) -> None:
        if not rows:
            return
        day_sums: dict[str, float] = {}
        month_sums: dict[str, float] = {}
        for row in rows:
            day = datetime.fromtimestamp(row.ts).date().isoformat()
            day_sums[day] = day_sums.get(day, 0.0) + row.cost_cny
            month_sums[day[:7]] = month_sums.get(day[:7], 0.0) + row.cost_cny
        for day, delta in day_sums.items():
            key = f"cost:day:{day}"
            prev = self._backlog.get(key)
            merged = delta + (prev[0] if prev else 0.0)
            self._backlog[key] = (merged, self._DAY_TTL_SECONDS)
        for month, delta in month_sums.items():
            key = f"cost:month:{month}"
            prev = self._backlog.get(key)
            merged = delta + (prev[0] if prev else 0.0)
            self._backlog[key] = (merged, self._MONTH_TTL_SECONDS)
        await self._flush_backlog()

    async def _flush_backlog(self) -> None:
        """逐键投递积压：成功的清账，失败的留下轮（键级重试，不重不漏）。"""
        done: list[str] = []
        for key, (delta, ttl) in self._backlog.items():
            try:
                await self._redis.incr_by_float_with_ttl(key, delta, ttl_seconds=ttl)
                done.append(key)
            except Exception:
                logger.warning(
                    "cost: Redis 计数器累加失败（SQL 账本照写，键 %s 的差额"
                    "留在积压下轮重试）",
                    key,
                    exc_info=True,
                )
                break  # 顺序投递：第一个失败即停，后面键原样留积压
        for key in done:
            self._backlog.pop(key, None)
        while len(self._backlog) > self._BACKLOG_MAX:
            oldest = next(iter(self._backlog))
            self._backlog.pop(oldest, None)
            self._dropped_deltas += 1

    @property
    def dropped_deltas(self) -> int:
        """因积压满被丢弃的最老键级增量数（观测口径；少记不误熔断）。"""
        return self._dropped_deltas

    @property
    def backlog_size(self) -> int:
        """键级积压存量（观测口径）。"""
        return len(self._backlog)

    async def totals(self) -> tuple[float, float] | None:
        day = datetime.fromtimestamp(time.time()).date().isoformat()
        try:
            day_value = await self._redis.get(f"cost:day:{day}")
            month_value = await self._redis.get(f"cost:month:{day[:7]}")
        except Exception:
            logger.warning("cost: Redis 计数器读取失败，预算门回退进程内聚合值", exc_info=True)
            return None
        return (float(day_value or 0.0), float(month_value or 0.0))


class CostGovernor:
    """预算门（T4.2）：日/月阈值 + warn/block 两档行为。

    - ``block``（默认）：超限后 ``check()`` 抛 ``CostBudgetExceeded``——
      invoke 路由转 429，只挡**新的 LLM 消耗**；检索、历史、记忆管理等
      非 LLM 端点照常（熔断的是电表，不是整个房子）；
    - ``warn``：只告警放行，``status()`` 报 ``warn``；
    - 阈值为 0 表示对应周期不限额。

    多 worker 口径（ADR-012）：``counters`` 在场时 ``acheck()/astatus()``
    读 Redis 共享累计（全部 worker 的总和），缺席时委托进程内同步路径
    ——调用方统一走 async 版即可，无需关心部署形态。
    """

    def __init__(
        self,
        *,
        daily_cny: float,
        monthly_cny: float,
        action: str,
        meter: CostMeter,
        counters: RedisCostCounters | None = None,
    ) -> None:
        self._daily = daily_cny
        self._monthly = monthly_cny
        self._action = action
        self._meter = meter
        self._counters = counters
        self._warned_day = ""

    def _exceeded(self) -> bool:
        return (self._daily > 0 and self._meter.day_total_cny() >= self._daily) or (
            self._monthly > 0 and self._meter.month_total_cny() >= self._monthly
        )

    def _gate(self, day_total: float, month_total: float) -> None:
        """按给定累计值做超限判定与预警（共享/进程内两条路径共用）。"""
        exceeded = (self._daily > 0 and day_total >= self._daily) or (
            self._monthly > 0 and month_total >= self._monthly
        )
        if exceeded:
            if self._action == "block":
                raise CostBudgetExceeded(
                    f"cost budget exceeded: 今日 {day_total:.4f} 元 /"
                    f" 本月 {month_total:.4f} 元（阈值 {self._daily}/{self._monthly}）"
                )
            logger.warning(
                "cost: 超出预算阈值仍在运行（action=warn）：今日 %.4f / 本月 %.4f 元",
                day_total,
                month_total,
            )
            return
        # 80% 预警（每日至多提醒一次）：让"快没钱了"先于"没钱"出现。
        day = datetime.fromtimestamp(time.time()).date().isoformat()
        near = (self._daily > 0 and day_total >= self._daily * 0.8) or (
            self._monthly > 0 and month_total >= self._monthly * 0.8
        )
        if near and self._warned_day != day:
            self._warned_day = day
            logger.warning(
                "cost: 已达预算阈值的 80%%（今日 %.4f / 本月 %.4f 元）", day_total, month_total
            )

    async def _shared_totals(self) -> tuple[float, float] | None:
        if self._counters is None:
            return None
        return await self._counters.totals()

    def check(self) -> None:
        """预算门前置检查（进程内口径）；超限且 action=block 时抛出。"""
        self._gate(self._meter.day_total_cny(), self._meter.month_total_cny())

    async def acheck(self) -> None:
        """预算门前置检查：共享计数器在场读跨 worker 累计，否则走 ``check``。"""
        totals = await self._shared_totals()
        if totals is None:
            self.check()
            return
        self._gate(*totals)

    def status(self) -> str:
        """health 组件状态（进程内口径）：ok | warn | blocked。"""
        if self._exceeded():
            return "blocked" if self._action == "block" else "warn"
        return "ok"

    async def astatus(self) -> str:
        """health 组件状态：共享计数器在场读跨 worker 累计。"""
        totals = await self._shared_totals()
        if totals is None:
            return self.status()
        day_total, month_total = totals
        exceeded = (self._daily > 0 and day_total >= self._daily) or (
            self._monthly > 0 and month_total >= self._monthly
        )
        if exceeded:
            return "blocked" if self._action == "block" else "warn"
        return "ok"
