"""进程内事件触发器（ADR-007，循环工程 Loop 3）：定时任务 + webhook 手动触发。

零新依赖：调度只支持 ``{"every_seconds": N}`` 与 ``{"daily_at": "HH:MM"}``
两种表达（覆盖健康检查、夜间批、日报类场景）；复杂 cron 表达式仍走外部
cron 调 webhook 入口。任务类型是进程内注册表（``register_job_type``，
组合根装配，不做动态 import 插件）。

失败退避：连续失败按 ``base * 2^(n-1)`` 指数退避（封顶 1h），成功重置；
连续失败计数进 ``status()``（/health 消费）。单进程口径（与 /metrics
一致）：多 worker 部署会重复触发，用 ``SCHEDULER_ENABLED=false`` 关闭
并保留外部 cron + ``POST /v1/triggers/{job}``。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from agent_base.core.storage.tree import TreeBusyError
from agent_base.core.threads import purge_thread_data

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.core.config import Settings
    from agent_base.extensions.redissvc import RedisService

logger = logging.getLogger(__name__)

# 失败退避参数：基数 30s，指数增长，封顶 1h。
_BACKOFF_BASE_SECONDS = 30.0
_BACKOFF_MAX_SECONDS = 3600.0

_DAILY_AT_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")

# 任务运行器：``async def runner(rt, params) -> Any``。返回值进状态摘要。
JobRunner = Callable[["AgentRuntime", dict[str, Any]], Awaitable[Any]]


class SchedulerError(ValueError):
    """调度器装配失败（任务声明非法、类型未注册、名字重复——启用即承诺）。"""


@dataclass(frozen=True)
class SchedulerJob:
    """一个声明式任务条目（SCHEDULER_JOBS_JSON 的元素）。"""

    name: str
    type: str
    schedule: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)


def parse_jobs(jobs_json: str) -> list[SchedulerJob]:
    """解析 ``SCHEDULER_JOBS_JSON``（JSON 数组）；空串返回空表。

    声明非法（非 JSON / 非数组 / 缺字段 / 名字重复 / 调度表达非法 /
    类型未注册）一律抛 ``SchedulerError``——启动快速失败，不静默跳过。
    """
    text = jobs_json.strip()
    if not text:
        return []
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise SchedulerError(f"SCHEDULER_JOBS_JSON 不是合法 JSON：{exc}") from exc
    if not isinstance(raw, list):
        raise SchedulerError("SCHEDULER_JOBS_JSON 必须是 JSON 数组")
    jobs: list[SchedulerJob] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise SchedulerError(f"任务 #{i} 不是对象：{item!r}")
        name = str(item.get("name") or "").strip()
        job_type = str(item.get("type") or "").strip()
        schedule = item.get("schedule") or {}
        params = item.get("params") or {}
        if not name or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise SchedulerError(f"任务 #{i} 名字非法（^[a-z][a-z0-9_]*$）：{name!r}")
        if name in seen:
            raise SchedulerError(f"任务名字重复：{name!r}")
        if job_type not in JOB_RUNNERS:
            raise SchedulerError(
                f"任务 {name!r} 的类型未注册：{job_type!r}；已注册：{sorted(JOB_RUNNERS)}"
            )
        if not isinstance(schedule, dict) or not _validate_schedule(schedule):
            raise SchedulerError(
                f"任务 {name!r} 的调度非法：{schedule!r}"
                '（应为 {"every_seconds": N} 或 {"daily_at": "HH:MM"}）'
            )
        if not isinstance(params, dict):
            raise SchedulerError(f"任务 {name!r} 的 params 必须是对象：{params!r}")
        seen.add(name)
        jobs.append(
            SchedulerJob(name=name, type=job_type, schedule=dict(schedule), params=dict(params))
        )
    return jobs


def _validate_schedule(schedule: dict[str, Any]) -> bool:
    every = schedule.get("every_seconds")
    daily = schedule.get("daily_at")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and every > 0:
        return True
    return bool(isinstance(daily, str) and _DAILY_AT_RE.fullmatch(daily.strip()))


def next_delay(schedule: dict[str, Any], *, now: datetime | None = None) -> float:
    """距离下一次触发的秒数（interval 直读；daily 算到下一个 HH:MM）。"""
    current = now or datetime.now()
    every = schedule.get("every_seconds")
    if isinstance(every, (int, float)):
        return float(every)
    hour, minute = (int(part) for part in str(schedule["daily_at"]).strip().split(":"))
    candidate = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= current:
        candidate += timedelta(days=1)
    return max(0.0, (candidate - current).total_seconds())


# ─────────────────────────── 任务类型注册表 ───────────────────────────

JOB_RUNNERS: dict[str, JobRunner] = {}


def register_job_type(type_name: str, runner: JobRunner) -> None:
    """注册任务类型（组合根扩展点；名字冲突拒绝——注册即覆盖太容易埋雷）。"""
    if type_name in JOB_RUNNERS:
        raise SchedulerError(f"任务类型已注册：{type_name!r}")
    JOB_RUNNERS[type_name] = runner


async def _run_noop(rt: AgentRuntime, params: dict[str, Any]) -> str:
    """演示/冒烟任务：立即成功。"""
    return "ok"


async def run_memory_capture(
    rt: AgentRuntime, *, user_ids: list[str], since_ts: float, dry_run: bool = False
) -> dict[str, Any]:
    """批量补跑记忆形成（夜间批语义，force=True 旁路门控）。

    从 ``scripts/memory_nightly_capture.py`` 收编：线程来源 thread_index、
    消息来源 checkpointer 快照；单线程失败不中断批次（失败安全语义与
    每轮路径一致）。
    """
    memory = rt.memory
    if memory is None or not memory.capture_ready():
        logger.warning("scheduler: 记忆形成管线不可用，memory_nightly_capture 无事可做")
        return {"processed": 0, "skipped": 0, "failed": 0, "reason": "pipeline_unavailable"}
    # 多实例去重（ADR-012）：共享 Redis 在场时用全局锁保证"同一时刻只有
    # 一个实例跑夜间批"——不等待，抢不到即让位（另一实例正在跑）。持锁
    # 期间每 TTL/3 心跳续租（compare-and-expire）——锁 TTL 兜底与真实批
    # 时长的矛盾由续租解决：几百线程的批远超 300s TTL，无续租会让另一
    # 实例在锁过期后再跑一份全量批（审查 P2-1）。
    lock_token: str | None = None
    if rt.redis is not None:
        lock_token = await rt.redis.acquire_lock(
            "lock:nightly_capture",
            ttl_seconds=rt.settings.redis.lock_ttl_seconds,
            acquire_timeout_seconds=0.0,
        )
        if lock_token is None:
            logger.info("scheduler: 夜间批全局锁被持有（其他实例在跑），本实例让位")
            return {"processed": 0, "skipped": 0, "failed": 0, "reason": "locked"}

    async def _renew_lock_heartbeat(redis: Any, token: str) -> None:
        # redis 经参数窄化（账本 M9 定性：运行时不可达——任务仅在
        # rt.redis 非空时创建；参数化让 mypy 存量清零）。
        interval = max(1.0, rt.settings.redis.lock_ttl_seconds / 3.0)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await redis.renew_lock(
                    "lock:nightly_capture",
                    token,
                    ttl_seconds=rt.settings.redis.lock_ttl_seconds,
                )
            except Exception:
                logger.warning("scheduler: 夜间批锁续租请求失败（下个心跳重试）", exc_info=True)
                continue
            if not renewed:
                logger.warning(
                    "scheduler: 夜间批锁续租失败（锁已易主）——另一实例可能已接手，"
                    "本实例继续完成当前批（下轮触发按新锁仲裁）"
                )

    renew_task: asyncio.Task[None] | None = None
    try:
        if rt.redis is not None and lock_token is not None:
            renew_task = asyncio.create_task(_renew_lock_heartbeat(rt.redis, lock_token))
        # python -O 下 assert 会消失（退化为 AttributeError）——显式守卫。
        if rt.thread_index is None:
            raise RuntimeError("scheduler: thread_index 未装配，夜间批无法枚举线程")
        processed = skipped = failed = 0
        for user_id in user_ids:
            entries = await rt.thread_index.list_thread_index(user_id, limit=500)
            for entry in entries:
                if entry.updated_at < since_ts:
                    skipped += 1
                    continue
                if dry_run:
                    processed += 1
                    continue
                try:
                    graph = rt.graph(entry.module or "chat")
                    snapshot = await graph.aget_state(
                        {"configurable": {"thread_id": entry.thread_id}}
                    )
                    messages: list[Any] = (
                        (snapshot.values or {}).get("messages", []) if snapshot else []
                    )
                    if not messages:
                        skipped += 1
                        continue
                    detail = await memory.capture_turn(
                        user_id=user_id,
                        agent_id=entry.module or "chat",
                        thread_id=entry.thread_id,
                        messages=messages,
                        force=True,
                    )
                except Exception as exc:  # 单线程失败不中断批次
                    failed += 1
                    logger.warning(
                        "scheduler: 捕获失败 %s：%s: %s", entry.thread_id, type(exc).__name__, exc
                    )
                    continue
                if detail is None:
                    skipped += 1
                    continue
                processed += 1
    finally:
        if renew_task is not None:
            renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew_task
        if lock_token is not None and rt.redis is not None:
            try:
                await rt.redis.release_lock("lock:nightly_capture", lock_token)
            except Exception:
                logger.warning("scheduler: 夜间批全局锁释放失败（TTL 兜底过期）", exc_info=True)
    summary = {"processed": processed, "skipped": skipped, "failed": failed}
    logger.info("scheduler: memory_nightly_capture 完成：%s", summary)
    return summary


async def _run_memory_nightly_capture(rt: AgentRuntime, params: dict[str, Any]) -> dict[str, Any]:
    user_ids = [str(u) for u in params.get("user_ids", ["default"]) if str(u).strip()]
    since_hours = float(params.get("since_hours", 24))
    return await run_memory_capture(
        rt, user_ids=user_ids, since_ts=time.time() - since_hours * 3600.0
    )


async def run_miner_batch(
    rt: AgentRuntime,
    *,
    goals: list[str],
    user_id: str = "default",
) -> dict[str, Any]:
    """批量跑 miner 管线（ADR-014 的离线消费形态）。

    ``goals`` 即挖掘目标清单：逐条经 miner 图完整跑五阶段，产物写
    ``MINER_ARTIFACT_DIR``。线程 id 由目标哈希派生——同一目标重跑落到
    同一线程，extract 幂等跳过已完成候选，天然的"重跑=续跑"。单目标
    失败不中断批次（失败安全语义与夜间批一致）。
    """
    if "miner" not in rt.modules:
        logger.warning("scheduler: miner 模块未启用，miner_batch 无事可做")
        return {"processed": 0, "skipped": 0, "failed": 0, "reason": "miner_disabled"}
    # 多实例去重（ADR-012）：与夜间批同款全局锁——不等待，抢不到即让位。
    lock_token: str | None = None
    if rt.redis is not None:
        lock_token = await rt.redis.acquire_lock(
            "lock:miner_batch",
            ttl_seconds=rt.settings.redis.lock_ttl_seconds,
            acquire_timeout_seconds=0.0,
        )
        if lock_token is None:
            logger.info("scheduler: miner 批跑全局锁被持有（其他实例在跑），本实例让位")
            return {"processed": 0, "skipped": 0, "failed": 0, "reason": "locked"}

    # 持锁期间每 TTL/3 心跳续租（compare-and-expire）——多目标批的时长
    # 必然超过 300s 默认 TTL，无续租会让锁中途过期、另一实例重复跑全量
    # 批（夜间批同款修复：审查 P2-1 的教训在同一文件只修了一半）。
    async def _renew_lock_heartbeat(redis: RedisService, token: str) -> None:
        interval = max(1.0, rt.settings.redis.lock_ttl_seconds / 3.0)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await redis.renew_lock(
                    "lock:miner_batch",
                    token,
                    ttl_seconds=rt.settings.redis.lock_ttl_seconds,
                )
            except Exception:
                logger.warning("scheduler: miner 批跑锁续租请求失败（下个心跳重试）", exc_info=True)
                continue
            if not renewed:
                logger.warning(
                    "scheduler: miner 批跑锁续租失败（锁已易主）——另一实例可能已接手，"
                    "本实例继续完成当前批（下轮触发按新锁仲裁）"
                )

    processed = skipped = failed = 0
    artifacts: list[str] = []
    renew_task: asyncio.Task[None] | None = None
    try:
        if rt.redis is not None and lock_token is not None:
            # 心跳只在持锁路径启动：redis 与 token 均已窄化为非 None，
            # 闭包经参数拿到非 Optional 类型（不再需要 type: ignore）。
            renew_task = asyncio.create_task(_renew_lock_heartbeat(rt.redis, lock_token))
        graph = rt.graph("miner")
        for goal in goals:
            goal = goal.strip()
            if not goal:
                continue
            digest = hashlib.sha1(goal.encode("utf-8")).hexdigest()[:12]
            thread_id = f"miner:batch-{digest}"
            config: RunnableConfig = {
                "recursion_limit": rt.settings.agent_recursion_limit,
                "configurable": {"thread_id": thread_id, "user_id": user_id},
            }
            try:
                snapshot = await graph.aget_state(config)
                already_done = bool((snapshot.values or {}).get("finished")) if snapshot else False
                if already_done:
                    skipped += 1
                    continue
                final = await graph.ainvoke({"messages": [HumanMessage(content=goal)]}, config)
                artifacts.append(str((final.get("messages") or [None])[-1].content))
                processed += 1
            except Exception as exc:  # 单目标失败不中断批次
                failed += 1
                logger.warning(
                    "scheduler: miner 批跑失败 %r：%s: %s",
                    goal[:60],
                    type(exc).__name__,
                    exc,
                )
    finally:
        if renew_task is not None:
            renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew_task
        if lock_token is not None and rt.redis is not None:
            try:
                await rt.redis.release_lock("lock:miner_batch", lock_token)
            except Exception:
                logger.warning("scheduler: miner 批跑全局锁释放失败（TTL 兜底过期）", exc_info=True)
    summary: dict[str, Any] = {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
    }
    if artifacts:
        summary["last_report"] = artifacts[-1][:500]
    logger.info("scheduler: miner_batch 完成：%s", summary)
    return summary


async def _run_miner_batch(rt: AgentRuntime, params: dict[str, Any]) -> dict[str, Any]:
    goals = [str(g) for g in params.get("goals", []) if str(g).strip()]
    user_id = str(params.get("user_id", "default")) or "default"
    return await run_miner_batch(rt, goals=goals, user_id=user_id)


# ─────────────────────────── 对话保留期清理（perf B2） ───────────────────────────

RETENTION_LOCK = "lock:thread_retention"


async def _renew_lock_heartbeat(redis: Any, name: str, token: str, ttl_seconds: int) -> None:
    """持锁期间每 TTL/3 续租（compare-and-expire），直到被取消。"""
    interval = max(1.0, ttl_seconds / 3.0)
    while True:
        await asyncio.sleep(interval)
        try:
            renewed = await redis.renew_lock(name, token, ttl_seconds=ttl_seconds)
        except Exception:
            logger.warning("scheduler: 锁续租请求失败（%s，下个心跳重试）", name, exc_info=True)
            continue
        if not renewed:
            logger.warning(
                "scheduler: 锁续租失败（%s，锁已易主）——另一实例可能已接手，"
                "本实例继续完成当前批（下轮触发按新锁仲裁）",
                name,
            )


async def run_thread_retention(rt: AgentRuntime, *, force_dry_run: bool = False) -> dict[str, Any]:
    """删除超过 ``max_idle_days`` 未活跃的线程及其全部数据。

    状态库只增不减：langgraph 每个超级步写一份全量 checkpoint，体积随
    对话轮数线性增长，此前没有任何保留/清理机制。候选来自
    ``thread_index.updated_at``（invoke 每轮经 ``claim_thread_index`` 刷新，
    是准确的最后活跃时间）；每轮至多 ``batch_size`` 条，单条失败不中断
    批次；多实例经 Redis 全局锁去重（抢不到即让位），持锁期间心跳续租。

    两道闸（``RetentionSettings``）：``enabled`` 默认 False——删数据的功能
    必须显式打开；``dry_run`` 默认 True——首次运行只逐条打日志（线程 id
    与闲置天数），确认无误再关。``force_dry_run`` 只能把运行推向只读
    （任务参数 ``{"dry_run": true}``），不能反向关掉配置里的 dry_run。
    """
    settings = rt.settings.retention
    if not settings.enabled:
        logger.warning(
            "scheduler: RETENTION_ENABLED=false，thread_retention 不执行"
            "（删数据的功能必须显式打开）"
        )
        return {"processed": 0, "skipped": 0, "failed": 0, "dry_run": True, "reason": "disabled"}
    if rt.thread_index is None or rt.checkpointer is None:
        logger.warning("scheduler: thread_index/checkpointer 未装配，thread_retention 无事可做")
        return {
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "dry_run": True,
            "reason": "storage_unavailable",
        }
    dry_run = settings.dry_run or force_dry_run
    counts: dict[str, Any] = {"processed": 0, "skipped": 0, "failed": 0, "dry_run": dry_run}

    # 多实例去重（ADR-012）：不等待，抢不到即让位（另一实例正在跑）。
    lock_token: str | None = None
    locked_out = False
    if rt.redis is not None:
        lock_token = await rt.redis.acquire_lock(
            RETENTION_LOCK,
            ttl_seconds=rt.settings.redis.lock_ttl_seconds,
            acquire_timeout_seconds=0.0,
        )
        locked_out = lock_token is None
    if locked_out:
        logger.info("scheduler: 保留期清理全局锁被持有（其他实例在跑），本实例让位")
        return {**counts, "reason": "locked"}

    renew_task: asyncio.Task[None] | None = None
    try:
        if rt.redis is not None and lock_token is not None:
            renew_task = asyncio.create_task(
                _renew_lock_heartbeat(
                    rt.redis, RETENTION_LOCK, lock_token, rt.settings.redis.lock_ttl_seconds
                )
            )
        older_than = time.time() - settings.max_idle_days * 86400.0
        candidates = await rt.thread_index.list_idle_threads(older_than, settings.batch_size)
        for thread_id in candidates:
            # 删除前复核：枚举之后该线程可能又活跃了（或已被别处删除）。
            # 删掉一段刚用过的对话是本功能最坏的失误——宁可本轮放过。
            try:
                entry = await rt.thread_index.get_thread_index(thread_id)
            except Exception as exc:  # 复核读失败也只算单条失败，不中止整批
                counts["failed"] += 1
                logger.warning(
                    "scheduler: 保留期清理复核失败 %s：%s: %s",
                    thread_id,
                    type(exc).__name__,
                    exc,
                )
                continue
            if entry is None or entry.updated_at >= older_than:
                counts["skipped"] += 1
                continue
            if dry_run:
                idle_days = (time.time() - entry.updated_at) / 86400.0
                logger.info(
                    "thread_retention: [dry-run] 将删除线程 %s（闲置 %.1f 天，阈值 %d 天）",
                    thread_id,
                    idle_days,
                    settings.max_idle_days,
                )
                counts["processed"] += 1
                continue
            try:
                await purge_thread_data(rt, thread_id)
            except TreeBusyError:
                # 该线程正有在途树写（invoke/维护操作）——本轮跳过，下轮再清。
                counts["skipped"] += 1
                logger.info(
                    "scheduler: 线程 %s 正有在途写（树锁争用），保留期清理本轮跳过", thread_id
                )
            except Exception as exc:  # 单线程失败不中断批次
                counts["failed"] += 1
                logger.warning(
                    "scheduler: 保留期清理失败 %s：%s: %s", thread_id, type(exc).__name__, exc
                )
            else:
                counts["processed"] += 1
    finally:
        if renew_task is not None:
            renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew_task
        if lock_token is not None and rt.redis is not None:
            try:
                await rt.redis.release_lock(RETENTION_LOCK, lock_token)
            except Exception:
                logger.warning("scheduler: 保留期清理全局锁释放失败（TTL 兜底过期）", exc_info=True)
    logger.info("scheduler: thread_retention 完成：%s", counts)
    return counts


async def _run_thread_retention(rt: AgentRuntime, params: dict[str, Any]) -> dict[str, Any]:
    # 参数只能把运行推向只读演练，不能关掉配置里的 dry_run（见 run_thread_retention）。
    return await run_thread_retention(rt, force_dry_run=bool(params.get("dry_run", False)))


# ─────────────────────────── 审计/版本表保留期清理（WP2 条目 19） ───────────────────────────

AUDIT_RETENTION_LOCK = "lock:audit_retention"


async def run_audit_retention(rt: AgentRuntime, *, force_dry_run: bool = False) -> dict[str, Any]:
    """删除超过 ``audit_days`` 天的工具调用审计与记忆操作/版本记录。

    与 ``run_thread_retention`` 同口径的两道闸：``RETENTION_AUDIT_ENABLED``
    默认 False（删数据必须显式打开）；``RETENTION_DRY_RUN`` 默认 True（首次
    只打日志确认范围）。多实例经 Redis 全局锁 ``lock:audit_retention`` 去重，
    持锁期间心跳续租。工具审计与记忆审计各自独立失败，不互相阻塞。
    """
    settings = rt.settings.retention
    counts: dict[str, Any] = {
        "tool_calls": 0,
        "memory_ops": 0,
        "memory_versions": 0,
        "failed": 0,
        "dry_run": True,
    }
    if not settings.audit_enabled:
        logger.warning(
            "scheduler: RETENTION_AUDIT_ENABLED=false，audit_retention 不执行"
            "（删数据的功能必须显式打开）"
        )
        return {**counts, "reason": "disabled"}
    recorder = rt.tool_recorder
    memory = rt.memory
    purge_audit = getattr(memory, "purge_audit", None) if memory is not None else None
    if recorder is None and purge_audit is None:
        logger.warning("scheduler: 审计存储未装配，audit_retention 无事可做")
        return {**counts, "reason": "storage_unavailable"}
    dry_run = settings.dry_run or force_dry_run
    counts["dry_run"] = dry_run
    cutoff = time.time() - settings.audit_days * 86400.0

    lock_token: str | None = None
    if rt.redis is not None:
        lock_token = await rt.redis.acquire_lock(
            AUDIT_RETENTION_LOCK,
            ttl_seconds=rt.settings.redis.lock_ttl_seconds,
            acquire_timeout_seconds=0.0,
        )
        if lock_token is None:
            logger.info("scheduler: 审计保留期清理全局锁被持有（其他实例在跑），本实例让位")
            return {**counts, "reason": "locked"}

    renew_task: asyncio.Task[None] | None = None
    try:
        if rt.redis is not None and lock_token is not None:
            renew_task = asyncio.create_task(
                _renew_lock_heartbeat(
                    rt.redis,
                    AUDIT_RETENTION_LOCK,
                    lock_token,
                    rt.settings.redis.lock_ttl_seconds,
                )
            )
        if dry_run:
            logger.info(
                "audit_retention: [dry-run] 将删除早于 %.1f 天前的审计记录（cutoff=%.0f）",
                settings.audit_days,
                cutoff,
            )
            return {**counts, "reason": "dry_run", "cutoff": cutoff}
        if recorder is not None:
            delete_older = getattr(recorder, "delete_older_than", None)
            if delete_older is None:
                logger.warning("scheduler: 当前工具审计后端不支持 delete_older_than，跳过")
            else:
                try:
                    counts["tool_calls"] = int(await delete_older(cutoff))
                except Exception:
                    counts["failed"] += 1
                    logger.warning("scheduler: 工具审计保留期清理失败", exc_info=True)
        if purge_audit is not None:
            try:
                purged = await purge_audit(cutoff)
                counts["memory_ops"] = int(purged.get("memory_ops", 0))
                counts["memory_versions"] = int(purged.get("memory_versions", 0))
            except Exception:
                counts["failed"] += 1
                logger.warning("scheduler: 记忆审计保留期清理失败", exc_info=True)
    finally:
        if renew_task is not None:
            renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew_task
        if lock_token is not None and rt.redis is not None:
            try:
                await rt.redis.release_lock(AUDIT_RETENTION_LOCK, lock_token)
            except Exception:
                logger.warning(
                    "scheduler: 审计保留期清理全局锁释放失败（TTL 兜底过期）", exc_info=True
                )
    logger.info("scheduler: audit_retention 完成：%s", counts)
    return counts


async def _run_audit_retention(rt: AgentRuntime, params: dict[str, Any]) -> dict[str, Any]:
    return await run_audit_retention(rt, force_dry_run=bool(params.get("dry_run", False)))


register_job_type("noop", _run_noop)
register_job_type("memory_nightly_capture", _run_memory_nightly_capture)
register_job_type("miner_batch", _run_miner_batch)
register_job_type("thread_retention", _run_thread_retention)
register_job_type("audit_retention", _run_audit_retention)


# ─────────────────────────── 调度器 ───────────────────────────


@dataclass
class _JobState:
    job: SchedulerJob
    consecutive_failures: int = 0
    last_run_at: float | None = None
    last_outcome: str = "pending"  # pending | ok | error
    last_error: str = ""


class Scheduler:
    """按声明跑定时任务；每任务独立循环 + 指数退避 + 手动触发。"""

    def __init__(self, runtime: AgentRuntime, jobs: list[SchedulerJob]) -> None:
        self._rt = runtime
        self._states = {job.name: _JobState(job=job) for job in jobs}
        self._tasks: list[asyncio.Task[None]] = []
        self._running = False
        # per-job 互斥（账本 流式-6）：trigger/定时循环共用，单进程内
        # 防同一任务重入并发执行（redis 全局锁只是多实例层）。
        self._job_locks: dict[str, asyncio.Lock] = {}

    @property
    def jobs(self) -> list[SchedulerJob]:
        return [state.job for state in self._states.values()]

    def start(self) -> None:
        """启动各任务循环（幂等：重复调用不叠加任务）。"""
        if self._running:
            return
        self._running = True
        for state in self._states.values():
            self._tasks.append(asyncio.create_task(self._loop(state)))
        logger.info(
            "scheduler: 已启动 %d 个任务：%s",
            len(self._states),
            [s.job.name for s in self._states.values()],
        )

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def trigger(self, job_name: str) -> bool:
        """立即执行一次（webhook 入口用）；返回是否命中任务。

        经 ``spawn_background`` 调度并立即返回——执行结果看日志与
        ``status()``。刻意是同步方法：只做注册表查找 + 任务投递。
        """
        state = self._states.get(job_name)
        if state is None:
            return False
        from agent_base.entrypoints.server.background import spawn_background

        spawn_background(self._execute_guarded(state), name=f"scheduler:{job_name}")
        return True

    def status(self) -> dict[str, Any]:
        """任务状态摘要（/health 消费：连续失败>0 即非 ok）。"""
        return {
            "running": self._running,
            "jobs": {
                state.job.name: {
                    "type": state.job.type,
                    "last_outcome": state.last_outcome,
                    "last_run_at": state.last_run_at,
                    "consecutive_failures": state.consecutive_failures,
                    "last_error": state.last_error[:200],
                }
                for state in self._states.values()
            },
        }

    def health(self) -> str:
        """/health 组件口径：ok（全部正常）/ degraded（有连续失败）。"""
        if not self._running and self._states:
            return "degraded"
        if any(state.consecutive_failures > 0 for state in self._states.values()):
            return "degraded"
        return "ok"

    async def _execute_guarded(self, state: _JobState) -> None:
        """per-job 互斥（账本 流式-6）：定时批跑中手动触发/webhook 重试
        会让同一 state 并发执行（计数交错覆写、单进程夜间批双跑重复写
        记忆）。进程内锁兜底——redis 全局锁只是多实例层。"""
        lock = self._job_locks.setdefault(state.job.name, asyncio.Lock())
        if lock.locked():
            logger.info("scheduler: 任务 %s 上一轮仍在跑，跳过本次触发", state.job.name)
            return
        async with lock:
            await self._execute(state)

    async def _loop(self, state: _JobState) -> None:
        while True:
            if not self._running:
                return
            delay = next_delay(state.job.schedule)
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            await self._execute_guarded(state)
            if state.consecutive_failures:
                backoff = min(
                    _BACKOFF_BASE_SECONDS * (2 ** (state.consecutive_failures - 1)),
                    _BACKOFF_MAX_SECONDS,
                )
                logger.warning(
                    "scheduler: 任务 %s 连续失败 %d 次，退避 %.0fs",
                    state.job.name,
                    state.consecutive_failures,
                    backoff,
                )
                try:
                    await asyncio.sleep(backoff)
                except asyncio.CancelledError:
                    return

    async def _execute(self, state: _JobState) -> None:
        job = state.job
        state.last_run_at = time.time()
        task_queue = getattr(self._rt, "task_queue", None)
        if task_queue is not None:
            task_type = (
                "retention" if job.type in ("thread_retention", "audit_retention") else "scheduler"
            )
            supports = getattr(task_queue, "supports", None)
            if supports is None or supports(task_type):
                payload: dict[str, Any] = (
                    {"action": job.type, "params": job.params}
                    if task_type == "retention"
                    else {"job_name": job.name, "job_type": job.type, "params": job.params}
                )
                try:
                    await task_queue.publish(task_type, payload)
                except Exception:
                    logger.warning(
                        "scheduler: 任务 %s 入队失败，回退进程内执行", job.name, exc_info=True
                    )
                else:
                    state.consecutive_failures = 0
                    state.last_outcome = "ok"
                    state.last_error = ""
                    logger.info("scheduler: 任务 %s 已入队（%s）", job.name, task_type)
                    return
        runner = JOB_RUNNERS[job.type]
        try:
            result = await runner(self._rt, job.params)
        except Exception as exc:
            state.consecutive_failures += 1
            state.last_outcome = "error"
            state.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("scheduler: 任务 %s 失败：%s", job.name, state.last_error)
            return
        state.consecutive_failures = 0
        state.last_outcome = "ok"
        state.last_error = ""
        logger.info("scheduler: 任务 %s 完成：%s", job.name, result)


def build_scheduler(settings: Settings, runtime: AgentRuntime) -> Scheduler | None:
    """按 settings 装配调度器：未启用返回 None；声明非法启动失败。"""
    if not settings.scheduler.enabled:
        return None
    jobs = parse_jobs(settings.scheduler.jobs_json)
    if not jobs:
        logger.info("scheduler: SCHEDULER_ENABLED=true 但没有任务声明，空转关闭")
        return None
    return Scheduler(runtime, jobs)
