"""全接口响应速度基准（api_bench）。

方法论：
- 生产形态装配：CHECKPOINTER_BACKEND=mysql（对话持久化、线程索引、附件
  存储全部落 MySQL），Redis/日志外送关闭。库是 bench **自建自删**的随机
  后缀临时库，表结构经两条 alembic 链生成——与 docker-compose 的部署路径
  同构（``--schema runtime`` 改为运行时自举，用于 MySQL 5.7 兼容路径）。
- LLM 用无限脚本化替身（零网络），使测得的是**框架/存储/序列化开销**
  而非外部模型时延。
- 经 httpx ASGITransport 直连 ASGI 栈（含全部中间件：CORS、body 上限、
  可观测性、路由、依赖注入、序列化），排除 TCP/网络噪声。
- 每端点先预热（5 次）再计时；流式端点计时到流完整消费完毕。
- 输出 min/p50/mean/p95/max（毫秒）与状态码，存 JSON 供前后对比。结果
  里记录 MySQL 服务端版本与表结构来源——不同版本之间数字不可直接比。

用法::

    python experiments/api_bench/bench_api.py [--iters-light 200] [--tag base]

连接参数取进程环境里的 ``CHECKPOINTER_MYSQL_{HOST,PORT,USER,PASSWORD}``
（默认 127.0.0.1:3306 / root / 空密码）；库名恒为随机后缀，环境里的
``CHECKPOINTER_MYSQL_DATABASE`` 被覆盖——bench 永远不会写进既有库。建库
账号需要 CREATE DATABASE 权限。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

# 随机后缀的临时库：bench 自建自删，绝不触碰连接参数指向的既有库。
_BENCH_DATABASE = f"agent_base_bench_{uuid.uuid4().hex[:8]}"

# 环境变量必须在导入本项目的任何模块之前设定。
os.environ["CHECKPOINTER_BACKEND"] = "mysql"
for _key, _default in (("HOST", "127.0.0.1"), ("PORT", "3306"), ("USER", "root"), ("PASSWORD", "")):
    os.environ.setdefault(f"CHECKPOINTER_MYSQL_{_key}", _default)
os.environ["CHECKPOINTER_MYSQL_DATABASE"] = _BENCH_DATABASE
# BENCH_REDIS=1：开启 Redis 共享状态层（SSE 事件镜像、nonce、锁……），
# 测"含镜像发布"的形态（perf B4）。键前缀换成 bench 专属，不污染真实
# 键空间；连接串取环境 REDIS_URL（默认本机）。
_REDIS_ON = (
    os.environ.get("BENCH_REDIS", "").strip().lower() in ("1", "true", "yes")
    or "--redis" in sys.argv
)
# BENCH_STREAM_TOKENS=N（>0）：模型逐 token 流式输出 N 个分块——每次调用
# 仍是同一条回复，但一轮 SSE 流上有 N 个 delta 事件（真实 LLM 的形态）。
# 默认 0 = 每轮一个分块（与既有基线同口径）。SSE 镜像发布的开销与事件数
# 成正比，要量它必须用流式形态（perf B4）。
_STREAM_TOKENS = max(0, int(os.environ.get("BENCH_STREAM_TOKENS", "0") or 0))
if _REDIS_ON:
    os.environ["REDIS_ENABLED"] = "true"
    os.environ["REDIS_KEY_PREFIX"] = "agent-base-bench:"
else:
    os.environ["REDIS_ENABLED"] = "false"
os.environ["LOG_QUEUE_ENABLED"] = "false"
os.environ["SCHEDULER_ENABLED"] = "false"

sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "tests"))

import httpx  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402

from agent_base.core.bootstrap import AgentRuntime  # noqa: E402
from agent_base.core.config import Settings  # noqa: E402
from agent_base.core.storage import build_core_store  # noqa: E402
from agent_base.entrypoints.server import create_app  # noqa: E402
from agent_base.extensions.filestore import build_uploaded_file_store  # noqa: E402
from agent_base.extensions.memory import build_checkpointer  # noqa: E402
from agent_base.modules.chat.module import ChatModule  # noqa: E402
from agent_base.modules.writer.module import WriterModule  # noqa: E402
from fakes import ScriptedChatModel  # noqa: E402


def _admin_connect() -> Any:
    """不选库的管理连接（建库 / 删库 / 探版本）。"""
    import pymysql  # type: ignore[import-untyped]

    return pymysql.connect(
        host=os.environ["CHECKPOINTER_MYSQL_HOST"],
        port=int(os.environ["CHECKPOINTER_MYSQL_PORT"]),
        user=os.environ["CHECKPOINTER_MYSQL_USER"],
        password=os.environ["CHECKPOINTER_MYSQL_PASSWORD"],
        autocommit=True,
    )


def create_bench_database(schema: str = "alembic") -> None:
    """建随机后缀的临时库；``schema="alembic"`` 时再跑两条迁移链建表。

    alembic env 的连接参数**显式给全**（``AGENT_BASE_DB_*``）：它读不到
    有效配置时会静默回退到默认 DSN（root@127.0.0.1:3306/agent_base）——
    那可能是一个真实库。
    """
    with _admin_connect() as conn, conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE `{_BENCH_DATABASE}` CHARACTER SET utf8mb4")
    if schema == "runtime":
        return
    for key in ("HOST", "PORT", "USER", "PASSWORD"):
        os.environ[f"AGENT_BASE_DB_{key}"] = os.environ[f"CHECKPOINTER_MYSQL_{key}"]
    os.environ["AGENT_BASE_DB_NAME"] = _BENCH_DATABASE
    from alembic import command
    from alembic.config import Config

    for ini in (_REPO_ROOT / "alembic.ini", _REPO_ROOT / "packages/agent-base-memory/alembic.ini"):
        command.upgrade(Config(str(ini)), "head")


def drop_bench_database() -> None:
    with _admin_connect() as conn, conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{_BENCH_DATABASE}`")


def mysql_version() -> str:
    with _admin_connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        row = cur.fetchone()
    return str(row[0]) if row else ""


class EndlessChatModel(ScriptedChatModel):
    """永不耗尽的脚本化模型：每次调用返回固定短回复（零网络）。

    ``BENCH_STREAM_TOKENS=N`` 时同一轮对话改为逐 token 流式输出 N 个分块
    （见 ``_STREAM_TOKENS``）。
    """

    def _next(self) -> AIMessage:
        return AIMessage(content="好的，这是一条基准回复。")

    async def _astream(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        self._received.append(list(messages))
        if _STREAM_TOKENS > 0:
            for _ in range(_STREAM_TOKENS):
                yield ChatGenerationChunk(message=AIMessageChunk(content="好"))
            return
        yield ChatGenerationChunk(message=AIMessageChunk(content=str(self._next().content)))


async def _build_runtime() -> AgentRuntime:
    settings = Settings(_env_file=None, llm_api_key="sk-test")
    checkpointer = await build_checkpointer(settings)
    core_store = await build_core_store(settings)
    file_store = await build_uploaded_file_store(settings)
    redis_service = None
    if settings.redis.enabled:
        from agent_base.extensions.redissvc import RedisService

        redis_service = await RedisService.create(settings.redis)
    return AgentRuntime(
        settings=settings,
        llm=EndlessChatModel([]),
        modules={"chat": ChatModule(), "writer": WriterModule()},
        tools=[],
        checkpointer=checkpointer,
        thread_index=core_store,
        plan_store=core_store,
        file_store=file_store,
        redis=redis_service,
    )


def _make_pdf(pages: int) -> bytes:
    """用 pypdf 现场生成 N 页的最小 PDF（每页一段文本）。"""
    import io

    from pypdf import PdfWriter
    from pypdf.generic import (
        ArrayObject,
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        NumberObject,
    )

    writer = PdfWriter()
    for i in range(pages):
        page = writer.add_blank_page(width=612, height=792)
        content = f"BT /F1 12 Tf 72 720 Td (bench page {i}) Tj ET".encode("latin-1")
        resources = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Font"),
                                NameObject("/Subtype"): NameObject("/Type1"),
                                NameObject("/BaseFont"): NameObject("/Helvetica"),
                            }
                        )
                    }
                )
            }
        )
        page[NameObject("/Resources")] = resources
        stream = DecodedStreamObject()
        stream.set_data(content)
        stream[NameObject("/Length")] = NumberObject(len(content))
        ref = writer._add_object(stream)
        page[NameObject("/Contents")] = ArrayObject([ref])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _percentile(values: list[float], pct: float) -> float:
    """线性插值百分位（与 numpy 默认口径一致）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


class Bench:
    """端点计时器：预热 + 重复请求，收集毫秒延迟与末次状态码。"""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def _once(self, spec: dict[str, Any]) -> tuple[float, int]:
        method: str = spec["method"]
        url: str = spec["url"]
        start = time.perf_counter()
        status = 0
        if spec.get("stream"):
            async with self.client.stream(method, url, json=spec.get("json")) as resp:
                status = resp.status_code
                async for _ in resp.aiter_text():
                    pass
        elif method == "POST" and spec.get("files"):
            resp = await self.client.post(url, files=spec["files"], data=spec.get("data") or {})
            status = resp.status_code
            if spec.get("capture"):
                spec["capture"](resp)
        else:
            resp = await self.client.request(method, url, json=spec.get("json"))
            status = resp.status_code
            if spec.get("capture"):
                spec["capture"](resp)
        return (time.perf_counter() - start) * 1000.0, status

    async def run(self, spec: dict[str, Any], iters: int, warmup: int = 5) -> dict[str, Any]:
        for _ in range(warmup):
            with contextlib.suppress(Exception):
                await self._once(spec)
        samples: list[float] = []
        status = 0
        for _ in range(iters):
            try:
                latency, status = await self._once(spec)
            except Exception:
                samples.append(-1.0)
                status = -1
                continue
            samples.append(latency)
        ok = [s for s in samples if s >= 0]
        return {
            "name": spec["name"],
            "status": status,
            "n": iters,
            "errors": iters - len(ok),
            "min": round(min(ok), 3) if ok else None,
            "p50": round(_percentile(ok, 50), 3) if ok else None,
            "mean": round(statistics.fmean(ok), 3) if ok else None,
            "p95": round(_percentile(ok, 95), 3) if ok else None,
            "max": round(max(ok), 3) if ok else None,
        }


async def _seed(client: httpx.AsyncClient) -> dict[str, Any]:
    """构造基准数据：12 个会话线程（每个 2 轮）+ 1 份上传文档。"""
    for i in range(12):
        tid = f"seed{i:02d}"
        for turn in range(2):
            async with client.stream(
                "POST",
                "/v1/agents/chat/invoke",
                json={"message": f"种子消息 {i}-{turn}：请总结一下这段话。", "thread_id": tid},
            ) as resp:
                resp.raise_for_status()
                async for _ in resp.aiter_text():
                    pass
    doc = "这是一份基准测试文档。\n\n" + ("基准段落内容，用于检索与切片视图。\n\n" * 20)
    resp = await client.post(
        "/v1/agents/chat/files",
        files={"file": ("bench-doc.md", doc.encode("utf-8"), "text/markdown")},
    )
    resp.raise_for_status()
    file_id = resp.json()["file_id"]
    return {"main_thread": "seed00", "file_id": file_id}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters-light", type=int, default=200)
    parser.add_argument("--iters-sql", type=int, default=100)
    parser.add_argument("--iters-sse", type=int, default=30)
    parser.add_argument("--iters-mut", type=int, default=15)
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument(
        "--redis",
        action="store_true",
        help="enable Redis shared state layer (same as BENCH_REDIS=1)",
    )
    parser.add_argument("--out", type=str, default="")
    parser.add_argument(
        "--schema",
        choices=("alembic", "runtime"),
        default="alembic",
        help="表结构来源：alembic=两条迁移链（与部署同构，默认）；runtime=运行时自举",
    )
    args = parser.parse_args()

    create_bench_database(args.schema)
    try:
        await _run(args, mysql_version())
    finally:
        drop_bench_database()


async def _run(args: argparse.Namespace, version: str) -> None:
    rt = await _build_runtime()
    try:
        await _bench(args, version, rt)
    finally:
        # 先关连接池与 checkpointer 连接，再由调用方删库。
        await rt.close()


async def _bench(args: argparse.Namespace, version: str, rt: AgentRuntime) -> None:
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://bench", timeout=60.0) as client,
        app.router.lifespan_context(app),
    ):
        seeded = await _seed(client)
        tid = seeded["main_thread"]
        file_id = seeded["file_id"]

        # DELETE 用例的消耗性线程：每轮先建后删。
        disposables: list[str] = []
        for i in range(args.iters_mut + 5):
            dtid = f"disp{i:02d}"
            async with client.stream(
                "POST",
                "/v1/agents/chat/invoke",
                json={"message": "临时线程", "thread_id": dtid},
            ) as resp:
                async for _ in resp.aiter_text():
                    pass
            disposables.append(dtid)

        # PATCH/restore 需要节点 id：从树上取一个非根节点。
        tree_resp = await client.get(f"/v1/agents/chat/threads/{tid}/tree")
        nodes = tree_resp.json()["nodes"]
        non_root = next((n["node_id"] for n in nodes if n.get("parent_id")), nodes[0]["node_id"])

        specs: list[dict[str, Any]] = [
            {
                "name": "GET /health",
                "method": "GET",
                "url": "/health",
                "iters": args.iters_light,
            },
            {
                "name": "GET /v1/modules",
                "method": "GET",
                "url": "/v1/modules",
                "iters": args.iters_light,
            },
            {
                "name": "GET /metrics",
                "method": "GET",
                "url": "/metrics",
                "iters": args.iters_light,
            },
            {
                "name": "GET /v1/agents/chat/threads（列表 12 线程）",
                "method": "GET",
                "url": "/v1/agents/chat/threads",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}（历史 4 消息）",
                "method": "GET",
                "url": "/v1/agents/chat/threads/" + tid,
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/tool-calls",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/tool-calls",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/plan",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/plan",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/tree",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/tree",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/tree?with_content=true",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/tree?with_content=true",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/export?format=md",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/export",
                "iters": args.iters_sql,
            },
            {
                "name": "POST /threads/{tid}/jump",
                "method": "POST",
                "url": f"/v1/agents/chat/threads/{tid}/jump",
                "json": {"node_id": non_root},
                "iters": args.iters_mut,
            },
            {
                "name": "PATCH /threads/{tid}/nodes/{nid}（starred）",
                "method": "PATCH",
                "url": f"/v1/agents/chat/threads/{tid}/nodes/{non_root}",
                "json": {"starred": True},
                "iters": args.iters_mut,
            },
            {
                "name": "POST /threads/{tid}/nodes/{nid}/restore",
                "method": "POST",
                "url": f"/v1/agents/chat/threads/{tid}/nodes/{non_root}/restore",
                "iters": args.iters_mut,
            },
            {
                "name": "POST /chat/invoke（既有线程，SSE 全消费）",
                "method": "POST",
                "url": "/v1/agents/chat/invoke",
                "json": {"message": "再来一轮基准对话。", "thread_id": tid},
                "stream": True,
                "iters": args.iters_sse,
            },
            {
                "name": "POST /chat/invoke（新线程冷启动，SSE）",
                "method": "POST",
                "url": "/v1/agents/chat/invoke",
                "json": {"message": "新线程冷启动一轮。"},
                "stream": True,
                "iters": args.iters_sse,
            },
            {
                "name": "POST /threads/{tid}/continue（空转续跑）",
                "method": "POST",
                "url": f"/v1/agents/chat/threads/{tid}/continue",
                "stream": True,
                "iters": args.iters_sse,
            },
            {
                "name": "POST /threads/{tid}/resume（无待审批 409）",
                "method": "POST",
                "url": f"/v1/agents/chat/threads/{tid}/resume",
                "json": {"decisions": {"tc1": {"action": "approve"}}},
                "iters": args.iters_sql,
            },
            {
                "name": "GET /threads/{tid}/events（SSE 重放，首帧）",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/events",
                "stream": True,
                # Redis 开启时这是一条永不终止的观察流，而 httpx 的
                # ASGITransport 不支持流式（它把应用跑到结束、把响应体
                # 攒齐再返回）——在它上面永远等不到返回，只能跳过。
                "skip_when_redis": True,
                "iters": args.iters_sql,
            },
            {
                "name": "POST /chat/files（上传 2KB 文档）",
                "method": "POST",
                "url": "/v1/agents/chat/files",
                "files": {
                    "file": (
                        "bench-upload.md",
                        ("# 上传基准\n\n" + "段落内容。\n\n" * 40).encode("utf-8"),
                        "text/markdown",
                    )
                },
                "iters": args.iters_mut,
            },
            {
                "name": "GET /files/{fid}/preview",
                "method": "GET",
                "url": f"/v1/agents/chat/files/{file_id}/preview",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /files/{fid}/chunks",
                "method": "GET",
                "url": f"/v1/agents/chat/files/{file_id}/chunks",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /files/{fid}/raw",
                "method": "GET",
                "url": f"/v1/agents/chat/files/{file_id}/raw",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /knowledge/files",
                "method": "GET",
                "url": "/knowledge/files",
                "iters": args.iters_sql,
            },
            {
                "name": "GET /knowledge/search?q=基准",
                "method": "GET",
                "url": "/knowledge/search?q=" + "基准",
                "iters": args.iters_sql,
            },
            {
                "name": "POST /v1/triggers/nonexistent_job",
                "method": "POST",
                "url": "/v1/triggers/nonexistent_job",
                "iters": args.iters_light,
            },
            {
                "name": "GET /nonexistent（未匹配路由 404）",
                "method": "GET",
                "url": "/nonexistent",
                "iters": args.iters_light,
            },
            {
                "name": "DELETE /threads/{tid}（真实删除，消耗线程）",
                "method": "DELETE",
                "url": "__DYNAMIC__",
                "iters": args.iters_mut,
                "pool": disposables,
            },
        ]

        bench = Bench(client)
        results = []
        for spec in specs:
            if spec.get("skip_when_redis") and _REDIS_ON:
                print(f"skipped (ASGITransport 不支持流式): {spec['name']}")
                continue
            if "pool" in spec:
                pool: list[str] = spec.pop("pool")

                async def _run_pooled(
                    spec: dict[str, Any] = spec, pool: list[str] = pool
                ) -> dict[str, Any]:
                    samples: list[float] = []
                    status = 0
                    for tid_i in pool:
                        url = f"/v1/agents/chat/threads/{tid_i}"
                        start = time.perf_counter()
                        resp = await client.request(spec["method"], url)
                        status = resp.status_code
                        samples.append((time.perf_counter() - start) * 1000.0)
                    ok = samples
                    return {
                        "name": spec["name"],
                        "status": status,
                        "n": len(pool),
                        "errors": 0,
                        "min": round(min(ok), 3),
                        "p50": round(_percentile(ok, 50), 3),
                        "mean": round(statistics.fmean(ok), 3),
                        "p95": round(_percentile(ok, 95), 3),
                        "max": round(max(ok), 3),
                    }

                results.append(await _run_pooled())
                continue
            iters = spec.pop("iters")
            results.append(await bench.run(spec, iters))

        # perf B1 并发场景：大 PDF 上传进行中打 /health——事件循环是否被
        # 解析占住的真实指标。PDF 用 pypdf 的 PdfWriter 现场生成，不依赖
        # 外部文件；上传时长与并发 /health 各记一行。（修复前解析内联占住
        # 事件循环，/health ≈ 解析时长；移出线程后仍受 Python GIL 竞争影响，
        # 实测 p50 几十 ms 而非理想值的 <5 ms——诚实记录，见规划文档。）
        pdf_bytes = _make_pdf(pages=100)
        upload_samples: list[float] = []
        health_samples: list[float] = []
        upload_errors = 0
        health_errors = 0
        upload_status = 0
        health_status = 0
        for _ in range(3):
            t0 = time.perf_counter()
            upload_task = asyncio.create_task(
                client.post(
                    "/v1/agents/chat/files",
                    files={"file": ("bench-100p.pdf", pdf_bytes, "application/pdf")},
                )
            )
            # 等上传请求进入解析阶段。
            await asyncio.sleep(0.05)
            h_start = time.perf_counter()
            h_resp = await client.get("/health")
            health_samples.append((time.perf_counter() - h_start) * 1000.0)
            health_status = h_resp.status_code
            if health_status != 200:
                health_errors += 1
            resp = await upload_task
            upload_samples.append((time.perf_counter() - t0) * 1000.0)
            upload_status = resp.status_code
            if resp.status_code != 200:
                upload_errors += 1

        def _stats(name: str, samples: list[float], status: int, errors: int) -> dict[str, Any]:
            return {
                "name": name,
                "status": status,
                "n": len(samples),
                "errors": errors,
                "min": round(min(samples), 3),
                "p50": round(_percentile(samples, 50), 3),
                "mean": round(statistics.fmean(samples), 3),
                "p95": round(_percentile(samples, 95), 3),
                "max": round(max(samples), 3),
            }

        results.append(
            _stats(
                "POST /chat/files（100 页 PDF 上传）", upload_samples, upload_status, upload_errors
            )
        )
        results.append(
            _stats(
                "POST /chat/files（100 页 PDF 上传，上传期间的 /health p50）",
                health_samples,
                health_status,
                health_errors,
            )
        )

        # 上传撤销：撤销上传阶段捕获到的文件。
        # （capture 在流式 POST 上未捕获，这里直接补传 5 个再撤销。）
        revoke_ids: list[str] = []
        for i in range(5):
            resp = await client.post(
                "/v1/agents/chat/files",
                files={
                    "file": (
                        f"revoke{i}.md",
                        b"# revoke bench\n\ncontent\n",
                        "text/markdown",
                    )
                },
            )
            if resp.status_code == 200:
                revoke_ids.append(resp.json()["file_id"])
        if revoke_ids:
            samples = []
            status = 0
            for fid in revoke_ids:
                start = time.perf_counter()
                resp = await client.request("DELETE", f"/v1/agents/chat/files/{fid}")
                status = resp.status_code
                samples.append((time.perf_counter() - start) * 1000.0)
            results.append(
                {
                    "name": "DELETE /files/{fid}（撤销上传）",
                    "status": status,
                    "n": len(revoke_ids),
                    "errors": 0,
                    "min": round(min(samples), 3),
                    "p50": round(_percentile(samples, 50), 3),
                    "mean": round(statistics.fmean(samples), 3),
                    "p95": round(_percentile(samples, 95), 3),
                    "max": round(max(samples), 3),
                }
            )

        payload = {
            "tag": args.tag,
            "generated_at": time.time(),
            "mysql_version": version,
            "schema": args.schema,
            "redis": _REDIS_ON,
            "stream_tokens": _STREAM_TOKENS,
            "results": results,
        }
        out_path = args.out or str(Path(__file__).parent / f"results-{args.tag}.json")
        Path(out_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        header = (
            "| 接口 | 状态 | n | min | p50 | mean | p95 | max |\n"
            "|---|---|---|---|---|---|---|---|\n"
        )
        rows = "".join(
            f"| {r['name']} | {r['status']} | {r['n']} | {r['min']} | {r['p50']} "
            f"| {r['mean']} | {r['p95']} | {r['max']} |\n"
            for r in results
        )
        # 元数据以 HTML 注释落在表格前：渲染不可见，又与数字同行同文件。
        meta = (
            f"<!-- mysql={version} schema={args.schema} redis={_REDIS_ON} "
            f"stream_tokens={_STREAM_TOKENS} tag={args.tag} -->\n"
        )
        report = meta + header + rows
        Path(out_path).with_suffix(".md").write_text(report, encoding="utf-8")
        print(meta.strip())
        print(report[len(meta) :])
        print(f"saved: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
