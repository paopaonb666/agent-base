"""全接口响应速度基准（api_bench）。

方法论：
- 生产形态装配：CHECKPOINTER_BACKEND=sqlite（对话持久化、线程索引、
  附件存储全部落 sqlite），Redis/日志外送关闭（与默认部署一致）。
- LLM 用无限脚本化替身（零网络），使测得的是**框架/存储/序列化开销**
  而非外部模型时延。
- 经 httpx ASGITransport 直连 ASGI 栈（含全部中间件：CORS、body 上限、
  可观测性、路由、依赖注入、序列化），排除 TCP/网络噪声。
- 每端点先预热（5 次）再计时；流式端点计时到流完整消费完毕。
- 输出 min/p50/mean/p95/max（毫秒）与状态码，存 JSON 供前后对比。

用法::

    python experiments/api_bench/bench_api.py [--iters-light 200] [--tag base]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# 环境变量必须在导入本项目的任何模块之前设定。
_BENCH_DIR = tempfile.mkdtemp(prefix="agent-base-bench-")
os.environ["CHECKPOINTER_BACKEND"] = "sqlite"
os.environ["CHECKPOINTER_SQLITE_PATH"] = str(Path(_BENCH_DIR) / "bench.db")
os.environ["REDIS_ENABLED"] = "false"
os.environ["LOG_QUEUE_ENABLED"] = "false"
os.environ["SCHEDULER_ENABLED"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import httpx  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from agent_base.core.bootstrap import AgentRuntime  # noqa: E402
from agent_base.core.config import Settings  # noqa: E402
from agent_base.core.storage import build_core_store  # noqa: E402
from agent_base.entrypoints.server import create_app  # noqa: E402
from agent_base.extensions.filestore import build_uploaded_file_store  # noqa: E402
from agent_base.extensions.memory import build_checkpointer  # noqa: E402
from agent_base.modules.chat.module import ChatModule  # noqa: E402
from agent_base.modules.writer.module import WriterModule  # noqa: E402
from fakes import ScriptedChatModel  # noqa: E402


class EndlessChatModel(ScriptedChatModel):
    """永不耗尽的脚本化模型：每次调用返回固定短回复（零网络）。"""

    def _next(self) -> AIMessage:
        return AIMessage(content="好的，这是一条基准回复。")


async def _build_runtime() -> AgentRuntime:
    settings = Settings(_env_file=None, llm_api_key="sk-test")
    checkpointer = await build_checkpointer(settings)
    core_store = await build_core_store(settings)
    file_store = await build_uploaded_file_store(settings)
    return AgentRuntime(
        settings=settings,
        llm=EndlessChatModel([]),
        modules={"chat": ChatModule(), "writer": WriterModule()},
        tools=[],
        checkpointer=checkpointer,
        thread_index=core_store,
        plan_store=core_store,
        file_store=file_store,
    )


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
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    rt = await _build_runtime()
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
                "name": "GET /threads/{tid}/events（SSE 重放）",
                "method": "GET",
                "url": f"/v1/agents/chat/threads/{tid}/events",
                "stream": True,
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

        payload = {"tag": args.tag, "generated_at": time.time(), "results": results}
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
        report = header + rows
        Path(out_path).with_suffix(".md").write_text(report, encoding="utf-8")
        print(report)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
