"""热路径 profiling：invoke（SSE）/ continue / jump / DELETE thread。

在基准环境（sqlite 后端 + 无限脚本化 LLM）下用 cProfile 采集热点，
输出按 cumtime 排序的 top 函数。用法::

    python experiments/api_bench/profile_api.py [invoke|continue|jump|delete] [iters]
"""

from __future__ import annotations

import asyncio
import cProfile
import os
import pstats
import sys
from pathlib import Path

_BENCH_DIR = "D:/agent-base/.bench-profile-tmp"
os.makedirs(_BENCH_DIR, exist_ok=True)
os.environ["CHECKPOINTER_BACKEND"] = "sqlite"
os.environ["CHECKPOINTER_SQLITE_PATH"] = str(Path(_BENCH_DIR) / "profile.db")
os.environ["REDIS_ENABLED"] = "false"
os.environ["LOG_QUEUE_ENABLED"] = "false"
os.environ["SCHEDULER_ENABLED"] = "false"

sys.path.insert(0, "D:/agent-base/src")
sys.path.insert(0, "D:/agent-base/tests")

import httpx  # noqa: E402

from agent_base.entrypoints.server import create_app  # noqa: E402

sys.path.insert(0, "D:/agent-base/experiments/api_bench")
from bench_api import _build_runtime  # noqa: E402


async def _run_profile(target: str, iters: int) -> None:
    rt = await _build_runtime()
    app = create_app(runtime=rt)
    transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://bench", timeout=60.0) as client,
        app.router.lifespan_context(app),
    ):
        # 预置数据：主线程两轮对话。
        for turn in range(2):
            async with client.stream(
                "POST",
                "/v1/agents/chat/invoke",
                json={"message": f"预热 {turn}", "thread_id": "prof"},
            ) as resp:
                async for _ in resp.aiter_text():
                    pass

        async def do_invoke(i: int) -> None:
            async with client.stream(
                "POST",
                "/v1/agents/chat/invoke",
                json={"message": f"profile {i}", "thread_id": "prof"},
            ) as resp:
                async for _ in resp.aiter_text():
                    pass

        async def do_continue() -> None:
            async with client.stream("POST", "/v1/agents/chat/threads/prof/continue") as resp:
                async for _ in resp.aiter_text():
                    pass

        tree_resp = await client.get("/v1/agents/chat/threads/prof/tree")
        nodes = tree_resp.json()["nodes"]
        non_root = next((n["node_id"] for n in nodes if n.get("parent_id")), nodes[0]["node_id"])

        async def do_jump() -> None:
            await client.post("/v1/agents/chat/threads/prof/jump", json={"node_id": non_root})

        async def do_delete(i: int) -> None:
            await client.request("DELETE", f"/v1/agents/chat/threads/del{i:02d}")

        # 为 delete 目标准备线程。
        for i in range(iters):
            async with client.stream(
                "POST",
                "/v1/agents/chat/invoke",
                json={"message": "临时", "thread_id": f"del{i:02d}"},
            ) as resp:
                async for _ in resp.aiter_text():
                    pass

        fn = {
            "invoke": lambda i: do_invoke(i),
            "continue": lambda _i: do_continue(),
            "jump": lambda _i: do_jump(),
            "delete": lambda i: do_delete(i),
        }[target]

        # 预热。
        await fn(-1)

        profiler = cProfile.Profile()
        profiler.enable()
        for i in range(iters):
            await fn(i)
        profiler.disable()
        stats = pstats.Stats(profiler)
        order = sys.argv[3] if len(sys.argv) > 3 else "cumulative"
        print(f"===== target={target} iters={iters} order={order} =====")
        stats.sort_stats(order).print_stats(60)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "invoke"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    asyncio.run(_run_profile(target, iters))
