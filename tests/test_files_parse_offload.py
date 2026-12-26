"""perf B1 回归锁：文档解析必须经 ``asyncio.to_thread`` 移出事件循环。

证据（本机实测，perf B1 节）：pypdf 4.3 ms/页、60 页 257 ms。修复前
``upload_file``（async def）内联调用同步的 ``parse_document``——解析
期间事件循环被占住，**整个服务对所有请求无响应**（其他在途 SSE 流也
停住）。这是可用性缺陷而不只是快慢。

两把锁：

- 源码锁（无需运行）：调用点必须是 ``await asyncio.to_thread(...)``。
- 行为锁（确定性，不依赖真实解析耗时）：注入 0.3 s 慢解析替身，期间
  并发打 ``/health``，断言 50 ms 内返回——修复前 /health 会被占满
  300 ms（内联执行），必红。
"""

from __future__ import annotations

import asyncio
import inspect
import time

from httpx import ASGITransport, AsyncClient

from agent_base.core.config import Settings
from agent_base.entrypoints.server import create_app
from agent_base.tools.parsing import ParsedDocument


def test_upload_offloads_parse_to_thread() -> None:
    """源码锁：parse_document 的调用点必须经 asyncio.to_thread。"""
    from agent_base.entrypoints.server.routes import files as files_routes

    source = inspect.getsource(files_routes)
    assert "await asyncio.to_thread(parse_document" in source, (
        "上传端点内联调用同步的 parse_document：解析期间整个事件循环被占住"
    )


def _parsed(text: str) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        format="txt",
        pages=None,
        paragraphs=1,
        truncated=False,
    )


async def test_health_responds_during_slow_parse() -> None:
    """行为锁：慢解析（0.3 s 替身）期间 /health 在 50 ms 内返回。

    替身经 monkeypatch 挂到路由模块的 parse_document 名上（to_thread 的
    目标取的是该模块命名空间）。to_thread 把同步函数丢进工作线程——
    替身用 ``asyncio.sleep`` 让出、以线程名记录执行线程，行为语义与
    真实同步解析一致（上传请求整体仍在等待解析完成）。
    """
    import threading

    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime
    from agent_base.extensions.filestore import MemoryUploadedFileStore
    from agent_base.modules.chat.module import ChatModule
    from fakes import ScriptedChatModel

    runtime = AgentRuntime(
        settings=Settings(_env_file=None, llm_api_key="sk-test"),
        llm=ScriptedChatModel([]),
        modules={"chat": ChatModule()},
        checkpointer=InMemorySaver(),
        file_store=MemoryUploadedFileStore(),
    )
    app = create_app(runtime=runtime)

    loop_thread: list[str] = []

    def slow_parse(data: bytes, *, filename: str = "") -> ParsedDocument:
        loop_thread.append(threading.current_thread().name)
        time.sleep(0.3)  # 同步睡：真实模拟 CPU 解析占住工作线程
        return _parsed("慢替身的文本")

    from agent_base.entrypoints.server.routes import files as files_routes

    original = files_routes.parse_document
    files_routes.parse_document = slow_parse  # type: ignore[assignment]
    try:
        transport = ASGITransport(app=app)  # type: ignore[arg-type]
        async with (
            AsyncClient(transport=transport, base_url="http://t", timeout=10.0) as client,
            app.router.lifespan_context(app),
        ):
            upload = asyncio.create_task(
                client.post(
                    "/v1/agents/chat/files",
                    files={"file": ("slow.txt", b"x" * 64, "text/plain")},
                )
            )
            # 让上传请求先进来、解析替身开始睡。
            await asyncio.sleep(0.05)
            started = time.perf_counter()
            health = await client.get("/health")
            elapsed_ms = (time.perf_counter() - started) * 1000
            assert health.status_code == 200, health.text
            assert elapsed_ms < 50, (
                f"/health 在慢解析期间耗时 {elapsed_ms:.1f} ms（事件循环被占住）"
            )
            resp = await upload
            assert resp.status_code == 200, resp.text
        # 解析确实跑在工作线程上，不是事件循环线程（MainThread）。
        assert loop_thread and loop_thread[0] != "MainThread", loop_thread
    finally:
        files_routes.parse_document = original  # type: ignore[assignment]
