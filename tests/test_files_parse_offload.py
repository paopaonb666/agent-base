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
    """行为锁（确定性）：解析阻塞在工作线程时 /health 仍能完成。

    替身不睡墙钟：它等 ``health_served`` 事件（由测试在 /health 返回后
    置位）才返回。修复前解析内联占住事件循环——解析等不到 /health 返回
    （3 s 超时后返回 False），断言捕获；不依赖 50 ms 阈值与机器快慢。
    替身经 monkeypatch 挂到路由模块的 parse_document 名上（to_thread 的
    目标取的是该模块命名空间）。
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
    parse_started = threading.Event()
    health_served = threading.Event()
    parse_saw_health: list[bool] = []

    def slow_parse(data: bytes, *, filename: str = "") -> ParsedDocument:
        loop_thread.append(threading.current_thread().name)
        parse_started.set()
        # 等 /health 先返回再结束解析：若解析占住事件循环，这里等不到。
        parse_saw_health.append(health_served.wait(timeout=3.0))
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
            for _ in range(200):
                if parse_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert parse_started.is_set(), "解析没有开始"
            health = await asyncio.wait_for(client.get("/health"), timeout=2.0)
            assert health.status_code == 200, health.text
            health_served.set()
            resp = await upload
            assert resp.status_code == 200, resp.text
        # 解析确实跑在工作线程上，不是事件循环线程（MainThread）。
        assert loop_thread and loop_thread[0] != "MainThread", loop_thread
        # 解析期间 /health 先于解析完成（事件循环没被占住）。
        assert parse_saw_health == [True], "解析期间 /health 未返回（事件循环被占住）"
    finally:
        files_routes.parse_document = original  # type: ignore[assignment]
