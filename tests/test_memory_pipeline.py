"""记忆形成管线（M6c）的测试：抽取/整合/画像/摘要 + 失败安全 + 端到端钩子。"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.storage import CoreMemoryStore, ThreadIndex
from agent_base.entrypoints.server import create_app
from agent_base.modules.chat.module import ChatModule
from agent_base_memory.pipeline import (
    MemoryPipeline,
    _parse_json_block,
    render_transcript,
)
from agent_base_memory.service import MemoryService
from agent_base_memory.store import MemoryMemoryStore, SessionSummary
from fakes import HashEmbedding, ScriptedChatModel


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _service(responses: list[AIMessage], **overrides: object) -> MemoryService:
    settings = _settings(**overrides)
    return MemoryService(
        store=MemoryMemoryStore(),
        embedder=HashEmbedding(),
        settings=settings,
        llm=ScriptedChatModel(responses),
    )


def _json_msg(payload: Any) -> AIMessage:
    return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def _rearm(service: MemoryService, responses: list[AIMessage]) -> None:
    """替换脚本模型并同步重建管线（pipeline 持有 llm 引用）。"""
    service._llm = ScriptedChatModel(responses)  # type: ignore[attr-defined]
    service.pipeline = MemoryPipeline(service._llm, service._settings, service)


def _split_pipeline(
    main_responses: list[AIMessage],
    fast_responses: list[AIMessage],
    **overrides: object,
) -> tuple[MemoryPipeline, ScriptedChatModel, ScriptedChatModel, MemoryService]:
    """构建双档管线：主力与快档各持一个可录制的脚本模型。"""
    settings = _settings(**overrides)
    main = ScriptedChatModel(main_responses)
    fast = ScriptedChatModel(fast_responses)
    service = MemoryService(
        store=MemoryMemoryStore(),
        embedder=HashEmbedding(),
        settings=settings,
        llm=main,
        fast_llm=fast,
    )
    pipeline = MemoryPipeline(main, settings, service, fast_llm=fast)
    return pipeline, main, fast, service


# ─────────────────────────── JSON 解析 ───────────────────────────


def test_parse_json_block_variants() -> None:
    assert _parse_json_block('[{"content": "a"}]') == [{"content": "a"}]
    assert _parse_json_block('```json\n{"op": "ADD"}\n```') == {"op": "ADD"}
    assert _parse_json_block('结果如下：\n{"op": "NONE"}\n以上。') == {"op": "NONE"}
    with pytest.raises(ValueError):
        _parse_json_block("完全不是 JSON 的回答")


class _FakeMsg:
    def __init__(self, mtype: str, content: str) -> None:
        self.type = mtype
        self.content = content


def test_render_transcript_and_truncation() -> None:
    messages: list[Any] = [
        _FakeMsg("human", "你好"),
        _FakeMsg("ai", "你好！"),
        _FakeMsg("tool", "搜索结果……"),
        _FakeMsg("human", "帮我记住：用户在开发记忆系统"),
        _FakeMsg("ai", "好的"),
    ]
    transcript = render_transcript(messages, max_chars=8000)
    assert "用户：你好" in transcript
    assert "助手：你好！" in transcript
    assert "工具[" in transcript
    assert "记忆系统" in transcript
    # 超限保尾部。
    short = render_transcript(messages, max_chars=20)
    assert short.startswith("……（前文截断）")
    assert "好的" in short  # 尾部保留


# ─────────────────────────── 抽取 ───────────────────────────


async def test_extract_candidates_parses_llm_output() -> None:
    service = _service(
        [
            AIMessage(
                content='```json\n[{"content": "用户在开发记忆系统", "kind": "semantic",'
                ' "salience": 0.9, "tags": ["项目"]},'
                ' {"content": "", "kind": "semantic"},'
                ' {"content": "非法 kind 的条目", "kind": "gossip"}]\n```'
            )
        ]
    )
    assert service.pipeline is not None
    candidates = await service.pipeline.extract_candidates("用户：我在开发记忆系统")
    # 空内容剔除、非法 kind 归一为 semantic。
    assert [c.content for c in candidates] == ["用户在开发记忆系统", "非法 kind 的条目"]
    assert candidates[0].salience == pytest.approx(0.9)
    assert candidates[1].kind == "semantic"


async def test_extract_failure_records_error_op() -> None:
    service = _service([])  # 队列为空 → 模型调用抛 RuntimeError
    assert service.pipeline is not None
    detail = await service.capture_turn(
        user_id="u", agent_id="chat", thread_id="chat:t", messages=[HumanMessage(content="hi")]
    )
    assert detail is not None and detail["candidates"] == 0
    ops = await service.store.list_ops()
    assert any(op.op == "extract" and op.status == "error" for op in ops)


# ─────────────────────────── 双档分派（T0.2） ───────────────────────────


def _extraction_json() -> AIMessage:
    return _json_msg([{"content": "用户在写小说", "kind": "semantic", "salience": 0.8}])


async def test_pipeline_routes_bulk_to_fast_and_decision_to_main() -> None:
    """split 档：抽取/画像/摘要打快档，整合裁决打主力——快档不被裁决消费。"""
    pipeline, main, fast, service = _split_pipeline(
        # main：仅整合裁决应答
        [_json_msg({"op": "ADD", "content": "用户在写小说"})],
        # fast：抽取 → 画像 → 摘要
        [
            _extraction_json(),
            _json_msg({"基本信息": [], "偏好": ["写小说"]}),
            AIMessage(content="本会话聊了写作。"),
        ],
    )
    candidates = await pipeline.extract_candidates("用户：我在写小说")
    assert [c.content for c in candidates] == ["用户在写小说"]
    assert main.received == []  # 抽取没碰主力
    assert len(fast.received) == 1

    op = await pipeline.consolidate(candidates[0], user_id="u", agent_id="chat", thread_id="chat:t")
    assert op == "ADD"
    assert len(main.received) == 1  # 裁决在主力
    assert len(fast.received) == 1  # 快档未被裁决消费

    assert await pipeline.merge_profile("u", ["用户在写小说"]) is True
    assert len(main.received) == 1
    assert len(fast.received) == 2

    assert await pipeline.update_summary("u", "chat", "chat:t", "用户：写小说") is True
    assert len(main.received) == 1
    assert len(fast.received) == 3
    _ = service  # service 参与检索装配，显式消费避免未用告警


async def test_pipeline_all_main_ignores_fast_side() -> None:
    """all_main 档：全部走主力（历史行为），快档一次都不被调用。"""
    pipeline, main, fast, _service = _split_pipeline(
        [_extraction_json()],
        [_json_msg([{"content": "不应被消费"}])],
        memory_pipeline_profile="all_main",
    )
    candidates = await pipeline.extract_candidates("用户：我在写小说")
    assert candidates
    assert len(main.received) == 1
    assert fast.received == []


async def test_pipeline_all_fast_sends_decision_to_fast() -> None:
    """all_fast 档（显式覆盖）：裁决也走快档。"""
    pipeline, main, fast, _service = _split_pipeline(
        [],  # main：一次都不应被调用
        [
            _extraction_json(),
            _json_msg({"op": "ADD", "content": "用户在写小说"}),
        ],
        memory_pipeline_profile="all_fast",
    )
    candidates = await pipeline.extract_candidates("用户：我在写小说")
    op = await pipeline.consolidate(candidates[0], user_id="u", agent_id="chat", thread_id="chat:t")
    assert op == "ADD"
    assert main.received == []
    assert len(fast.received) == 2


async def test_pipeline_fast_unconfigured_degrades_to_main() -> None:
    """fast_llm 未装配（LLM_FAST_* 未配置）时 split 行为等同 all_main。"""
    settings = _settings()
    main = ScriptedChatModel([_extraction_json()])
    service = MemoryService(
        store=MemoryMemoryStore(),
        embedder=HashEmbedding(),
        settings=settings,
        llm=main,
    )
    pipeline = MemoryPipeline(main, settings, service)  # fast_llm 缺省 None
    candidates = await pipeline.extract_candidates("用户：我在写小说")
    assert candidates
    assert len(main.received) == 1


async def test_build_memory_service_passes_fast_llm_through(tmp_path: Any) -> None:
    """组合根传入的 fast_llm 必须原样到达管线。"""
    from agent_base_memory.service import build_memory_service

    settings = _settings(
        checkpointer_backend="memory",
        memory_mysql_pool_size=1,
    )
    svc = await build_memory_service(
        settings, ScriptedChatModel([]), fast_llm=object(), store=MemoryMemoryStore()
    )
    assert svc is not None and svc.pipeline is not None
    assert svc.pipeline._fast_llm is not None
    await svc.aclose()


# ─────────────────────────── 整合 ───────────────────────────


async def test_consolidate_all_ops() -> None:
    service = _service([])
    # 先放一条既有记忆供 UPDATE/DELETE 引用。
    existing = await service.add_memory(
        user_id="u", agent_id="chat", content="用户住在北京", source_thread_id="chat:t"
    )
    cases: list[tuple[dict[str, Any], str, str | None]] = [
        ({"op": "ADD", "content": "用户在开发记忆系统"}, "ADD", None),
        (
            {"op": "UPDATE", "memory_id": existing.memory_id, "content": "用户住在上海"},
            "UPDATE",
            None,
        ),
        ({"op": "DELETE", "memory_id": existing.memory_id}, "DELETE", None),
        ({"op": "NONE"}, "NONE", None),
        ({"op": "UPDATE", "memory_id": "ghost-id", "content": "x"}, "NONE", None),
        ({"op": "DELETE", "memory_id": "ghost-id"}, "NONE", None),
        ({"op": "BOGUS"}, "NONE", None),
    ]
    for decision, expected, _ in cases:
        # 每次整合前把决策放进模型队列；既有记忆让 UPDATE/DELETE 命中。
        _rearm(service, [_json_msg(decision)])
        assert service.pipeline is not None
        from agent_base_memory.pipeline import Candidate

        op = await service.pipeline.consolidate(
            Candidate(content=decision.get("content", "用户在开发记忆系统"), kind="semantic"),
            user_id="u",
            agent_id="chat",
            thread_id="chat:t",
        )
        assert op == expected, f"{decision} -> {op}（期望 {expected}）"


async def test_consolidate_add_creates_memory_with_provenance() -> None:
    service = _service([_json_msg({"op": "ADD", "content": "用户在开发记忆系统"})])
    assert service.pipeline is not None
    from agent_base_memory.pipeline import Candidate

    await service.pipeline.consolidate(
        Candidate(content="用户在开发记忆系统", kind="semantic", salience=0.8, tags=["项目"]),
        user_id="u",
        agent_id="chat",
        thread_id="chat:t1",
    )
    records = await service.store.list_memories("u", agent_id="chat")
    assert len(records) == 1
    assert records[0].source_thread_id == "chat:t1"
    assert records[0].salience == pytest.approx(0.8)


# ─────────────────────── 画像与摘要 ───────────────────────


async def test_profile_merge_creates_and_updates() -> None:
    service = _service(
        [
            _json_msg({"偏好": ["深色主题"], "基本信息": ["用户是工程师"]}),
            _json_msg({"偏好": ["浅色主题"], "基本信息": ["用户是工程师", "住在杭州"]}),
        ]
    )
    assert service.pipeline is not None
    assert await service.pipeline.merge_profile("u", ["用户喜欢深色主题"]) is True
    profile = await service.get_profile("u")
    assert profile is not None and "深色主题" in json.dumps(profile, ensure_ascii=False)
    # 空事实不调用模型。
    assert await service.pipeline.merge_profile("u", []) is False
    await service.pipeline.merge_profile("u", ["用户搬到杭州了，现在喜欢浅色主题"])
    updated = await service.get_profile("u")
    assert updated is not None and "浅色主题" in json.dumps(updated, ensure_ascii=False)
    # 画像记录按确定性 id 存放，且不会被检索召回。
    from agent_base_memory.store import profile_memory_id

    assert await service.store.get_memory(profile_memory_id("u")) is not None
    hits = await service.search(user_id="u", agent_id="chat", query="深色主题")
    assert all(not item.record.memory_id.startswith("profile:") for item in hits)


async def test_update_summary_creates_and_merges() -> None:
    service = _service([AIMessage(content="用户在调试记忆系统，讨论了存储层设计。")])
    assert service.pipeline is not None
    assert (
        await service.pipeline.update_summary(
            "u", "chat", "chat:t", "用户：记忆系统怎么做？\n助手：先建存储层。"
        )
        is True
    )
    summary = await service.store.get_summary("u", "chat:t")
    assert summary is not None and "存储层" in summary.summary
    # 第二次更新（触发摘要阈值后的滚动合并）。
    _rearm(service, [AIMessage(content="更新后的摘要。")])
    assert service.pipeline is not None
    await service.pipeline.update_summary("u", "chat", "chat:t", "用户：继续摘要话题。")
    merged = await service.store.get_summary("u", "chat:t")
    assert merged is not None and merged.summary == "更新后的摘要。"
    assert isinstance(merged, SessionSummary)


# ─────────────────────── 编排与端到端钩子 ───────────────────────


async def test_capture_turn_full_flow() -> None:
    service = _service(
        [
            _json_msg(
                [
                    {"content": "用户在开发企业级记忆系统", "kind": "semantic", "salience": 0.8},
                ]
            ),
            _json_msg({"op": "ADD", "content": "用户在开发企业级记忆系统"}),
            _json_msg({"偏好": ["企业级工程实践"]}),
        ]
    )
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="我在开发企业级记忆系统"), AIMessage(content="好的")],
    )
    assert detail is not None
    assert detail["candidates"] == 1
    assert detail["profile_updated"] is True
    records = await service.store.list_memories("u", agent_id="chat")
    assert any(r.content == "用户在开发企业级记忆系统" for r in records)
    ops = {op.op for op in await service.store.list_ops()}
    assert {"extract", "consolidate", "profile"} <= ops


async def test_capture_turn_respects_switches() -> None:
    service = _service([], memory_capture_enabled=False, memory_summary_enabled=False)
    detail = await service.capture_turn(
        user_id="u", agent_id="chat", thread_id="chat:t", messages=[HumanMessage(content="hi")]
    )
    assert detail is not None and detail["candidates"] == 0
    assert await service.store.list_ops() == []


async def test_capture_turn_every_n_turns_gate() -> None:
    """``MEMORY_CAPTURE_EVERY_TURNS``>1 时按人类消息数倍数门控（M0 消费该配置）。"""
    service = _service([], memory_capture_every_turns=2)
    # 第 1 轮（1 条 human）：非倍数 → 跳过（返回 None，管线不跑、无审计）。
    detail = await service.capture_turn(
        user_id="u", agent_id="chat", thread_id="chat:t", messages=[HumanMessage(content="hi")]
    )
    assert detail is None
    assert await service.store.list_ops() == []
    # 第 2 轮（2 条 human）：倍数 → 管线运行（空脚本模型 → extract 失败也留审计）。
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="hi"), HumanMessage(content="hi again")],
    )
    assert detail is not None and detail["candidates"] == 0
    assert any(op.op == "extract" for op in await service.store.list_ops())


async def test_capture_turn_force_bypasses_every_n_gate() -> None:
    """``force=True`` 旁路每 N 轮门控（夜间批语义，与 capture_enabled 门控一致）。"""
    service = _service([], memory_capture_every_turns=2)
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="hi")],
        force=True,
    )
    assert detail is not None


def _runtime_with_memory(responses: list[AIMessage], **overrides: object) -> AgentRuntime:
    rt = AgentRuntime(
        settings=_settings(**overrides),
        llm=ScriptedChatModel(responses),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    rt.memory = MemoryService(
        store=MemoryMemoryStore(),
        embedder=HashEmbedding(),
        settings=rt.settings,
        llm=rt.llm,  # 与 chat 共用同一个脚本模型：第 1 条给对话，其后给管线
    )
    return rt


def test_invoke_triggers_background_capture() -> None:
    """SSE 对话轮正常完成后，后台形成管线应把事实写进记忆库。"""
    extract = json.dumps(
        [{"content": "用户正在测试记忆钩子", "kind": "semantic", "salience": 0.7}],
        ensure_ascii=False,
    )
    consolidate = json.dumps({"op": "ADD", "content": "用户正在测试记忆钩子"}, ensure_ascii=False)
    profile = json.dumps({"偏好": ["记忆系统测试协作"]}, ensure_ascii=False)
    responses = [
        AIMessage(content="好的，我了解了。"),  # chat 对话轮
        AIMessage(content=extract),  # 管线：抽取
        AIMessage(content=consolidate),  # 管线：整合
        AIMessage(content=profile),  # 管线：画像合并
    ]
    with TestClient(create_app(runtime=_runtime_with_memory(responses))) as client:
        frames = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "请记住：我正在测试记忆钩子"},
            headers={"X-User-Id": "hook-user"},
        )
        assert frames.status_code == 200
        assert "done" in frames.text
        # 后台任务轮询等待（最多 ~5s）：记忆与画像都出现才算管线跑完——
        # 画像合并排在整合之后，只等记忆出现就断言画像会撞上竞态。
        service = client.app.state.runtime.memory
        deadline = time.time() + 5.0
        found = False
        profile: Any = None
        while time.time() < deadline and not (found and profile is not None):
            records = asyncio.run(service.store.list_memories("hook-user", agent_id="chat"))
            found = any(r.content == "用户正在测试记忆钩子" for r in records)
            profile = asyncio.run(service.get_profile("hook-user"))
            if not (found and profile is not None):
                time.sleep(0.05)
        assert found, "后台记忆形成未生效"
        assert profile is not None


def test_invoke_without_pipeline_skips_capture() -> None:
    """管线缺席（无 LLM）时钩子返回 None，对话照常完成。"""
    rt = AgentRuntime(
        settings=_settings(),
        llm=ScriptedChatModel([AIMessage(content="ok")]),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    from agent_base_memory.store import MemoryMemoryStore

    rt.memory = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=rt.settings
    )
    with TestClient(create_app(runtime=rt)) as client:
        response = client.post("/v1/agents/chat/invoke", json={"message": "hi"})
    assert response.status_code == 200
    assert asyncio.run(rt.memory.store.list_ops()) == []


def test_invoke_injects_attachment_after_memory_blocks() -> None:
    """回归（目录 #14）：附件块落位在记忆块之后、human 之前。

    旧顺序 [attachment, frozen, recall, human] 会让 build_model_input 的
    贴尾回溯在 frozen 处停止——附件块被当历史注入副本剔除（模型根本看
    不到附件，≤50k 字符/文件的解析与注入成本全白花）。server 修复后的
    注入顺序必须是 [frozen, recall, attachment, human]：回溯自 human 收
    集 [attachment, recall] 连续段后停在 frozen，附件块保留、frozen 照
    常提升到输入头部。
    """
    from agent_base.entrypoints.server.routes.agents import ATTACHMENT_CONTEXT_PREFIX
    from agent_base.extensions.filestore import MemoryUploadedFileStore, UploadedFileInfo
    from agent_base_memory.store import MemoryBlock

    rt = _runtime_with_memory([AIMessage(content="好的，我看了附件。")])
    # 预置全局记忆块 → frozen 段非空（附件顺序才有 frozen 参照物）。
    asyncio.run(
        rt.memory.store.upsert_block(
            MemoryBlock(user_id="order-user", agent_id="chat", label="偏好", content="简洁回答")
        )
    )
    rt.file_store = MemoryUploadedFileStore()
    asyncio.run(
        rt.file_store.save(
            UploadedFileInfo(
                file_id="doc1",
                filename="note.txt",
                format="txt",
                extracted_text="附件正文全文",
                text_len=6,
                user_id="order-user",
            )
        )
    )
    with TestClient(create_app(runtime=rt)) as client:
        response = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "附件说了什么？", "attachments": ["doc1"]},
            headers={"X-User-Id": "order-user"},
        )
        assert response.status_code == 200
    # llm.received 含 chat 轮与后台管线调用——定位带附件 human 的那次。
    chat_call = next(
        call for call in rt.llm.received if any("附件说了什么" in str(m.content) for m in call)
    )
    contents = [str(m.content) for m in chat_call]
    attachment_idx = next(
        (i for i, c in enumerate(contents) if c.startswith(ATTACHMENT_CONTEXT_PREFIX)), None
    )
    frozen_idx = next(
        (i for i, c in enumerate(contents) if c.startswith("【长期记忆上下文·固定】")), None
    )
    # 附件块在输入里（旧顺序下它会被 frozen 停止点剔除——这条断言同时
    # 锁住"模型能看到附件"），且紧贴最后的 human 之前。
    assert attachment_idx is not None, "附件块没进模型输入（#14 复发）"
    assert attachment_idx == len(contents) - 2
    # 有 frozen 参照物时：frozen 在附件之前（旧顺序 attachment < frozen 直接失败）。
    if frozen_idx is not None:
        assert frozen_idx < attachment_idx


def test_tool_message_rendering_in_transcript() -> None:
    tool_msg = ToolMessage(content="工具结果", tool_call_id="x", name="web_search")
    transcript = render_transcript([tool_msg], max_chars=8000)
    assert "web_search" in transcript and "工具结果" in transcript


async def test_capture_transcript_window_configurable() -> None:
    """抽取窗口走配置：窗口外的更早消息不进转写（中段事实靠摘要承载）。"""
    from langchain_core.messages import HumanMessage

    service = _service([], memory_extraction_max_messages=2)
    seen: dict[str, str] = {}

    class RecordingPipeline:
        async def capture_turn(self, **kwargs: object) -> dict[str, object]:
            seen["transcript"] = kwargs.get("transcript", "")
            return {}

    service.pipeline = RecordingPipeline()  # type: ignore[assignment]
    messages = [
        HumanMessage(content="最早的问题"),
        HumanMessage(content="中间的问题"),
        HumanMessage(content="最新的问题"),
    ]
    await service.capture_turn(user_id="u", agent_id="chat", thread_id="chat:t", messages=messages)
    transcript = seen["transcript"]
    assert "最新的问题" in transcript
    assert "中间的问题" in transcript
    assert "最早的问题" not in transcript  # 窗口外被裁掉


# ─────────────────── 夜间批 force 旁路（T3.2） ───────────────────


async def test_capture_turn_force_bypasses_capture_enabled() -> None:
    """MEMORY_CAPTURE_ENABLED=false 时每轮路径跳过抽取；force=True 照常抽取。"""
    service = _service([], memory_capture_enabled=False)

    # 每轮路径（force 缺省 False）：管线在门控处跳过，无抽取发生。
    service.pipeline = MemoryPipeline(service._llm, service._settings, service)  # type: ignore[arg-type]
    detail = await service.pipeline.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        transcript="用户：记住我姓李",
        human_count=1,
    )
    assert detail is not None and detail["candidates"] == 0

    # 夜间批（force=True）：门控被旁路，抽取照常执行。
    _rearm(
        service,
        [
            _json_msg([{"content": "用户姓李", "kind": "semantic", "salience": 0.8}]),
            _json_msg({"op": "ADD", "content": "用户姓李"}),
        ],
    )
    assert service.pipeline is not None
    detail = await service.pipeline.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        transcript="用户：记住我姓李",
        human_count=1,
        force=True,
    )
    assert detail is not None and detail["candidates"] == 1
    memories = await service.list_memories(user_id="u")
    assert any("李" in m.content for m in memories)


async def test_nightly_capture_since_processes_active_threads() -> None:
    """capture_since：只处理 updated_at 在起点之后的线程，force 写入记忆。"""
    import importlib.util
    import time as _time
    from pathlib import Path as _Path

    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.bootstrap import AgentRuntime

    spec = importlib.util.spec_from_file_location(
        "memory_nightly_capture",
        _Path(__file__).resolve().parents[1] / "scripts" / "memory_nightly_capture.py",
    )
    assert spec is not None and spec.loader is not None
    nightly = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nightly)

    settings = Settings(_env_file=None, llm_api_key="sk-test", memory_capture_enabled=False)
    model = ScriptedChatModel(
        [
            AIMessage(content="收到"),  # 线程创建（graph.ainvoke）的应答
            _json_msg([{"content": "用户的项目代号是雨燕", "kind": "semantic", "salience": 0.9}]),
            _json_msg({"op": "ADD", "content": "用户的项目代号是雨燕"}),
        ]
    )
    store = MemoryMemoryStore()
    core_store = CoreMemoryStore()
    service = MemoryService(store=store, embedder=HashEmbedding(), settings=settings, llm=model)
    rt = AgentRuntime(
        settings=settings,
        llm=model,
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
        memory=service,
        thread_index=core_store,
    )
    # 造一个活跃线程：写索引 + checkpointer 状态（索引属于基座存储）。
    now = _time.time()
    await core_store.upsert_thread_index(
        ThreadIndex(thread_id="chat:t1", user_id="u1", module="chat", updated_at=now)
    )
    graph = rt.graph("chat")
    await graph.ainvoke(
        {"messages": [HumanMessage(content="记住：我的项目代号是雨燕")]},
        {"configurable": {"thread_id": "chat:t1"}},
    )

    # 起点 = 现在 → 线程已活跃但 dry-run 只列不调 LLM。
    calls_before = len(model.received)  # 线程创建已消耗的模型调用不计
    processed, skipped = await nightly.capture_since(
        rt, user_ids=["u1"], since_ts=now - 10, dry_run=True
    )
    assert processed == 1 and skipped == 0
    assert len(model.received) == calls_before  # dry-run 零新增 LLM

    # 正式处理（force 旁路 capture_enabled=false）→ 记忆落库。
    processed, _ = await nightly.capture_since(rt, user_ids=["u1"], since_ts=now - 10)
    assert processed == 1
    memories = await service.list_memories(user_id="u1")
    assert any("雨燕" in m.content for m in memories)

    # 更晚的起点 → 线程被跳过。
    processed, skipped = await nightly.capture_since(rt, user_ids=["u1"], since_ts=now + 10)
    assert processed == 0 and skipped == 1


# ─────────────────────── 后台增量化（目录 #74/#76/#77） ───────────────────────


async def test_consolidate_batch_single_call_for_multiple_candidates() -> None:
    """回归（目录 #74）：N 条候选合并为单次整合调用——prompt 骨架并一份，
    输出按候选序号数组解析。"""
    service = _service(
        [
            # 抽取：2 条候选
            _json_msg(
                [
                    {"content": "事实一", "kind": "semantic", "salience": 0.7},
                    {"content": "事实二", "kind": "semantic", "salience": 0.6},
                ]
            ),
            # 批量整合：单次调用，按序号裁决
            _json_msg(
                [
                    {"index": 0, "op": "ADD", "content": "事实一"},
                    {"index": 1, "op": "NONE"},
                ]
            ),
        ],
        # 关掉画像合并隔离断言（画像合并是独立的一次调用，与本条无关）。
        memory_profile_enabled=False,
    )
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="事实一和事实二")],
    )
    assert detail is not None and detail["candidates"] == 2
    assert service.pipeline is not None
    # 旧实现逐候选：extract + 2 次 consolidate = 3 次；批量化后 = 2 次。
    assert len(service.pipeline._llm.received) == 2
    assert set(detail["ops"].values()) == {"ADD", "NONE"}
    records = await service.store.list_memories("u", agent_id="chat")
    assert any(r.content == "事实一" for r in records)
    assert not any(r.content == "事实二" for r in records), "NONE 候选不应落库"


async def test_consolidate_batch_falls_back_on_unparseable_output() -> None:
    """回归（目录 #74 保底）：批量输出解析失败 → 回退逐候选路径，绝不丢候选。"""
    service = _service(
        [
            _json_msg(
                [
                    {"content": "候选一", "kind": "semantic", "salience": 0.7},
                    {"content": "候选二", "kind": "semantic", "salience": 0.6},
                ]
            ),
            AIMessage(content="完全不是 JSON 的输出"),
            # 回退路径：逐候选各自一次调用
            _json_msg({"op": "ADD", "content": "候选一"}),
            _json_msg({"op": "NONE"}),
        ]
    )
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="两条候选")],
    )
    assert detail is not None
    assert set(detail["ops"].values()) == {"ADD", "NONE"}
    records = await service.store.list_memories("u", agent_id="chat")
    assert any(r.content == "候选一" for r in records)


async def test_update_summary_slices_by_covered_count() -> None:
    """回归（目录 #76）：摘要转写按 prior 的 covered_message_count 切到
    新增段——不再每轮全量重算；covered 差值写回。"""
    from agent_base_memory.store import NodeSummary

    service = _service(
        [AIMessage(content="合并增量后的新摘要。")],
        memory_summary_trigger_messages=1,
        memory_summary_min_new_messages=1,
    )
    await service.store.upsert_node_summary(
        NodeSummary(
            user_id="u",
            node_id="n1",
            agent_id="chat",
            summary="旧摘要",
            covered_message_count=2,
        )
    )
    messages = [
        HumanMessage(content="旧问题甲"),
        AIMessage(content="旧回答甲"),
        HumanMessage(content="旧问题乙"),
        AIMessage(content="旧回答乙"),
        HumanMessage(content="新增段的问题XYZ"),
        AIMessage(content="新增段的回答XYZ"),
    ]
    assert service.pipeline is not None
    updated = await service.pipeline.update_summary(
        "u",
        "chat",
        "chat:t",
        "（占位：messages 在位时全量转写被切片替换）",
        summary_node="n2",
        prior_summary_nodes=["n1"],
        covered_message_count=6,
        messages=messages,
    )
    assert updated is True
    prompt = str(service.pipeline._llm.received[-1][0].content)
    assert "新增段的问题XYZ" in prompt, "增量切片未生效（全量转写仍被发送）"
    assert "旧问题甲" not in prompt, "已覆盖段仍被重发（#76 复发）"
    assert "旧摘要" in prompt, "prior 缺失"
    stored = await service.store.get_node_summary("u", "n2")
    assert stored is not None and stored.covered_message_count == 6, "covered 差值未写回"


async def test_update_summary_gate_skips_when_few_new_messages() -> None:
    """回归（目录 #77）：未覆盖消息数 < 门槛时跳过摘要更新——这是避免
    重复计算的门槛（非对话轮次上限），零 LLM 调用。"""
    from agent_base_memory.store import NodeSummary

    service = _service([])  # 默认门槛 4
    await service.store.upsert_node_summary(
        NodeSummary(
            user_id="u",
            node_id="n1",
            agent_id="chat",
            summary="旧摘要",
            covered_message_count=4,
        )
    )
    messages = [
        HumanMessage(content="旧问题甲"),
        AIMessage(content="旧回答甲"),
        HumanMessage(content="旧问题乙"),
        AIMessage(content="旧回答乙"),
        HumanMessage(content="只有一条新增"),
    ]
    assert service.pipeline is not None
    updated = await service.pipeline.update_summary(
        "u",
        "chat",
        "chat:t",
        "（全量转写占位）",
        summary_node="n2",
        prior_summary_nodes=["n1"],
        messages=messages,
    )
    assert updated is False
    assert service.pipeline._llm.received == [], "门槛未生效（仍调用 LLM）"
