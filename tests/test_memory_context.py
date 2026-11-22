"""上下文组装与短期压缩（M6d）的测试：注入块组装 + 模型输入修剪。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_base.core.context import MEMORY_CONTEXT_FROZEN_PREFIX, MEMORY_SUMMARY_PREFIX
from agent_base_memory.context import (
    ATTACHMENT_CONTEXT_PREFIX,
    MEMORY_CONTEXT_PREFIX,
    build_model_input,
    compose_context,
    compose_frozen_context,
    compose_recall_context,
    compose_summary_context,
    estimate_tokens,
    is_injected_system,
    render_profile,
)
from agent_base_memory.retrieval import ScoredMemory
from agent_base_memory.service import MemoryService
from agent_base_memory.store import MemoryBlock, MemoryMemoryStore, MemoryRecord, NodeSummary
from fakes import HashEmbedding, ScriptedChatModel

# ─────────────────────────── 估算与判定 ───────────────────────────


def test_estimate_tokens_cjk_aware() -> None:
    # 中文按 0.6 token/字；全角"！"属 CJK 区段（账本 C2 修复，2026-11-22：
    # 原断言按实现反推把全角标点钉在 0.25，与"宁大勿小"矛盾）。
    assert estimate_tokens("四个汉字！") == int(5 * 0.6)
    # ASCII 约 4 字符/token。
    assert estimate_tokens("abcdefgh") == int(8 * 0.25)
    assert estimate_tokens("") == 0


def test_is_injected_system_recognition() -> None:
    assert is_injected_system(SystemMessage(content=MEMORY_CONTEXT_PREFIX + "……"))
    assert is_injected_system(SystemMessage(content=ATTACHMENT_CONTEXT_PREFIX + "，供参考：\n\nx"))
    assert not is_injected_system(SystemMessage(content="普通系统提示"))
    assert not is_injected_system(HumanMessage(content=MEMORY_CONTEXT_PREFIX))
    # 列表型 content 取 text 段。
    assert is_injected_system(
        SystemMessage(content=[{"type": "text", "text": MEMORY_CONTEXT_PREFIX + "x"}])
    )


# ─────────────────────────── 注入块组装 ───────────────────────────


def _scored(content: str, score: float) -> ScoredMemory:
    return ScoredMemory(
        record=MemoryRecord(
            memory_id=f"m-{content[:6]}",
            user_id="u",
            agent_id="chat",
            kind="semantic",
            content=content,
        ),
        score=score,
    )


def test_compose_context_sections_and_budget() -> None:
    blocks = [MemoryBlock(user_id="u", agent_id="chat", label="persona", content="务实的工程师")]
    recalled = [_scored("用户喜欢深色主题", 0.9), _scored("用户用 Python", 0.5)]
    text = compose_context(
        profile={"偏好": ["简洁回答"]},
        blocks=blocks,
        summary="此前讨论了存储层设计",
        recalled=recalled,
        max_chars=8000,
    )
    assert text is not None
    assert text.startswith(MEMORY_CONTEXT_PREFIX)
    assert "## 用户画像" in text and "简洁回答" in text
    assert "[persona] 务实的工程师" in text
    assert "## 会话摘要" in text and "存储层" in text
    assert "## 相关记忆" in text and "深色主题" in text

    # 预算超限：得分低的记忆先被丢弃，高分与画像保留。
    many = recalled + [_scored(f"填充记忆{i}" * 5, 0.4 - i * 0.05) for i in range(8)]
    tight = compose_context(
        profile={"偏好": ["简洁回答"]},
        blocks=blocks,
        summary=None,
        recalled=many,
        max_chars=350,
    )
    assert tight is not None
    assert "深色主题" in tight  # 最高分保留
    assert "填充记忆7" not in tight  # 最低分被丢弃
    assert "简洁回答" in tight  # 画像最后动

    # 全空 → None。
    empty = compose_context(profile=None, blocks=[], summary=None, recalled=[], max_chars=100)
    assert empty is None


def test_render_profile_shapes() -> None:
    text = render_profile(
        {"偏好": ["深色主题", "简洁"], "工作背景": {"公司": "Acme"}, "备注": "单行"}
    )
    assert "- 偏好：深色主题；简洁" in text
    assert "- 工作背景：公司：Acme" in text
    assert "- 备注：单行" in text


# ─────────────────────────── 模型输入修剪 ───────────────────────────


def _inj(text: str = "旧注入") -> SystemMessage:
    return SystemMessage(content=MEMORY_CONTEXT_PREFIX + text)


def test_build_model_input_dedupes_injected_systems() -> None:
    messages = [
        _inj("第一轮注入"),
        HumanMessage(content="问题一"),
        AIMessage(content="回答一"),
        SystemMessage(content=ATTACHMENT_CONTEXT_PREFIX + "，供参考：\n\n附件全文……"),
        HumanMessage(content="问题二"),
        AIMessage(content="回答二"),
        _inj("本轮注入"),  # 注入块在最前（server insert(0) 的时序效果）
        HumanMessage(content="问题三"),
    ]
    model_input = build_model_input(messages, max_tokens=100_000)
    injected = [m for m in model_input if is_injected_system(m)]
    assert len(injected) == 1
    assert injected[0].content.endswith("本轮注入")
    # 非注入消息一个不少。
    assert len(model_input) == len(messages) - 2
    # 预算充足时保持原顺序：唯一的注入块留在它原来的位置（回答二之后）。
    assert model_input.index(injected[0]) > model_input.index(
        next(m for m in model_input if getattr(m, "content", "") == "回答二")
    )


def test_build_model_input_trims_tail_with_budget() -> None:
    messages: list[Any] = [HumanMessage(content="旧" * 200), AIMessage(content="答" * 200)]
    for i in range(5):
        messages.extend([HumanMessage(content=f"近{i}" * 50), AIMessage(content=f"回{i}" * 50)])
    trimmed = build_model_input(messages, max_tokens=600)
    assert len(trimmed) < len(messages)
    assert trimmed[-1] == messages[-1]  # 尾部保留
    # 被剪掉的是最早的消息。
    assert messages[0] not in trimmed
    # 全量预算下原样返回。
    assert build_model_input(messages, max_tokens=10**9) == messages


def test_build_model_input_keeps_both_injections_on_attachment_turn() -> None:
    """回归（UI 实测缺陷 F1）：附件轮同时注入记忆块与附件全文，两者都必须保留。"""
    messages = [
        _inj("第一轮的旧注入"),  # 历史里的旧注入 → 应被剔除
        HumanMessage(content="旧问题"),
        AIMessage(content="旧回答"),
        SystemMessage(content=MEMORY_CONTEXT_PREFIX + "本轮记忆块"),
        SystemMessage(content=ATTACHMENT_CONTEXT_PREFIX + "，供回答时参考：\n\n附件全文"),
        HumanMessage(content="附件说了什么？"),
    ]
    model_input = build_model_input(messages, max_tokens=100_000)
    injected = [m for m in model_input if is_injected_system(m)]
    assert len(injected) == 2
    kinds = {str(m.content)[:12] for m in injected}
    assert any(k.startswith(MEMORY_CONTEXT_PREFIX) for k in kinds), "记忆块被丢弃"
    assert any(k.startswith(ATTACHMENT_CONTEXT_PREFIX) for k in kinds), "附件块被丢弃"


def test_build_model_input_keeps_attachment_behind_frozen_in_production_order() -> None:
    """回归（目录 #14）：生产注入顺序下附件块必须进模型输入。

    server 修复后的真实注入顺序是 [frozen, recall, attachment, human]
    （附件块在记忆块之后、human 之前插入）。贴尾回溯自 human 收集
    [attachment, recall] 连续段后停在 frozen——历史轮的冻结副本仍被
    剔除，但本轮的附件块绝不能像旧顺序 [attachment, frozen, …] 那样被
    frozen 停止点遮挡丢弃（模型根本看不到附件，解析白花）。旧回归用例
    [recall, attachment, human] 连续贴尾不撞 frozen，覆盖不到本缺陷。
    """
    messages = [
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "上一轮冻结快照"),
        HumanMessage(content="旧问题"),
        AIMessage(content="旧回答"),
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "本轮冻结快照"),
        SystemMessage(content=MEMORY_CONTEXT_PREFIX + "本轮召回块"),
        SystemMessage(content=ATTACHMENT_CONTEXT_PREFIX + "，供回答时参考：\n\n附件全文"),
        HumanMessage(content="附件说了什么？"),
    ]
    model_input = build_model_input(messages, max_tokens=100_000)
    # frozen 提升到输入头部，且只保留本轮快照（历史副本剔除）。
    assert model_input[0].content.startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert "本轮冻结快照" in model_input[0].content
    assert not any("上一轮冻结快照" in str(m.content) for m in model_input)
    # 附件块与召回块都进输入（修复前附件块被 frozen 停止点整体剔除）。
    tail_injections = [
        m
        for m in model_input
        if is_injected_system(m) and not str(m.content).startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    ]
    kinds = [str(m.content)[:12] for m in tail_injections]
    assert sum(k.startswith(ATTACHMENT_CONTEXT_PREFIX) for k in kinds) == 1, "附件块被丢弃"
    assert sum(k.startswith(MEMORY_CONTEXT_PREFIX) for k in kinds) == 1, "召回块被丢弃"
    # human 保持在输入尾部。
    assert model_input[-1].content == "附件说了什么？"


def test_build_model_input_never_splits_tool_pairs() -> None:
    ai_with_tools = AIMessage(
        content="", tool_calls=[{"name": "web_search", "args": {"q": "x"}, "id": "c1"}]
    )
    tool_msg = ToolMessage(content="搜索结果", tool_call_id="c1", name="web_search")
    messages: list[Any] = [HumanMessage(content="早" * 300), AIMessage(content="答" * 300)]
    messages.extend(
        [HumanMessage(content="查一下"), ai_with_tools, tool_msg, AIMessage(content="结论")]
    )
    trimmed = build_model_input(messages, max_tokens=200)
    # 修剪后第一条不能是 ToolMessage（否则与它的 AIMessage 拆散）。
    assert getattr(trimmed[0], "type", "") != "tool"
    if ai_with_tools in trimmed:
        assert tool_msg in trimmed


def test_build_model_input_aligns_cut_to_turn_boundary() -> None:
    """回归（目录 #18）：修剪边界对齐到用户轮起点。

    贪心切点落在轮中间时（kept 以 AI 开头——"有答无问"的断层），对齐
    把 kept 起点推进到下一条真实 human：整轮保留或整轮丢弃，历史体从
    轮边界起逐字节稳定。
    """
    messages: list[Any] = [
        HumanMessage(content="轮一" * 120),
        AIMessage(content="答一" * 120),
        HumanMessage(content="轮二" * 120),
        AIMessage(content="答二" * 120),
        HumanMessage(content="轮三问题"),
        AIMessage(content="轮三结论"),
    ]
    # 预算卡在"装得下轮三 + 答二、装不下轮二"的位置：贪心切点落在
    # 答二之后/轮二之前的不稳定位置，对齐后 kept 必须从"轮二问题"开始
    # ——轮二作为整轮保留，轮一整轮丢弃。
    trimmed = build_model_input(messages, max_tokens=420)
    assert trimmed[0].content == "轮二" * 120
    assert trimmed[-1].content == "轮三结论"
    assert all(m.content != "答一" * 120 for m in trimmed)


def test_build_model_input_cut_stable_within_budget_headroom() -> None:
    """回归（目录 #18）：预算内新增消息不移动切点（滞回）。

    爆预算后的轮对齐给出整轮粒度的余量——下一轮的新消息装进余量时，
    kept 起点逐字节不动（供应商前缀缓存从头部持续命中）；只有整轮
    装不下才前移一次。
    """
    messages: list[Any] = [
        HumanMessage(content="轮一" * 120),
        AIMessage(content="答一" * 120),
        HumanMessage(content="轮二" * 120),
        AIMessage(content="答二" * 120),
        HumanMessage(content="轮三问题"),
        AIMessage(content="轮三结论"),
    ]
    first = build_model_input(messages, max_tokens=420)
    # 轮内新增一条短消息（同一轮的后续输出）。
    messages.append(AIMessage(content="补充说明"))
    second = build_model_input(messages, max_tokens=420)
    assert second[0].content == first[0].content == "轮二" * 120


def test_build_model_input_alignment_never_drops_current_injections() -> None:
    """回归（目录 #18 + F1）：轮对齐不得越过本轮贴尾注入区。

    injection_floor（注入区最小下标）是切点的天花板——本轮的召回块/
    附件块随 human 保留，历史注入副本仍被剔除。
    """
    messages: list[Any] = [
        HumanMessage(content="轮一" * 120),
        AIMessage(content="答一" * 120),
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "本轮冻结快照"),
        SystemMessage(content=MEMORY_CONTEXT_PREFIX + "本轮召回块"),
        SystemMessage(content=ATTACHMENT_CONTEXT_PREFIX + "，供回答时参考：\n\n附件全文"),
        HumanMessage(content="附件说了什么？"),
    ]
    trimmed = build_model_input(messages, max_tokens=300)
    contents = [str(m.content) for m in trimmed]
    assert any(c.startswith(MEMORY_CONTEXT_PREFIX) for c in contents), "召回块被对齐丢弃"
    assert any(c.startswith(ATTACHMENT_CONTEXT_PREFIX) for c in contents), "附件块被对齐丢弃"
    assert trimmed[0].content.startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert contents[-1] == "附件说了什么？"


def test_build_model_input_single_oversized_message_kept() -> None:
    big = HumanMessage(content="巨" * 50_000)
    assert build_model_input([big], max_tokens=10) == [big]


def test_build_model_input_folds_old_tool_results() -> None:
    """回归（目录 #32）：超出最近 2 个工具轮的 ToolMessage 折叠为占位。

    同一任务内每次往返重发全部历史工具结果（web_fetch 20k 正文级）是
    工具重会话的最大单项。折叠规则：按轮计（同一轮多工具结果要么全
    保留要么全折叠）；占位是新副本（tool_call_id 保留、配对完整）；
    原对象不动（checkpointer 只读路径）。
    """

    def _round(call_id: str, result: str) -> list[Any]:
        return [
            AIMessage(
                content="",
                tool_calls=[{"name": "web_search", "args": {"q": call_id}, "id": call_id}],
            ),
            ToolMessage(content=result, tool_call_id=call_id, name="web_search"),
        ]

    rounds = [_round(f"c{i}", f"第{i}轮结果" + "细" * 50) for i in range(4)]
    messages: list[Any] = [
        HumanMessage(content="任务"),
        *rounds[0],
        *rounds[1],
        *rounds[2],
        *rounds[3],
    ]
    trimmed = build_model_input(messages, max_tokens=10**9)
    tools = [m for m in trimmed if getattr(m, "type", "") == "tool"]
    assert len(tools) == 4
    # 最近 2 轮（c2/c3）保持原样；更早的 c0/c1 折叠为占位。
    by_id = {m.tool_call_id: m for m in tools}
    assert by_id["c2"].content.startswith("第2轮结果"), "最近轮被误折叠"
    assert by_id["c3"].content.startswith("第3轮结果"), "最近轮被误折叠"
    assert by_id["c0"].content == f"[工具结果已省略，共 {len('第0轮结果' + '细' * 50)} 字符]"
    assert by_id["c1"].content.startswith("[工具结果已省略")
    # 配对完整性：tool_call_id 全部保留。
    assert {m.tool_call_id for m in tools} == {"c0", "c1", "c2", "c3"}
    # 原对象不动。
    assert rounds[0][1].content.startswith("第0轮结果")
    # 少于 K 轮时零折叠（无副本、逐对象相同）。
    small = [HumanMessage(content="任务"), *rounds[0], *rounds[1]]
    assert build_model_input(small, max_tokens=10**9) == small


def test_build_model_input_boundary_inside_last_tool_run_extends_back() -> None:
    """回归（线程 17e25e3b 实测）：预算在最后一轮工具结果内爆掉、cut 落在
    最后一条消息上时，旧实现 kept 只剩一条孤儿 ToolMessage——`len(kept)>1`
    的 pop 守卫恰在此刻放行，上游以 "tool must follow tool_calls" 400 拒绝。
    修复后向后扩界：配对的 AIMessage(tool_calls) 连同工具结果整轮纳入。"""
    calls_p1 = [
        {"name": "web_search", "args": {"q": "a"}, "id": "c10"},
        {"name": "web_search", "args": {"q": "b"}, "id": "c11"},
    ]
    calls_p2 = [
        {"name": "web_search", "args": {"q": "c"}, "id": "c20"},
        {"name": "web_search", "args": {"q": "d"}, "id": "c21"},
    ]
    messages: list[Any] = [
        SystemMessage(content="【长期记忆上下文·固定】画像" + "固" * 200),
        SystemMessage(content="【长期记忆上下文】召回" + "忆" * 200),
        HumanMessage(content="挖掘任务"),
        AIMessage(content="", tool_calls=calls_p1),
        ToolMessage(content="果" * 6000, tool_call_id="c10", name="web_search"),
        ToolMessage(content="果" * 6000, tool_call_id="c11", name="web_search"),
        AIMessage(content="", tool_calls=calls_p2),
        ToolMessage(content="果" * 6000, tool_call_id="c20", name="web_search"),
        ToolMessage(content="果" * 6000, tool_call_id="c21", name="web_search"),
    ]
    # 预算刻意选在"最后一轮两条工具结果之和"与"单条"之间：cut 恰落在
    # 最后一条消息（旧实现在这里产出孤儿 tool）。
    trimmed = build_model_input(messages, max_tokens=7000)
    # 上游不变量：起点不是 ToolMessage；带 tool_calls 的 AI 消息的结果
    # 必须全部在场；tool 消息必须能向前配到未答复的 tool_call。
    assert getattr(trimmed[0], "type", "") != "tool"
    open_calls: set[str] = set()
    for m in trimmed:
        if getattr(m, "type", "") == "ai":
            assert not open_calls, "上一条 AI(tool_calls) 的结果被裁掉"
            open_calls = {tc["id"] for tc in getattr(m, "tool_calls", None) or []}
        elif getattr(m, "type", "") == "tool":
            assert m.tool_call_id in open_calls, "孤儿 tool 消息"
            open_calls.discard(m.tool_call_id)
        else:
            assert not open_calls, "上一条 AI(tool_calls) 的结果被裁掉"
    assert not open_calls
    # 最后一轮整轮保留（预算让位于配对完整性，最多多保留一个工具轮）。
    types = [getattr(m, "type", "") for m in trimmed]
    assert types[-3:] == ["ai", "tool", "tool"]


# ─────────────────────── service 组装 + 图集成 ───────────────────────


async def test_service_compose_context_end_to_end() -> None:
    """冻结段（画像/记忆块/摘要）与召回段分离：各自只含自己的内容。"""
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    await service.add_memory(user_id="alice", agent_id="chat", content="用户喜欢深色主题")
    await service.save_profile("alice", {"偏好": ["简洁回答"]})
    await service.store.upsert_block(
        MemoryBlock(user_id="alice", agent_id="chat", label="human", content="在开发记忆系统")
    )
    frozen = await service.compose_context(
        user_id="alice",
        agent_id="chat",
        thread_id="chat:t1",
    )
    recall = await service.recall_context(user_id="alice", query="我该用什么主题？")
    assert frozen is not None and recall is not None
    # 冻结段：画像 + 记忆块；不含逐轮召回。
    assert "简洁回答" in frozen and "记忆系统" in frozen
    assert frozen.startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert "深色主题" not in frozen
    # 召回段：查询相关记忆，不含画像。
    assert "深色主题" in recall and "简洁回答" not in recall
    await service.aclose()


async def test_service_compose_context_recall_is_user_level() -> None:
    """注入召回为用户级：chat 写入的记忆在 supervisor 线程的注入块可见。"""
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    await service.add_memory(user_id="alice", agent_id="chat", content="用户的项目代号是雨燕")
    block = await service.recall_context(user_id="alice", query="项目代号")
    assert block is not None and "雨燕" in block
    await service.aclose()


def _settings(**overrides: object):
    from agent_base.core.config import Settings

    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


async def test_chat_graph_trims_model_input() -> None:
    """chat 图的 call_model 把超预算的旧历史剪出模型输入。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_base.core.contracts import ModuleContext
    from agent_base.modules.chat.module import ChatModule

    llm = ScriptedChatModel([AIMessage(content="ok")])
    ctx = ModuleContext(
        settings=_settings(memory_context_max_tokens=300),
        llm=llm,
        checkpointer=InMemorySaver(),
        tools=[],
    )
    graph = ChatModule().build_graph(ctx)
    messages: list[Any] = []
    for i in range(12):
        messages.extend(
            [HumanMessage(content=f"历史问题{i}" + "很长" * 60), AIMessage(content="历史回答" * 60)]
        )
    await graph.ainvoke({"messages": messages}, {"configurable": {"thread_id": "chat:trim-test"}})
    assert llm.received, "模型未被调用"
    seen = llm.received[0]
    assert len(seen) < len(messages)
    # 最新一轮（问题 11 与它的回答）保留在尾部。
    assert seen[-1].content == "历史回答" * 60
    assert seen[-2].content.startswith("历史问题11")


# ─────────────────── 冻结/召回分离与快照（T2.1 成本治理） ───────────────────


def test_compose_frozen_and_recall_split() -> None:
    """冻结段=画像+记忆块（摘要已挪出，目录 #19）；召回段=相关记忆——互不混入。"""
    frozen = compose_frozen_context(
        profile={"偏好": ["简洁回答"]},
        blocks=[MemoryBlock(user_id="u", agent_id="chat", label="human", content="在写小说")],
        max_chars=10_000,
    )
    assert frozen is not None
    assert frozen.startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert "简洁回答" in frozen and "写小说" in frozen
    assert "写作进度" not in frozen  # 摘要不再进冻结段
    assert "混不进来" not in frozen

    recall = compose_recall_context(recalled=[_scored("查询相关的记忆", 0.9)], max_chars=10_000)
    assert recall is not None
    assert recall.startswith(MEMORY_CONTEXT_PREFIX)
    assert "查询相关" in recall
    assert "简洁回答" not in recall

    # 会话摘要贴尾块（目录 #19）：独立前缀（非冻结注入段），空摘要不注入。
    summary = compose_summary_context(summary="聊过写作进度", max_chars=10_000)
    assert summary is not None
    assert summary.startswith(MEMORY_SUMMARY_PREFIX)
    assert "写作进度" in summary
    assert "简洁回答" not in summary
    assert compose_summary_context(summary=None, max_chars=10_000) is None
    assert compose_summary_context(summary="  ", max_chars=10_000) is None

    # 空内容语义与 compose_context 一致：None = 本轮不注入。
    assert compose_frozen_context(profile=None, blocks=[], max_chars=100) is None
    assert compose_recall_context(recalled=[], max_chars=100) is None


async def test_service_snapshot_frozen_within_thread() -> None:
    """同线程第二次 compose 逐字节相同——即使画像/记忆块中途已变。"""
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    await service.save_profile("alice", {"偏好": ["旧偏好"]})
    first = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t1")
    assert first is not None
    # 中途变更：数据层照常更新。
    await service.save_profile("alice", {"偏好": ["新偏好"]})
    await service.store.upsert_block(
        MemoryBlock(user_id="alice", agent_id="chat", label="human", content="中途改的块")
    )
    second = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t1")
    assert second == first
    assert "旧偏好" in second and "新偏好" not in second and "中途改的块" not in second
    # 新线程不共享快照：反映最新数据。
    fresh = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t2")
    assert fresh is not None and "新偏好" in fresh and "中途改的块" in fresh
    await service.aclose()


async def test_service_summary_context_tail_block_and_frozen_stability() -> None:
    """回归（目录 #19）：会话摘要是独立贴尾块，frozen 不随摘要推进重建。

    旧实现把摘要冻进 frozen 且快照键含命中的摘要节点——每 ~12 条消息
    摘要推进一次新节点，头部缓存整段重建。现在：frozen（画像/记忆块）
    的字节在摘要推进前后逐字节相同；摘要走 ``summary_context`` 的独立
    块（先近后远找祖先，未命中回退线程口径）。
    """
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    await service.save_profile("alice", {"偏好": ["简洁回答"]})
    # 树口径：祖先节点已带摘要。
    await service.store.upsert_node_summary(
        NodeSummary(
            user_id="alice", node_id="node-parent", agent_id="chat", summary="此前聊过写作进度"
        )
    )
    frozen_before = await service.compose_context(
        user_id="alice", agent_id="chat", thread_id="chat:t1"
    )
    summary_block = await service.summary_context(
        user_id="alice",
        agent_id="chat",
        thread_id="chat:t1",
        summary_nodes=["node-child", "node-parent"],
    )
    assert frozen_before is not None and summary_block is not None
    assert frozen_before.startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert "简洁回答" in frozen_before
    assert "写作进度" not in frozen_before, "摘要仍混在冻结段里（#19 复发）"
    assert summary_block.startswith(MEMORY_SUMMARY_PREFIX)
    assert "写作进度" in summary_block

    # 摘要推进（新节点落库）后：frozen 字节不变，贴尾块随最近祖先更新。
    await service.store.upsert_node_summary(
        NodeSummary(
            user_id="alice", node_id="node-child", agent_id="chat", summary="推进后的新摘要"
        )
    )
    frozen_after = await service.compose_context(
        user_id="alice", agent_id="chat", thread_id="chat:t1"
    )
    summary_after = await service.summary_context(
        user_id="alice",
        agent_id="chat",
        thread_id="chat:t1",
        summary_nodes=["node-child", "node-parent"],
    )
    assert frozen_after == frozen_before, "摘要推进重建了冻结头部（#19 复发）"
    assert summary_after is not None and "推进后的新摘要" in summary_after

    # 无祖先命中 → 回退线程口径；全空 → 不注入。
    fallback = await service.summary_context(
        user_id="alice", agent_id="chat", thread_id="chat:t1", summary_nodes=["node-missing"]
    )
    assert fallback is None
    await service.aclose()


async def test_service_snapshot_lru_eviction() -> None:
    """快照缓存按 LRU 上限逐出：被逐出的线程重新定型。"""
    service = MemoryService(
        store=MemoryMemoryStore(),
        embedder=HashEmbedding(),
        settings=_settings(memory_context_snapshot_max=1),
    )
    await service.save_profile("alice", {"偏好": ["v1"]})
    first = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t1")
    # t2 进缓存 → t1 被逐出。
    await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t2")
    await service.save_profile("alice", {"偏好": ["v2"]})
    recomputed = await service.compose_context(
        user_id="alice", agent_id="chat", thread_id="chat:t1"
    )
    assert first is not None and recomputed is not None
    assert recomputed != first
    assert "v2" in recomputed
    await service.aclose()


async def test_service_purge_thread_drops_snapshot() -> None:
    """线程删除的级联清理包括注入快照：删除后重建反映空数据。"""
    service = MemoryService(
        store=MemoryMemoryStore(), embedder=HashEmbedding(), settings=_settings()
    )
    await service.save_profile("alice", {"偏好": ["x"]})
    before = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t1")
    assert before is not None and "x" in before
    # 数据层改为 y 后 purge：快照被级联清理 → 重新组装反映 y（而非缓存的 x）。
    await service.save_profile("alice", {"偏好": ["y"]})
    await service.purge_thread("chat:t1")
    after = await service.compose_context(user_id="alice", agent_id="chat", thread_id="chat:t1")
    assert after is not None and "y" in after and "x" not in after
    await service.aclose()


def test_build_model_input_hoists_frozen_head() -> None:
    """冻结段提升到模型输入头部且只出现一次；本轮召回贴尾保留。"""
    messages = [
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "会话固定段"),
        SystemMessage(content=MEMORY_CONTEXT_PREFIX + "第一轮召回"),
        HumanMessage(content="第一问"),
        AIMessage(content="第一答"),
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "会话固定段"),
        SystemMessage(content=MEMORY_CONTEXT_PREFIX + "本轮召回"),
        HumanMessage(content="第二问"),
    ]
    model_input = build_model_input(messages, max_tokens=10**9)
    # 冻结段在头部且只出现一次（历史副本剔除）。
    assert str(model_input[0].content).startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert (
        sum(1 for m in model_input if str(m.content).startswith(MEMORY_CONTEXT_FROZEN_PREFIX)) == 1
    )
    # 第一轮召回（历史注入）剔除；本轮召回保留在 human 之前。
    assert not any("第一轮召回" in str(m.content) for m in model_input)
    assert any("本轮召回" in str(m.content) for m in model_input)
    assert model_input.index(
        next(m for m in model_input if "本轮召回" in str(m.content))
    ) < model_input.index(messages[-1])
    # 非注入消息一个不少、顺序不乱。
    assert [m for m in model_input if not is_injected_system(m)] == [
        HumanMessage(content="第一问"),
        AIMessage(content="第一答"),
        HumanMessage(content="第二问"),
    ]


def test_build_model_input_frozen_head_survives_budget() -> None:
    """预算修剪只作用于历史体；冻结头部始终保留。"""
    messages = [
        SystemMessage(content=MEMORY_CONTEXT_FROZEN_PREFIX + "会话固定段"),
        HumanMessage(content="旧" * 500),
        AIMessage(content="答" * 500),
        HumanMessage(content="新问题"),
    ]
    model_input = build_model_input(messages, max_tokens=100)
    assert str(model_input[0].content).startswith(MEMORY_CONTEXT_FROZEN_PREFIX)
    assert model_input[-1] == messages[-1]
    assert len(model_input) < len(messages)  # 历史体确实被修剪


def test_build_model_input_counts_tool_calls_and_tool_ascii() -> None:
    """回归（目录 #20/#21）：AIMessage 的 tool_calls 计入预算；tool 消息
    ASCII 用 0.3 系数——此前工具重会话被低估 20-40%，超窗整包重发。"""
    small = AIMessage(content="", tool_calls=[{"name": "s", "args": {"q": "x"}, "id": "c1"}])
    big = AIMessage(content="", tool_calls=[{"name": "s", "args": {"q": "参" * 100}, "id": "c2"}])

    def _seq(first_ai: Any) -> list[Any]:
        return [
            HumanMessage(content="h"),
            first_ai,
            ToolMessage(content="r", tool_call_id=first_ai.tool_calls[0]["id"], name="s"),
            HumanMessage(content="h2"),
            small,
            ToolMessage(content="r", tool_call_id="c1", name="s"),
        ]

    # 小 args：一轮两消息都装得下（估算 ≈ tool_calls JSON + 常量）。
    assert len(build_model_input(_seq(small), max_tokens=10**9)) == 6
    # 大 args（#20 计入后估算 ≈ 65+ tokens）：第一轮被整轮裁掉。
    trimmed = build_model_input(_seq(big), max_tokens=40)
    assert big not in trimmed, "tool_calls 未计入预算（#20 复发）"
    # #21：tool 消息的 ASCII 用 0.3（统一 0.25 会低估 JSON/代码）。
    ascii_text = "abcdefgh" * 10  # 纯 ASCII 80 字符
    assert estimate_tokens(ascii_text, ascii_per_char=0.3) == int(80 * 0.3)
    assert estimate_tokens(ascii_text, ascii_per_char=0.25) == 20


def test_last_user_text_strips_multimodal_base64() -> None:
    """回归（目录 #94）：多模态 content 拼 text 段——base64 图像 repr 不进
    路由/few-shot 嵌入查询（此前 str(list) 把图像数据混进查询前缀）。"""
    from agent_base.core.graphs import _last_user_text

    message = HumanMessage(
        content=[
            {"type": "text", "text": "看这张图"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAAHDRP"}},
        ]
    )
    assert _last_user_text([message]) == "看这张图"
