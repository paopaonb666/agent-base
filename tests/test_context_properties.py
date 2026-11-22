"""``core.context`` 的评测官视角补强（批次 1，2026-11-22）。

两层结构（沿用 test_tool_routing_properties 的范式）：

- **点查回归锁**（缺陷档案）：
  - C1 ``build_model_input``：无 human 的工具历史（planner ``produced`` 正是
    纯 AI+Tool 序列）在预算修剪触发时 ``kept_indices[cut]`` 越界 IndexError
    ——修剪保底"至少保留最后一条"被轮对齐循环击穿；
  - C2 ``estimate_tokens``：CJK 标点（，。）、全角形式、假名、韩文按 0.25
    ASCII 系数计——中文文本标点占比可观，系统性低估 ~58%，违背模块自述
    "估算宁大勿小"；
- **Hypothesis 性质**：非空保底、预算单调、冻结段唯一置顶、历史注入剔除、
  工具配对完整性、估算单调与非负。
"""

from __future__ import annotations

import itertools
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_base.core.context import (
    ATTACHMENT_CONTEXT_PREFIX,
    MEMORY_CONTEXT_FROZEN_PREFIX,
    MEMORY_CONTEXT_PREFIX,
    MEMORY_SUMMARY_PREFIX,
    build_model_input,
    estimate_tokens,
    injected_kind,
)

# ---------------------------------------------------------------------------
# 消息原子构造（良构：ToolMessage 必与其 AIMessage 同原子成对出现）
# ---------------------------------------------------------------------------

_TEXT = st.text(min_size=0, max_size=24)

# 注入型原子的前缀映射（kind → 标记前缀），与 core.context 的约定一一对应。
_INJECT_PREFIX_BY_KIND = {
    "frozen": MEMORY_CONTEXT_FROZEN_PREFIX,
    "summary": MEMORY_SUMMARY_PREFIX,
    "recall": MEMORY_CONTEXT_PREFIX,
    "attachment": ATTACHMENT_CONTEXT_PREFIX,
}

_ATOM_KINDS = (
    "human",
    "ai",
    "ai_tools",
    "system_plain",
    "frozen",
    "recall",
    "summary",
    "attachment",
)

_call_ids = itertools.count(1)


def _atom(kind: str, text: str) -> list[Any]:
    """构造一个消息原子（返回 1-3 条消息的列表）。"""
    if kind == "human":
        return [HumanMessage(content=text)]
    if kind == "ai":
        return [AIMessage(content=text)]
    if kind == "ai_tools":
        call_id = f"call_{next(_call_ids)}"
        ai = AIMessage(
            content=text,
            tool_calls=[{"name": "web_search", "args": {"q": text}, "id": call_id}],
        )
        tool = ToolMessage(content=f"result:{text}", tool_call_id=call_id, name="web_search")
        return [ai, tool]
    if kind == "system_plain":
        return [SystemMessage(content=text)]
    prefix = _INJECT_PREFIX_BY_KIND[kind]
    return [SystemMessage(content=prefix + text)]


@st.composite
def _message_lists(draw: st.DrawFn, min_size: int = 1, max_size: int = 12) -> list[Any]:
    kinds = draw(st.lists(st.sampled_from(_ATOM_KINDS), min_size=min_size, max_size=max_size))
    msgs: list[Any] = []
    for kind in kinds:
        msgs.extend(_atom(kind, draw(_TEXT)))
    return msgs


# ---------------------------------------------------------------------------
# 点查回归锁（缺陷档案）
# ---------------------------------------------------------------------------


def _tool_round(call_id: str, content: str) -> list[Any]:
    return [
        AIMessage(
            content=f"round {call_id}",
            tool_calls=[{"name": "web_fetch", "args": {"url": "u"}, "id": call_id}],
        ),
        ToolMessage(content=content, tool_call_id=call_id, name="web_fetch"),
    ]


def test_no_human_tool_history_over_budget_keeps_last_round() -> None:
    """C1 回归锁：无 human 工具历史 + 预算修剪触发 → 不得崩溃且保底非空。

    planner 的 ``produced``（nodes_execute.py:158）正是纯 AI+Tool 序列；
    子任务工具轮一多（web_fetch 20k 正文级）必然触发修剪。修复前此处
    IndexError：轮对齐把 cut 推到 len(kept_indices)，step 3 的
    ``kept_indices[cut]`` 越界。
    """
    msgs: list[Any] = []
    for i in range(3):
        msgs.extend(_tool_round(f"call_{i}", "x" * 40))
    try:
        out = build_model_input(msgs, max_tokens=30)
    except IndexError as exc:  # 崩溃转断言失败（RED 必须是断言失败而非报错）
        raise AssertionError("无 human 工具历史触发预算修剪时 IndexError 崩溃") from exc
    assert out, "修剪保底：至少保留最后一条消息"
    # 起点不得是孤儿 ToolMessage（配对 AI 必须被扩界纳入）。
    head = out[0]
    assert getattr(head, "type", "") == "ai", "扩界后起点须是配对的 AIMessage"


def test_no_human_tool_history_within_budget_unchanged() -> None:
    """预算装得下时无 human 历史原样全保留（对齐循环不得误伤）。"""
    msgs: list[Any] = []
    for i in range(2):
        msgs.extend(_tool_round(f"call_{i}", "y" * 10))
    out = build_model_input(msgs, max_tokens=100_000)
    assert len(out) == len(msgs)


def test_estimate_tokens_cjk_punctuation_fullwidth_kana_hangul() -> None:
    """C2 回归锁：CJK 邻接区块按 0.6 中文系数计，不落 0.25 ASCII 系数。

    每个区块 20 字符：中文系数 int(20*0.6)==12；修复前全走
    int(20*0.25)==5——标点在中文文本中占比可观，系统性低估。
    """
    bases = [
        "，。、；：？！《》（",  # CJK 标点
        "！！？？，，。。。。",  # 全角标点
        "ＡＢＣＤＥａｂｃｄｅ",  # 全角形式
        "あいうえおかきくけこ",  # 假名
        "가나다라마바사아자차",  # 韩文音节
    ]
    for base in bases:
        assert len(base) == 10, base
        sample = base * 2  # 20 字符：中文系数 int(20*0.6)==12
        assert estimate_tokens(sample) == 12, f"{sample!r} 未按中文系数估算"


def test_estimate_tokens_ascii_and_empty_unchanged() -> None:
    """既有契约不回退：空串 0、纯 ASCII 0.25/字符（test_memory_context 钉过）。"""
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("a" * 80, ascii_per_char=0.3) == 24


def test_fold_preserves_pairing_under_tight_budget() -> None:
    """#32 回归锁：紧凑预算下旧工具结果折叠为占位，配对完整性不破。"""
    msgs: list[Any] = [HumanMessage(content="查一下")]
    for i in range(5):
        msgs.extend(_tool_round(f"call_{i}", "z" * 60))
    out = build_model_input(msgs, max_tokens=120)
    ids_in_result = {
        tc["id"]
        for m in out
        if getattr(m, "type", "") == "ai"
        for tc in (getattr(m, "tool_calls", None) or [])
    }
    for m in out:
        if getattr(m, "type", "") == "tool":
            assert getattr(m, "tool_call_id", "") in ids_in_result
    folded = [m for m in out if getattr(m, "type", "") == "tool" and "已省略" in str(m.content)]
    assert folded, "超预算场景应有旧工具结果被折叠"


def test_alignment_stops_at_injection_floor() -> None:
    """F1 回归锁（UI 实测缺陷）：轮对齐不得越过本轮贴尾注入区。

    贪心切点落在注入段之前的非 human 消息上时，对齐只能推进到注入区
    起点（floor），不得穿过去把本轮召回块丢掉。
    """
    recall = SystemMessage(content=MEMORY_CONTEXT_PREFIX + "召回内容" * 20)
    msgs: list[Any] = [
        HumanMessage(content="旧问题 " + "长" * 200),
        AIMessage(content="旧回答 " + "应" * 200),
        recall,  # 本轮贴尾注入
        HumanMessage(content="新问题"),
    ]
    # 预算收紧到"装得下 [注入, 新 human] 但装不下旧轮"：贪心切点落在注入
    # 区之前的 AIMessage 上（cut>0），对齐有目标 human——地板约束才真正
    # 参与约束切点（预算 400 时全量装得下，cut=0，地板根本不被触达）。
    out = build_model_input(msgs, max_tokens=100)
    assert id(recall) in {id(m) for m in out}, "贴尾注入区被轮对齐丢弃（F1 回归）"


# ---------------------------------------------------------------------------
# Hypothesis 性质
# ---------------------------------------------------------------------------


def _strip_frozen_head(out: list[Any]) -> list[Any]:
    if out and injected_kind(out[0]) == MEMORY_CONTEXT_FROZEN_PREFIX:
        return out[1:]
    return out


def _model_current_injections(msgs: list[Any]) -> set[int]:
    """独立期望模型：最后一条 human 之前的连续非冻结注入段（测试侧复算）。"""
    last_human = max(
        (i for i, m in enumerate(msgs) if getattr(m, "type", "") == "human"), default=None
    )
    current: set[int] = set()
    if last_human is not None:
        i = last_human - 1
        while i >= 0 and injected_kind(msgs[i]) not in (None, MEMORY_CONTEXT_FROZEN_PREFIX):
            current.add(i)
            i -= 1
    return current


@settings(max_examples=50, deadline=None)
@given(_message_lists())
def test_property_result_nonempty_when_eligible(msgs: list[Any]) -> None:
    """非空保底：存在可保留消息（非注入）或冻结段时结果非空。"""
    eligible = [m for m in msgs if injected_kind(m) is None]
    has_frozen = any(injected_kind(m) == MEMORY_CONTEXT_FROZEN_PREFIX for m in msgs)
    out = build_model_input(msgs, max_tokens=60)
    if eligible or has_frozen:
        assert out, "修剪保底被击穿：可保留消息存在但模型输入为空"


@settings(max_examples=50, deadline=None)
@given(_message_lists(), st.integers(min_value=30, max_value=200))
def test_property_budget_monotonic_kept_count(msgs: list[Any], extra: int) -> None:
    """预算单调：max_tokens 增大时保留消息数不减少（贪心+对齐+扩界均单调）。"""
    small = _strip_frozen_head(build_model_input(msgs, max_tokens=60))
    big = _strip_frozen_head(build_model_input(msgs, max_tokens=60 + extra))
    assert len(big) >= len(small), "预算变大保留反而变少"


@settings(max_examples=50, deadline=None)
@given(_message_lists())
def test_property_frozen_promoted_unique_head(msgs: list[Any]) -> None:
    """冻结段：恰好提升最后一条到头部唯一置顶，历史副本不进输入。"""
    frozen = [m for m in msgs if injected_kind(m) == MEMORY_CONTEXT_FROZEN_PREFIX]
    out = build_model_input(msgs, max_tokens=4000)
    in_out = [m for m in out if injected_kind(m) == MEMORY_CONTEXT_FROZEN_PREFIX]
    if frozen:
        assert len(in_out) == 1, "冻结段应恰好提升一条"
        assert in_out[0] is frozen[-1], "提升的应是最后一条冻结注入"
        assert out[0] is frozen[-1], "冻结段应置顶"
    else:
        assert not in_out


@settings(max_examples=50, deadline=None)
@given(_message_lists())
def test_property_history_injections_deduped(msgs: list[Any]) -> None:
    """注入去重：结果里的非冻结注入只能是本轮贴尾段（按对象身份）。"""
    current = _model_current_injections(msgs)
    current_objs = {id(msgs[i]) for i in current}
    out = build_model_input(msgs, max_tokens=4000)
    for m in out:
        kind = injected_kind(m)
        if kind is None or kind == MEMORY_CONTEXT_FROZEN_PREFIX:
            continue
        assert id(m) in current_objs, "历史轮注入副本泄漏进模型输入"


@settings(max_examples=50, deadline=None)
@given(_message_lists())
def test_property_tool_pairing_intact(msgs: list[Any]) -> None:
    """配对完整：结果中每条 ToolMessage 都有配对的 AIMessage(tool_calls)。"""
    out = build_model_input(msgs, max_tokens=300)
    paired: set[str] = set()
    for m in out:
        if getattr(m, "type", "") == "ai":
            for tc in getattr(m, "tool_calls", None) or []:
                paired.add(tc["id"])
    for m in out:
        if getattr(m, "type", "") == "tool":
            assert getattr(m, "tool_call_id", "") in paired, "孤儿 ToolMessage 进了模型输入"


@settings(max_examples=50, deadline=None)
@given(st.text(min_size=0, max_size=200), st.text(min_size=0, max_size=200))
def test_property_estimate_monotone_nonneg(a: str, b: str) -> None:
    """估算单调非负：非空串 ≥0，拼接估算 ≥ 各自估算（系数非负+int 单调）。"""
    assert estimate_tokens(a) >= 0
    assert estimate_tokens(a + b) >= estimate_tokens(a)
    assert estimate_tokens(a + b) >= estimate_tokens(b)


def test_dangling_tool_calls_stripped_from_input() -> None:
    """parity-05：非末尾的无结果 ai(tool_calls) 不进模型输入（provider
    会以 tool must follow tool_calls 400 拒绝整轮）。取消/中断残留形态。"""
    msgs: list[Any] = [
        HumanMessage(content="第一问"),
        AIMessage(
            content="",
            tool_calls=[{"name": "web_fetch", "args": {"url": "u"}, "id": "c1"}],
        ),
        HumanMessage(content="换个话题"),
    ]
    out = build_model_input(msgs, max_tokens=2000)
    assert not any(
        getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None) for m in out
    ), "悬挂 ai(tool_calls) 进了模型输入（parity-05）"


def test_inflight_tail_tool_calls_kept() -> None:
    """末尾悬挂保留：在途工具轮（审批门/工具节点续跑）不被误剥。"""
    msgs: list[Any] = [
        HumanMessage(content="查一下"),
        AIMessage(
            content="",
            tool_calls=[{"name": "web_fetch", "args": {"url": "u"}, "id": "c1"}],
        ),
    ]
    out = build_model_input(msgs, max_tokens=10_000)
    assert any(getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None) for m in out), (
        "末尾在途工具轮被误剥"
    )


@settings(max_examples=50, deadline=None)
@given(_message_lists())
def test_property_no_unanswered_ai_calls_unless_tail(msgs: list[Any]) -> None:
    """配对强化（parity-05）：除末尾外，结果中每个 ai(tool_calls) 的每个
    调用都必须有对应 ToolMessage 应答。"""
    out = build_model_input(msgs, max_tokens=3000)
    answered = {
        str(getattr(m, "tool_call_id", "")) for m in out if getattr(m, "type", "") == "tool"
    }
    for pos, m in enumerate(out):
        calls = getattr(m, "tool_calls", None) or []
        if getattr(m, "type", "") == "ai" and calls and pos < len(out) - 1:
            assert all(str(tc["id"]) in answered for tc in calls), (
                "非末尾悬挂 ai(tool_calls) 泄漏（parity-05）"
            )
