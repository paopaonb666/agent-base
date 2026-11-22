"""向量工具路由（ADR-010）的属性测试（Hypothesis，评测官视角补强）。

现有 tests/test_tool_routing.py 用固定样本做点查；本文件用随机生成把
不变量锁死：cosine 的数学性质（自反/对称/有界/缩放不变/退化输入）、
近轮窗口的轮语义（含 rounds=0/负数与顺序契约）、select 的子集/保序/
兜底性质。全部纯函数与本地 fake，无网络、无 LLM。

注意：Hypothesis 明确拒绝 async 测试函数（6.170.17 实测对 async def 抛
InvalidArgument 响亮报错，而非静默空转），因此涉及 ToolRouter.select
的属性一律用同步包装 + ``asyncio.run`` 驱动。
"""

from __future__ import annotations

import asyncio
from typing import Any

import hypothesis.strategies as st
import pytest
from hypothesis import assume, given, settings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from tests.fakes import HashEmbedding

from agent_base.core.tool_resilience import ToolHealthRegistry
from agent_base.core.tool_routing import ToolRouter, cosine_similarity, recent_tool_names
from agent_base.core.tools import build_tool_pool

# ── cosine_similarity：数学性质 ──────────────────────────────

# 量级安全分量：构造式生成（尾数×10^指数），|x| = 0 或 ∈ [1e-3, 1e9)，
# 保证 x*x 不下溢、子规范精度噪声不出现——不用 filter（浮点策略在
# [0,1e8] 上大多生成近零值，过滤会触发 Hypothesis 的 too-much-filtering
# 健康检查）。此区间之外的极端量级由实现的 max|xi| 重缩放兜底，对应的
# 回归锁单独建档（见 test_cosine_tiny_magnitude_self_similarity 与
# test_cosine_huge_magnitude_self_similarity_is_one）。
_COMPONENT = st.one_of(
    st.just(0.0),
    st.builds(
        lambda sign, mantissa, exp: sign * mantissa * (10.0**exp),
        sign=st.sampled_from([1.0, -1.0]),
        mantissa=st.floats(min_value=1.0, max_value=10.0),
        exp=st.integers(min_value=-3, max_value=8),
    ),
)

# 结构性保证：维度由外层整数决定（配对等长）；全零向量重置末位为 1.0
# （保证非零）。目的：性质测试里零 assume——等长/非零若靠 assume 过滤，
# 会触发 Hypothesis 的 too-much-filtering 健康检查。
def _vector_of(dim: int):
    return st.lists(_COMPONENT, min_size=dim, max_size=dim).map(
        lambda xs: xs if any(xs) else [1.0, *xs[1:]]
    )


_VECTORS = st.integers(min_value=1, max_value=12).flatmap(_vector_of)
_PAIRS = st.integers(min_value=1, max_value=12).flatmap(
    lambda n: st.builds(lambda a, b: (a, b), _vector_of(n), _vector_of(n))
)


@settings(max_examples=200)
@given(pair=_PAIRS)
def test_cosine_symmetric_and_bounded(pair: tuple[list[float], list[float]]) -> None:
    """对称性 cos(a,b)=cos(b,a)；有界性 |cos|≤1（含浮点容差）。"""
    a, b = pair
    ab = cosine_similarity(a, b)
    ba = cosine_similarity(b, a)
    assert ab == pytest.approx(ba, rel=1e-9, nan_ok=False)
    assert -1.0 - 1e-9 <= ab <= 1.0 + 1e-9


@settings(max_examples=200)
@given(a=_VECTORS)
def test_cosine_self_similarity_is_one(a: list[float]) -> None:
    """自反性：任意非零向量 cos(a,a)=1。"""
    assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-9)


_SCALES = st.floats(min_value=1e-3, max_value=1e4, allow_nan=False, allow_infinity=False)


@settings(max_examples=200)
@given(a=_VECTORS, k=_SCALES)
def test_cosine_scale_invariance(a: list[float], k: float) -> None:
    """缩放不变：cos(k·a, a)=1（k>0 同向）；负缩放翻转符号。"""
    assert cosine_similarity([k * x for x in a], a) == pytest.approx(1.0, abs=1e-9)
    assert cosine_similarity([-k * x for x in a], a) == pytest.approx(-1.0, abs=1e-9)


def test_cosine_tiny_magnitude_repro_value() -> None:
    """缺陷报告最小复现钉死：该分量的 x*x ≈ 1.6e-384，远低于最小正常数
    2.2e-308，旧实现据此把非零向量误判成零向量返回 0.0（单分量时缩放
    修复的结果恒为精确 1.0，故用精确相等）。"""
    tiny = [1.2719868288978616e-192]
    assert cosine_similarity(tiny, tiny) == 1.0


@settings(max_examples=50)
@given(
    a=st.lists(
        st.floats(
            min_value=1e-200, max_value=1e-180, allow_nan=False, allow_infinity=False
        ),
        min_size=1,
        max_size=4,
    )
)
def test_cosine_tiny_magnitude_self_similarity(a: list[float]) -> None:
    """回归锁（原缺陷档案，max|xi| 重缩放修复后转正）：亚法线量级的非零
    向量自相似度为 1——重缩放前 x*x 下溢为 0，被 norm==0 分支误判。"""
    assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-9)


def test_cosine_degenerate_inputs_return_zero() -> None:
    """文档化行为锁定：维度不齐/空/零向量 → 0（含两个对称方向）。"""
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 1.0], [0.0, 0.0]) == 0.0


def test_cosine_huge_magnitude_self_similarity_is_one() -> None:
    """回归锁（原 test_cosine_huge_magnitude_returns_nan，随重缩放修复同步
    更新）：旧实现在 1e308 量级下 dot 与范数都溢出为 inf，inf/inf = nan，
    select() 按得分降序的排序契约随之退化为语义未定义的任意次序。
    max|xi| 重缩放后 huge 向量归一为单位向量（1e308 分量 → 1.0），
    溢出源头消失 → 结果为 1。"""
    huge = [1e308, 0.0]
    assert cosine_similarity(huge, huge) == pytest.approx(1.0)


# ── recent_tool_names：滑窗轮语义与顺序契约 ───────────────────

_TOOL_NAMES = st.text(min_size=1, max_size=6).filter(lambda s: s.strip())
_ROUNDS = st.lists(st.lists(_TOOL_NAMES, max_size=3), max_size=6)
_NOISE_KINDS = st.lists(st.sampled_from(["human", "ai_plain"]), max_size=3)
_WINDOW = st.integers(min_value=-1, max_value=5)


def _build_messages(names_per_round: list[list[str]], noise_plan: list[str]) -> list[Any]:
    """按计划拼消息流：每轮前可夹一条不带 tool_calls 的消息（不消耗窗口）。"""
    messages: list[Any] = []
    for i, names in enumerate(names_per_round):
        if i < len(noise_plan):
            kind = noise_plan[i]
            noise = HumanMessage(content="hi") if kind == "human" else AIMessage(content="")
            messages.append(noise)
        calls = [{"name": n, "args": {}, "id": f"c{i}-{j}"} for j, n in enumerate(names)]
        messages.append(AIMessage(content="", tool_calls=calls))
    messages.append(HumanMessage(content="done"))
    return messages


def _expected_window(names_per_round: list[list[str]], rounds: int) -> list[str]:
    """独立模型：窗口=最近 rounds 个"带 tool_calls 的轮"；输出新轮在前。
    名单为空的轮生成 tool_calls=[] 的 AIMessage，实现里不算轮（与实现
    语义对齐——这是属性测试对模型的纠偏，不是缺陷）。"""
    tool_bearing = [names for names in names_per_round if names]
    take = tool_bearing[-rounds:] if rounds > 0 else []
    out: list[str] = []
    for names in reversed(take):
        for name in names:
            out.append(name)
    return out


@settings(max_examples=100)
@given(names_per_round=_ROUNDS, rounds=_WINDOW, noise_plan=_NOISE_KINDS)
def test_recent_tool_names_window_contract(
    names_per_round: list[list[str]], rounds: int, noise_plan: list[str]
) -> None:
    """轮语义契约：只有带 tool_calls 的消息算轮；rounds≤0 → 空；
    输出顺序 = 新轮在前、同轮按 call 顺序（现有测试用 set 断言锁不住）。"""
    messages = _build_messages(names_per_round, noise_plan)
    assert recent_tool_names(messages, rounds=rounds) == _expected_window(
        names_per_round, rounds
    )


def test_recent_tool_names_skips_empty_names() -> None:
    """name 为空串的 call 跳过，不产生幽灵保留。"""
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "", "args": {}, "id": "x1"},
                {"name": "real_tool", "args": {}, "id": "x2"},
            ],
        )
    ]
    assert recent_tool_names(messages, rounds=3) == ["real_tool"]


# ── ToolRouter.select：子集 / 保序 / 兜底 ─────────────────────


def _mk_tool(name: str, description: str) -> BaseTool:
    def _run() -> str:
        return "ok"

    return StructuredTool.from_function(func=_run, name=name, description=description)


def _mixed_pool(n_basic: int, n_advanced: int) -> list[BaseTool]:
    basic = [_mk_tool(f"b{i}", f"basic util {i} simple fast") for i in range(n_basic)]
    advanced = [_mk_tool(f"a{i}", f"advanced capability {i} heavy") for i in range(n_advanced)]
    return build_tool_pool(
        {}, extra_tools=basic + advanced, tiers={t.name: "advanced" for t in advanced}
    )


@settings(max_examples=30, deadline=None)
@given(
    n_basic=st.integers(min_value=1, max_value=4),
    n_advanced=st.integers(min_value=3, max_value=8),
    top_k=st.integers(min_value=1, max_value=2),
    recent=st.lists(st.text(min_size=1, max_size=6), max_size=3),
)
def test_select_returns_pool_ordered_subset(
    n_basic: int, n_advanced: int, top_k: int, recent: list[str]
) -> None:
    """路由生效（advanced > top_k）时：结果 = 池的按序过滤子集，
    basic 全保留，规模受控于 basic + top_k + recent。
    recent 含不在池中的名字时无害（不进绑定集）。"""
    pool = _mixed_pool(n_basic, n_advanced)
    router = ToolRouter(pool, embedder=HashEmbedding(), top_k=top_k)
    selected = asyncio.run(router.select("advanced capability heavy", recent_tools=recent))
    names = [t.name for t in selected]
    pool_names = [t.name for t in pool]
    assert names == [n for n in pool_names if n in set(names)]
    assert all(f"b{i}" in set(names) for i in range(n_basic))
    assert len(names) <= n_basic + top_k + len(recent)


# 每工具一组互斥关键词：只保证词汇面可区分——HashEmbedding 32 维分桶
# 存在跨主题碰撞（实测 topic1 与 topic3 的 top-2 相同），top-k 并非逐
# 主题精确指向。本测试锁定的是 select 与复算口径的一致性而非语义正确
# 性；变异缺口 L200/L209 的杀伤依赖两侧同口径下差异可被观测。
_SELECT_TOPICS = (
    "weather forecast rain climate temperature",
    "database sql query tables records",
    "news headlines breaking events latest",
    "translate language words chinese english",
    "wikipedia encyclopedia articles knowledge search",
    "calendar schedule meetings appointments dates",
)


@settings(max_examples=30, deadline=None)
@given(
    n_basic=st.integers(min_value=1, max_value=3),
    topic_index=st.integers(min_value=0, max_value=len(_SELECT_TOPICS) - 1),
    top_k=st.integers(min_value=1, max_value=3),
    recent=st.lists(st.sampled_from(["adv0", "adv1", "adv2"]), max_size=2),
)
def test_select_advanced_set_matches_independent_recomputation(
    n_basic: int, topic_index: int, top_k: int, recent: list[str]
) -> None:
    """一致性性质：select 选中的 advanced 集合 == 测试侧独立复算的
    top-k ∪ recent。期望值只依据池构造输入推导，不调用实现内部的 tier
    判定与文本拼装函数——"哪些 advanced 被选中"此前无任何断言。

    复算口径（不导入私有 _tool_text——导入即与实现共享拼装逻辑；取内联
    等价，边界如实声明：内联复刻 f"{name} {description}" 的拼装格式，
    依赖池包装器原样保留 name/description 且工具无 category 属性）。
    向量用同一 HashEmbedding 重算；余弦得分复用模块公开的
    cosine_similarity——位级一致，避免 ulp 级近并列在两套浮点实现之间
    翻转次序（余弦本身的回归由本文件 cosine 段的独立性质测试与回归锁
    把守）；排序契约复刻实现的稳定降序 + 池序破并列。
    """
    advanced = [_mk_tool(f"adv{i}", desc) for i, desc in enumerate(_SELECT_TOPICS)]
    basic = [_mk_tool(f"base{i}", f"basic util {i} simple fast") for i in range(n_basic)]
    pool = build_tool_pool(
        {}, extra_tools=basic + advanced, tiers={t.name: "advanced" for t in advanced}
    )
    router = ToolRouter(pool, embedder=HashEmbedding(), top_k=top_k)
    selected = asyncio.run(router.select(_SELECT_TOPICS[topic_index], recent_tools=recent))

    embedder = HashEmbedding()
    texts = [f"adv{i} {_SELECT_TOPICS[i]}" for i in range(len(_SELECT_TOPICS))]
    batch = asyncio.run(embedder.embed([*texts, _SELECT_TOPICS[topic_index]]))
    assert batch is not None  # HashEmbedding 恒有值；窄化类型供复算使用
    vectors = {f"adv{i}": vec for i, vec in enumerate(batch[:-1])}
    query_vector = batch[-1]
    ranked = sorted(
        (
            (cosine_similarity(query_vector, vectors[f"adv{i}"]), f"adv{i}")
            for i in range(len(_SELECT_TOPICS))
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    expected = {name for _score, name in ranked[:top_k]} | set(recent)
    assert {t.name for t in selected if t.name.startswith("adv")} == expected
    assert {t.name for t in selected} >= {f"base{i}" for i in range(n_basic)}


@settings(max_examples=30, deadline=None)
@given(
    n_basic=st.integers(min_value=0, max_value=3),
    n_advanced=st.integers(min_value=1, max_value=4),
    top_k=st.integers(min_value=1, max_value=6),
)
def test_select_small_advanced_pool_returns_full_pool(
    n_basic: int, n_advanced: int, top_k: int
) -> None:
    """advanced ≤ top_k：路由无收益，精确返回全量池（含池序）。"""
    assume(n_advanced <= top_k)
    pool = _mixed_pool(n_basic, n_advanced)
    router = ToolRouter(pool, embedder=HashEmbedding(), top_k=top_k)
    selected = asyncio.run(router.select("anything at all"))
    assert [t.name for t in selected] == [t.name for t in pool]


@settings(max_examples=15, deadline=None)
@given(
    n_basic=st.integers(min_value=1, max_value=3),
    n_advanced=st.integers(min_value=2, max_value=3),
)
def test_select_all_blocked_equivalent_to_no_registry(n_basic: int, n_advanced: int) -> None:
    """兜底语义（实测确认）：全部工具进入冷却后，select 返回的是"剔除前
    的选择集"——路由路径下即 basic ∪ top-k ∪ recent，而非全量池。
    正确不变量：全 blocked ≡ 无黑名单（剔除黑名单只是行为增强）。"""
    pool = _mixed_pool(n_basic, n_advanced)
    registry = ToolHealthRegistry(blacklist_threshold=1, blacklist_cooldown_seconds=60.0)
    for tool in pool:
        registry.record(tool.name, "error")
        registry.record(tool.name, "error")
    blocked_router = ToolRouter(pool, embedder=HashEmbedding(), top_k=1, registry=registry)
    plain_router = ToolRouter(pool, embedder=HashEmbedding(), top_k=1)
    selected = asyncio.run(blocked_router.select("anything at all"))
    plain = asyncio.run(plain_router.select("anything at all"))
    assert [t.name for t in selected] == [t.name for t in plain]


def test_select_empty_pool_returns_empty() -> None:
    """空池 → 空绑定集（不建索引、不报错）。"""
    router = ToolRouter([], embedder=HashEmbedding(), top_k=3)
    assert asyncio.run(router.select("anything at all")) == []
