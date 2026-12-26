"""工具路由余弦批量打分（numpy 矩阵路径，P2-1）的测试。

锁定三件事：
1. 矩阵路径与标量 ``cosine_similarity`` 数值一致（含零向量、维度不齐、
   空向量、极端量级 1e-170 / 1e300 等边界）；
2. numpy 缺失或矩阵路径抛异常时回退标量逐值路径；
3. ``ToolRouter.select`` 在 numpy 可用时确实走矩阵路径，且排序/并列
   语义与标量路径一致。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import hypothesis.strategies as st
import pytest
from hypothesis import given, settings
from langchain_core.tools import BaseTool, StructuredTool
from tests.fakes import HashEmbedding

from agent_base.core import tool_routing
from agent_base.core.tool_routing import (
    ToolRouter,
    cosine_similarities,
    cosine_similarity,
)
from agent_base.core.tools import build_tool_pool


def _scalar_batch(query: Sequence[float], vectors: Sequence[Sequence[float]]) -> list[float]:
    return [cosine_similarity(query, vector) for vector in vectors]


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


# ── 矩阵路径 vs 标量路径：数值一致性 ─────────────────────────


_EDGE_CASES: list[tuple[list[float], list[list[float]]]] = [
    ([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
    ([0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]]),
    ([1.0, 2.0], [[0.0, 0.0], [1.0, 2.0]]),
    ([1.0, 2.0], [[1.0, 2.0, 3.0], [1.0], []]),
    ([], [[], [1.0]]),
    ([1.0, 2.0], []),
    ([1e-170, 2e-170], [[1e-170, 2e-170], [2e-170, 1e-170], [0.0, 0.0]]),
    ([1e300, -2e300], [[1e300, -2e300], [-2e300, 1e300], [0.0, 0.0]]),
    ([1e-170, 0.0], [[1e300, 0.0], [1e-170, 0.0]]),
]


@pytest.mark.parametrize(("query", "vectors"), _EDGE_CASES)
def test_batch_matches_scalar_on_edge_cases(query: list[float], vectors: list[list[float]]) -> None:
    expected = _scalar_batch(query, vectors)
    got = cosine_similarities(query, vectors)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12, nan_ok=False)
    assert all(type(score) is float for score in got)


def test_batch_degenerate_inputs_return_zero() -> None:
    """空 query / 空向量列表 / 维度不齐 / 空向量 / 零向量 → 0.0。"""
    assert cosine_similarities([], []) == []
    assert cosine_similarities([], [[1.0]]) == [0.0]
    assert cosine_similarities([1.0, 2.0], []) == []
    assert cosine_similarities([1.0, 2.0], [[1.0, 2.0, 3.0], [1.0], []]) == [0.0, 0.0, 0.0]
    assert cosine_similarities([0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]]) == [0.0, 0.0]
    assert cosine_similarities([1.0, 2.0], [[0.0, 0.0], [1.0, 2.0]]) == pytest.approx(
        [0.0, 1.0], abs=1e-12
    )


def test_batch_extreme_magnitudes_match_scalar() -> None:
    """1e-170 与 1e300 量级：重缩放后自相似度为 1，不出现下溢/溢出/nan。"""
    tiny = [1e-170, 2e-170, -3e-170]
    huge = [1e300, -2e300, 3e300]
    assert cosine_similarities(tiny, [tiny]) == pytest.approx([1.0], abs=1e-12)
    assert cosine_similarities(huge, [huge]) == pytest.approx([1.0], abs=1e-12)
    vectors = [tiny, huge, [0.0, 0.0, 0.0], [1.0, 2.0]]
    for query in (tiny, huge):
        got = cosine_similarities(query, vectors)
        expected = _scalar_batch(query, vectors)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-12, nan_ok=False)
        assert got[2] == 0.0
        assert got[3] == 0.0


_COMPONENT = st.one_of(
    st.just(0.0),
    st.sampled_from([1e-170, -1e-170, 1e300, -1e300]),
    st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
_VECTOR = st.lists(_COMPONENT, min_size=0, max_size=8)
_VECTORS = st.lists(_VECTOR, min_size=0, max_size=6)


@settings(max_examples=150, deadline=None)
@given(query=_VECTOR, vectors=_VECTORS)
def test_batch_matches_scalar_property(query: list[float], vectors: list[list[float]]) -> None:
    got = cosine_similarities(query, vectors)
    expected = _scalar_batch(query, vectors)
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-9, nan_ok=False)


# ── numpy 缺失 / 异常：回退标量路径 ───────────────────────────


def test_falls_back_to_scalar_when_numpy_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool_routing, "_np", None)
    query = [1.0, 2.0, 3.0]
    vectors = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1.0], []]
    assert cosine_similarities(query, vectors) == _scalar_batch(query, vectors)


def test_falls_back_to_scalar_when_numpy_path_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*args: Any, **kwargs: Any) -> list[float]:
        raise RuntimeError("numpy path boom")

    monkeypatch.setattr(tool_routing, "_cosine_similarities_numpy", _boom)
    query = [1.0, 2.0, 3.0]
    vectors = [[1.0, 0.0, 0.0], [1.0, 2.0, 3.0]]
    assert cosine_similarities(query, vectors) == _scalar_batch(query, vectors)


# ── ToolRouter.select：矩阵路径回归锁与排序语义 ───────────────


def test_select_uses_matrix_path_when_numpy_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert tool_routing._np is not None  # 主依赖已装：默认走矩阵路径
    calls: list[tuple[list[float], list[list[float]]]] = []
    original = tool_routing.cosine_similarities

    def _spy(query: Sequence[float], vectors: Sequence[Sequence[float]]) -> list[float]:
        calls.append((list(query), [list(vector) for vector in vectors]))
        return original(query, vectors)

    monkeypatch.setattr(tool_routing, "cosine_similarities", _spy)
    pool = _mixed_pool(2, 5)
    router = ToolRouter(pool, embedder=HashEmbedding(), top_k=2)
    selected = asyncio.run(router.select("advanced capability heavy"))
    assert len(calls) == 1
    query_vector, tool_vectors = calls[0]
    assert len(query_vector) == 32
    assert len(tool_vectors) == 5  # 全部 advanced 工具一次批量打分
    assert len(selected) >= 2


def test_select_matrix_and_scalar_paths_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _mixed_pool(2, 6)
    query = "advanced capability heavy"
    router = ToolRouter(pool, embedder=HashEmbedding(), top_k=2)
    matrix_selected = asyncio.run(router.select(query))
    monkeypatch.setattr(tool_routing, "_np", None)
    scalar_selected = asyncio.run(router.select(query))
    assert [t.name for t in matrix_selected] == [t.name for t in scalar_selected]


class _ConstantEmbedder:
    """所有文本返回同一向量：制造全部 advanced 得分并列。"""

    dims: int | None = 3

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        return [[1.0, 0.0, 0.0] for _ in texts]


def test_select_tie_order_is_stable_in_both_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """并列得分：reverse=True 稳定排序保持池序，两条路径结果一致。"""
    pool = _mixed_pool(2, 5)
    router = ToolRouter(pool, embedder=_ConstantEmbedder(), top_k=2)
    matrix_selected = asyncio.run(router.select("anything"))
    monkeypatch.setattr(tool_routing, "_np", None)
    scalar_selected = asyncio.run(router.select("anything"))
    expected = ["b0", "b1", "a0", "a1"]
    assert [t.name for t in matrix_selected] == expected
    assert [t.name for t in scalar_selected] == expected
