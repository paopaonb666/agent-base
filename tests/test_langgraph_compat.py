"""LangGraph 配置上下文兼容层回归锁（Python 3.10 异步节点）。"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.config import get_config

from agent_base.core.langgraph_compat import with_config_context


async def test_with_config_context_sets_missing_config() -> None:
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}
    seen: list[Any] = []

    @with_config_context
    async def node(state: dict[str, Any], cfg: RunnableConfig) -> dict[str, Any]:
        seen.append(get_config())
        return state

    assert await node({"x": 1}, config) == {"x": 1}
    assert seen == [config]
    assert var_child_runnable_config.get() is None


async def test_with_config_context_keeps_existing_config() -> None:
    outer: RunnableConfig = {"configurable": {"thread_id": "outer"}}
    inner: RunnableConfig = {"configurable": {"thread_id": "inner"}}
    seen: list[Any] = []

    @with_config_context
    async def node(state: dict[str, Any], cfg: RunnableConfig) -> dict[str, Any]:
        seen.append(get_config())
        return state

    token = var_child_runnable_config.set(outer)
    try:
        await node({}, inner)
    finally:
        var_child_runnable_config.reset(token)
    assert seen == [outer]
