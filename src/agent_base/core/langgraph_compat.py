"""LangGraph 在 Python 3.10 下的节点配置上下文兼容层。

LangGraph 1.2.x 的异步节点执行依赖 ``asyncio.create_task(context=...)``
（Python 3.11+）传播 ``var_child_runnable_config``；Python 3.10 上该
contextvar 在节点函数内为空，导致 ``interrupt()``、``get_stream_writer()``
与 ``get_config()`` 抛出 "Called get_config outside of a runnable context"。
节点函数本身已通过参数拿到 ``config``，这里在缺失时补设 contextvar；
Python 3.11+ 已有值时直接透传，行为不变。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, TypeVar, cast

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config

NodeFn = TypeVar("NodeFn", bound=Callable[..., Awaitable[Any]])


@contextmanager
def ensure_config_context(config: RunnableConfig) -> Iterator[None]:
    """在 LangGraph 未设置子运行配置上下文时补设 ``config``。"""
    if var_child_runnable_config.get() is not None:
        yield
        return
    token = var_child_runnable_config.set(config)
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def with_config_context(fn: NodeFn) -> NodeFn:
    """包装节点函数，保证节点执行期间 LangGraph 配置上下文可用。"""

    @wraps(fn)
    async def wrapper(state: Any, config: RunnableConfig, *args: Any, **kwargs: Any) -> Any:
        with ensure_config_context(config):
            return await fn(state, config, *args, **kwargs)

    return cast(NodeFn, wrapper)
