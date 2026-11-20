"""chat 模块贡献的工具。

阶段 3：这个样板工具演示了完整的“贡献 → 池 → ``ToolNode``”往返。
每个模块都遵循此布局；这里返回的工具通过 ``ModuleContext.tools``
在模块之间共享。
"""

from __future__ import annotations

import os

from langchain_core.tools import BaseTool, tool


@tool
def echo(text: str) -> str:
    """把给定的文本原样返回，并加上 'echo:' 前缀。

    用于证明共享工具池端到端可用的样板工具；随着模块增多，请替换为
    真正的模块工具。
    """
    return f"echo: {text}"


def get_tools() -> list[BaseTool]:
    """返回本模块贡献给共享池的工具。

    样板 echo 工具（目录 #13）不进生产默认池：它随所有模块所有轮绑定，
    76+208 字符的 docstring+schema 与任务无关时也逐轮白付。按
    ``CHAT_ECHO_TOOL=true`` 显式开启（演示/回归需要端到端
    “贡献 → 池 → ToolNode”往返时）。
    """
    if os.environ.get("CHAT_ECHO_TOOL", "").strip().lower() in ("1", "true", "yes"):
        return [echo]
    return []
