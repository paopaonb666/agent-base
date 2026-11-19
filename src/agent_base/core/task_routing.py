"""长任务路由判定（ADR-014 决策 9）：chat 主入口的挖掘意图识别。

规则判定、不用 LLM verdict（与 planner 的完成判定同哲学）：判错代价
不对称——普通对话误入 miner 会白付搜索成本，挖掘目标漏判只是回到
旧行为，因此默认模式保守（动词 + 名单类宾语的近邻共现）。正则可经
``TASK_ROUTING_PATTERNS`` 整体替换；编译结果按模式串缓存。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

# 模式串 → 编译缓存（进程级；模式在 Settings 校验期已保证合法）。
_COMPILED: dict[str, re.Pattern[str]] = {}


def is_long_task(message: str, settings: Settings) -> bool:
    """消息是否命中长任务（挖掘）意图。空消息/关闭开关一律否。"""
    if not settings.task_routing.enabled:
        return False
    text = message.strip()
    if not text:
        return False
    pattern = settings.task_routing.patterns
    compiled = _COMPILED.get(pattern)
    if compiled is None:
        compiled = re.compile(pattern)
        _COMPILED[pattern] = compiled
    return compiled.search(text) is not None


__all__ = ["is_long_task"]
