"""miner 的结构化调用降级链（ADR-014）。

首选原生 ``with_structured_output(method="function_calling")``；部分
provider 的 thinking 模式不支持强制 ``tool_choice``（实测 DeepSeek v4
返回 400 "Thinking mode does not support this tool_choice"），另一部分
不支持 ``response_format``（json_schema 模式）——这类 **协议级** 400
降级为"JSON Schema 提示 + 文本解析"（planner 的 JSON 约定同款），
业务异常（鉴权/限流）照常上抛。降级是进程级的：一旦走降级路径，
后续调用不再重复尝试原生（省一次注定失败的往返）。
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

# prompt, config -> schema 实例（或降级路径校验后的实例）。
StructuredInvoke = Callable[[str, RunnableConfig], Awaitable[Any]]

# 协议级 400 的特征词：命中才降级；鉴权/限流等业务错误照常上抛。
_PROTOCOL_ERROR_MARKERS = (
    "tool_choice",
    "response_format",
    "invalid_request_error",
    "does not support",
)


def _extract_json_object(raw: str) -> dict[str, Any]:
    r"""从模型输出中提取第一个 JSON 对象（容忍 ``` 围栏与前后散文）。

    括号配平提取（账本 解析-04，2026-11-23）：贪婪 ``\{.*\}`` 会吃到
    最后一个 ``}``——JSON 后带含花括号尾注时 json.loads 必失败、整轮
    candidates=[]。core.verification 已修同款（审查 P2-9），统一复用。
    """
    from agent_base.core.verification import _extract_json_object as _balanced

    text = _balanced(raw)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("model output is not a JSON object")
    return parsed


def make_structured_invoke(llm: BaseChatModel, schema: type[BaseModel]) -> StructuredInvoke:
    """构造 prompt → schema 实例 的降级调用器。

    返回 ``async invoke(prompt, config) -> schema``。原生路径失败且
    命中协议级错误特征时，降级为 JSON 提示 + 解析；降级一次后进程内
    永久走降级路径。
    """
    state: dict[str, Any] = {
        "native": llm.with_structured_output(schema, method="function_calling"),
        "degraded": False,
    }
    # 降级头的常量前缀（目录 #61/#69/#70）：指令 + 精简 schema 在前、可变
    # 正文在尾——40 个并发候选调用共享同一段前缀；schema 只精简一次并
    # 缓存在工厂闭包（去 title，描述已在模型侧压成短标签 #66）。
    schema_json = json.dumps(
        {k: v for k, v in schema.model_json_schema().items() if k != "title"},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    degraded_header = (
        "只输出一个符合以下 JSON Schema 的 JSON 对象，"
        f"不要输出任何其他文字（不要 markdown 围栏）：\n{schema_json}\n\n"
    )

    async def invoke(prompt: str, config: RunnableConfig) -> Any:
        if not state["degraded"]:
            try:
                return cast(Any, await state["native"].ainvoke(prompt, config))
            except Exception as exc:
                text = str(exc)
                if not any(marker in text for marker in _PROTOCOL_ERROR_MARKERS):
                    raise
                state["degraded"] = True  # 进程内记住：后续直走降级路径
        enhanced = f"{degraded_header}{prompt}"
        raw = str((await llm.ainvoke(enhanced, config)).content)
        data = _extract_json_object(raw)
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise ValueError(f"model JSON failed schema validation: {exc}") from exc

    return invoke
