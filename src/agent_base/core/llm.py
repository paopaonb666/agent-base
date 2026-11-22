"""装配 openai 兼容的对话模型。

所有支持的 provider（deepseek / zhipu / openai-compatible）共用同一个
``ChatOpenAI`` 客户端。切换 provider 意味着在配置中修改 ``LLM_BASE_URL``
和 ``LLM_MODEL``——永远不改代码。

双档位：``build_llm(settings, profile="fast")`` 在 ``LLM_FAST_*``
已配置时返回独立客户端（免费/低价模型吃批量任务），未配置时返回与 main
相同的客户端——快档是优化不是依赖。``ResilientLLM`` 为免费档包装并发
限流（免费档普遍按并发数限速）与主力模型回退。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, LLMResult
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from agent_base.core.config import Settings, SettingsError
from agent_base.extensions.metrics import LLM_METRICS, LLM_PROFILES, LlmMetrics

logger = logging.getLogger(__name__)


class _ToolSafeStreamChatOpenAI(ChatOpenAI):
    """快档专用客户端：绑定工具时退回非流式，纯聊天仍流式。

    背景（2026-09-20 实测）：SiliconFlow 的 GLM-4-9B 在流式模式下把
    工具名拆进 ``arguments`` delta（``function.name`` 为空、id 为 null），
    违反 OpenAI 流式协议——langchain 聚合不出合法的 tool_calls，图执行
    静默拿到空工具调用与空回答（同请求非流式则完全正常）。因此该模型
    一旦作为快档进入图执行路径（Tier 1 / planner fast 都会 bind_tools），
    工具轮必须走非流式让服务端聚合出正确格式；不绑工具的对话仍流式，
    SSE delta 体验不变。
    """

    async def _astream(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        if kwargs.get("tools"):
            # 工具轮退回非流式（见类 docstring：SiliconFlow 流式工具调用的
            # 协议违规）。_generate 是同步 HTTP 调用（秒级起步）——必须挪进
            # 工作线程，否则整个事件循环被冻结，单 worker 下所有并发请求
            # 停摆到调用结束。
            # 取消语义（账本 X9，2026-11-22）：asyncio.to_thread 不可取消
            # ——调用方取消后工作线程会把当前请求跑完（token 照扣，上界
            # 为 LLM_REQUEST_TIMEOUT_SECONDS）。已知取舍：换原生异步实现
            # 是大改，当前以请求超时兜底。
            result = await asyncio.to_thread(
                self._generate, messages, stop=stop, run_manager=run_manager, **kwargs
            )
            for generation in result.generations:
                message = generation.message
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=message.content,
                        tool_calls=getattr(message, "tool_calls", []) or [],
                        additional_kwargs=message.additional_kwargs,
                        response_metadata=message.response_metadata,
                        # 用量透传（#89）：非流式回退路径此前丢掉
                        # usage_metadata，快档工具轮在观测面消失。
                        usage_metadata=getattr(message, "usage_metadata", None),
                    )
                )
            return
        async for chunk in super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk


class LlmUsageMeter(BaseCallbackHandler):
    """LLM token 用量的纯观测回调（#89：只记不限）。

    挂在 ``build_llm`` 构造的客户端上（``callbacks=[…]``）：astream /
    ainvoke / bind_tools / with_structured_output 全部经同一 run manager
    触发 ``on_llm_end``，miner 结构化调用与记忆后台管线因此同受观测——
    不需要在各调用路径手工埋点。``run_inline = True`` 让增量跑在事件
    循环上（与 Metrics 同源的单循环安全假设：dict 增量足够便宜）。

    观测绝不打断调用路径：usage 缺失（provider 未回报）或结构意外都
    降级为"按无用量计次"——调用次数恒计，token 有多少记多少，绝不倒推
    估算。profile label 反映**调用方的档位意图**——fast 档未配置时回落
    主力配置的调用仍标 ``fast``（与 build_llm 的回退语义一致）。
    """

    run_inline = True

    def __init__(self, profile: str, metrics: LlmMetrics = LLM_METRICS) -> None:
        if profile not in LLM_PROFILES:
            raise ValueError(f"unknown llm profile {profile!r}; expected {LLM_PROFILES}")
        self._profile = profile
        self._metrics = metrics

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        # 失败调用同样计次（账本 X6，2026-11-22）：langchain 失败走
        # on_llm_error——只实现 on_llm_end 时故障期观测面全零，与
        # "调用次数恒计"的 docstring 矛盾。token 按无用量记 0。
        self._metrics.observe(self._profile, 0, 0)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        # 提取失败只降级 token 记录（按无用量计次），调用次数恒计——
        # 结构意外也不该让观测面漏掉"这次调用发生过"。
        usage: dict[str, Any] = {}
        try:
            # generation 是联合类型（Generation/ChatGeneration/chunk）——
            # message 与 usage_metadata 都经 getattr 取（字符串属性名不做
            # 静态检查；缺失时落入 except 分支按无用量计次）。
            generation = response.generations[0][0]
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
        except Exception:
            logger.debug("llm: token 用量提取失败（按无用量计次）", exc_info=True)
        self._metrics.observe(
            self._profile,
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
        )


def build_llm(settings: Settings, profile: str = "main") -> ChatOpenAI:
    """根据已校验的 settings 构建对话模型。

    ``profile="fast"`` 时使用 ``LLM_FAST_*`` 配置；未配置（base_url 与
    model 任一为空）则回落主力配置，不报错。``LLM_API_KEY`` 优先；
    快档未单独配 key 时共用主力 key（同一 provider 双档的常见形态）。

    ``LLM_API_KEY`` 未设置时，客户端回退到环境中的 ``OPENAI_API_KEY``
    （langchain-openai 的标准回退）。如果两者都没有，``ChatOpenAI`` 会在
    构造时抛错——我们把它转换成可操作的 ``SettingsError``，而不是泄漏
    原始的 ``openai.OpenAIError``。
    """
    if profile == "fast" and settings.llm_fast.is_configured:
        fast = settings.llm_fast
        model = fast.model
        base_url = fast.base_url
        fast_key = fast.api_key.get_secret_value().strip()
        main_key = settings.llm.api_key.get_secret_value().strip()
        api_key = fast_key or main_key
    else:
        if profile not in ("main", "fast"):
            raise ValueError(f"unknown llm profile {profile!r}; expected 'main' or 'fast'")
        model = settings.llm.model
        base_url = settings.llm.base_url
        api_key = settings.llm.api_key.get_secret_value().strip()
    kwargs: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        # SDK 静默重试与 ResilientLLM 包装层叠加会把 429 放大 9 倍（账本
        # X2，2026-11-22）——重试只留一层（后台管线在包装层；图执行路径
        # 不该有 SDK 内部整包重发）。
        "max_retries": 0,
        # 单请求挂钟上界（账本 X5）：SDK 默认 read=600s。
        "request_timeout": settings.llm.request_timeout_seconds,
        # 自定义 base_url 下 langchain-openai 不自动开 include_usage，
        # 流式 token 用量恒 0（账本 X7）——显式请求。
        "stream_usage": True,
    }
    if api_key:
        kwargs["api_key"] = api_key
    # 快档走工具安全子类（见类 docstring：SiliconFlow 流式工具调用的
    # 协议违规）；主档保持原生客户端，行为零变化。用量观测回调（#89）
    # 在此一处挂载——所有 profile 的全部调用形态都经同一客户端。
    client_cls: type[ChatOpenAI] = _ToolSafeStreamChatOpenAI if profile == "fast" else ChatOpenAI
    try:
        return client_cls(**kwargs, callbacks=[LlmUsageMeter(profile)])
    except OpenAIError as exc:
        raise SettingsError(
            "LLM_API_KEY is not configured and no ambient OPENAI_API_KEY is set; "
            "copy .env.example to .env, set LLM_API_KEY, then retry"
        ) from exc


def _is_transient_llm_error(exc: BaseException) -> bool:
    """瞬时错误判定：结构化状态码优先（openai SDK 异常带 status_code），
    无状态码的连接类错误按瞬时处理（账本 X4 的收紧面，与
    tool_resilience.classify_tool_error 的裸子串问题同源）。"""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 429) or status >= 500
    return True


class ResilientLLM:
    """鸭子类型包装：并发限流 + 瞬时错误重试 + 可选主力回退。

    面向后台管线（``ainvoke`` 单消息列表直答），不进 langchain
    ``BaseChatModel`` 继承树——图执行路径不使用它。

    - ``max_concurrency``：信号量限流，尊重免费档并发配额；
    - ``max_retries`` / ``base_delay``：瞬时错误（429/超时）指数退避重试；
    - ``fallback``：重试耗尽后的主力模型；为 None 时原样抛出最后一次错误。
    """

    def __init__(
        self,
        primary: Any,
        fallback: Any | None = None,
        max_retries: int = 2,
        base_delay: float = 1.0,
        max_concurrency: int = 2,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if base_delay < 0:
            raise ValueError(f"base_delay must be >= 0, got {base_delay}")
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        self._primary = primary
        self._fallback = fallback
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def ainvoke(self, messages: Any) -> Any:
        attempts = self._max_retries + 1
        last_error: BaseException | None = None
        for attempt in range(attempts):
            try:
                async with self._semaphore:
                    return await self._primary.ainvoke(messages)
            except Exception as exc:
                last_error = exc
                # 确定性错误不烧重试（账本 X4，2026-11-22）：400/401 等
                # 4xx 重试只会重发同样的非法输入——直接走回退/抛出。
                # 瞬时判定见 _is_transient_llm_error（结构化状态码优先）。
                if not _is_transient_llm_error(exc) or attempt >= attempts - 1:
                    break
                delay = self._base_delay * (2**attempt)
                logger.warning(
                    "llm: 快速档调用失败（第 %d/%d 次），%.1fs 后重试: %s",
                    attempt + 1,
                    attempts,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)
        if self._fallback is not None:
            logger.warning("llm: 快速档重试耗尽，回退主力模型")
            return await self._fallback.ainvoke(messages)
        assert last_error is not None
        raise last_error
