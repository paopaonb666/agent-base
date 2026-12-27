"""记忆管线 WP3 优化（条目 95/96）的测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from agent_base.core.config import Settings
from agent_base_memory.service import MemoryService
from agent_base_memory.store import MemoryMemoryStore
from fakes import HashEmbedding, ScriptedChatModel


class CountingEmbedding(HashEmbedding):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        self.calls.append(list(texts))
        return await super().embed(texts)


class SlowChatModel(BaseChatModel):
    """按 prompt 关键字返回固定结果；记录并发峰值并可注入失败。"""

    _active: int = PrivateAttr(default=0)
    _max_active: int = PrivateAttr(default=0)
    _calls: list[str] = PrivateAttr(default_factory=list)
    _fail_on: str = PrivateAttr(default="")
    _delay: float = PrivateAttr(default=0.05)

    def __init__(self, *, fail_on: str = "", delay: float = 0.05, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fail_on = fail_on
        self._delay = delay

    @property
    def _llm_type(self) -> str:
        return "slow-fake"

    @property
    def max_active(self) -> int:
        return self._max_active

    @property
    def calls(self) -> list[str]:
        return self._calls

    def _respond(self, messages: list[BaseMessage]) -> str:
        prompt = str(messages[0].content)
        if "记忆抽取器" in prompt:
            return json.dumps(
                [{"content": "事实一", "kind": "semantic", "salience": 0.7}], ensure_ascii=False
            )
        if "记忆整合器" in prompt:
            return json.dumps([{"index": 0, "op": "ADD", "content": "事实一"}], ensure_ascii=False)
        if "用户画像维护器" in prompt:
            return json.dumps({"偏好": ["简洁"]}, ensure_ascii=False)
        if "会话摘要器" in prompt:
            return "摘要内容"
        return "{}"

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = str(messages[0].content)
        self._calls.append(prompt)
        self._active += 1
        self._max_active = max(self._max_active, self._active)
        try:
            if "用户画像维护器" in prompt and self._fail_on == "profile":
                raise RuntimeError("profile boom")
            if "会话摘要器" in prompt and self._fail_on == "summary":
                raise RuntimeError("summary boom")
            if "用户画像维护器" in prompt or "会话摘要器" in prompt:
                await asyncio.sleep(self._delay)
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=self._respond(messages)))]
            )
        finally:
            self._active -= 1

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._respond(messages)))]
        )


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "memory_capture_enabled": True,
        "memory_profile_enabled": True,
        "memory_summary_enabled": True,
        "memory_summary_trigger_messages": 1,
        "memory_summary_min_new_messages": 1,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _service(model: Any, embedder: Any) -> MemoryService:
    return MemoryService(
        store=MemoryMemoryStore(),
        embedder=embedder,
        settings=_settings(),
        llm=model,
    )


async def test_consolidate_batch_embeds_candidates_once() -> None:
    model = ScriptedChatModel(
        [
            AIMessage(
                content=json.dumps(
                    [{"content": "事实一", "kind": "semantic", "salience": 0.7}],
                    ensure_ascii=False,
                )
            ),
            AIMessage(content=json.dumps([{"index": 0, "op": "NONE"}], ensure_ascii=False)),
        ]
    )
    embedder = CountingEmbedding()
    service = _service(model, embedder)
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="事实一")],
    )
    assert detail is not None and detail["candidates"] == 1
    assert embedder.calls == [["事实一"]]


async def test_search_many_embeds_queries_once() -> None:
    embedder = CountingEmbedding()
    service = _service(ScriptedChatModel([]), embedder)
    results = await service.search_many(
        user_id="u", agent_id="chat", queries=["甲", "乙", "丙"], use_rerank=False
    )
    assert len(results) == 3
    assert embedder.calls == [["甲", "乙", "丙"]]


async def test_search_embed_query_false_does_not_embed_downstream() -> None:
    embedder = CountingEmbedding()
    service = _service(ScriptedChatModel([]), embedder)
    await service.add_memory(user_id="u", agent_id="chat", content="事实一")
    embedder.calls.clear()
    results = await service.search(
        user_id="u",
        agent_id="chat",
        query="事实一",
        use_rerank=False,
        embed_query=False,
    )
    assert results
    assert embedder.calls == []


async def test_capture_turn_runs_profile_and_summary_in_parallel() -> None:
    model = SlowChatModel()
    service = _service(model, HashEmbedding())
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="事实一")],
    )
    assert detail is not None
    assert detail["profile_updated"] is True
    assert detail["summary_updated"] is True
    assert model.max_active >= 2, "画像合并与滚动摘要未并行执行"
    ops = [op.op for op in await service.store.list_ops()]
    assert ops == ["summary", "profile", "consolidate", "extract"]


async def test_capture_turn_profile_failure_does_not_block_summary() -> None:
    model = SlowChatModel(fail_on="profile")
    service = _service(model, HashEmbedding())
    detail = await service.capture_turn(
        user_id="u",
        agent_id="chat",
        thread_id="chat:t",
        messages=[HumanMessage(content="事实一")],
    )
    assert detail is not None
    assert detail["profile_updated"] is False
    assert detail["summary_updated"] is True
    statuses = {op.op: op.status for op in await service.store.list_ops()}
    assert statuses["profile"] == "error"
    assert statuses["summary"] == "ok"
