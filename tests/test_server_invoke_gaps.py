"""invoke 主链路缺陷猎捕回归锁（批次 1，2026-11-22，账本 C3-C9）。

七条点查全部来自全新上下文对抗审查的 E2E 验证后转正：

- C3 pending 审批线程上普通 invoke 静默覆盖审批 → 悬空 ``ai(tool_calls)``
  落树与 checkpointer，该分支此后每轮 400；
- C4 非属主 invoke 在 404 前已 ``bind_thread`` → 属主删线程级联删除他人文件；
- C5 regenerate 不带 ``parent_node_id`` 时挖掘轮误路由 chat 图（0 plan 事件
  ——正是路由块注释宣称要防的失败模式）；
- C6 多模态 human 节点的路由原文是 JSON dump（含 base64 blob 进正则扫描）；
- C7 树写入失败（400/503/异常）后僵尸索引行（幽灵线程立即出现在列表）；
- C8 重复附件 id 导致重复注入（全文 ×2 / 图片 base64 块 ×2）；
- C9 regenerate 忽略 message 却注入新携带的 attachments。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.storage import CoreMemoryStore
from agent_base.core.storage.models import MessageNode
from agent_base.entrypoints.server import create_app
from agent_base.extensions.filestore import build_uploaded_file_store
from agent_base.modules.chat.module import ChatModule
from agent_base.modules.miner.module import module as miner_module
from fakes import ScriptedChatModel

ALICE = {"X-User-Id": "alice"}
BOB = {"X-User-Id": "bob"}

_MINING_GOAL = "挖掘我国的所有万人领军专家，姓名 单位 入选年份 研究领域 职务 导师等"


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {"llm_api_key": "sk-test"}
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _frames(raw: str) -> list[dict[str, Any]]:
    return [
        {
            "event": block.split("\n")[0].removeprefix("event: "),
            **json.loads(block.split("\n")[1].removeprefix("data: ")),
        }
        for block in raw.strip().split("\n\n")
    ]


def _tool_call_msg() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "risky_tool", "args": {"x": 1}, "id": "call_1", "type": "tool_call"}],
    )


@tool
def risky_tool(x: int) -> str:
    """测试用的可审批工具。"""
    return f"executed:{x}"


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """假搜索工具。"""
    return "[1] 张三入选\n    URL: https://a.edu/x\n    摘要: 结果"


@tool
def web_fetch(url: str, max_length: int = 5000) -> str:
    """假抓取工具。"""
    return "正文：张三 2018 年入选，教授"


def _structured(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


_MINER_REPLIES = [
    _structured("SeedPlan", {"queries": ["名单"], "focus": ""}),
    _structured(
        "CandidateList",
        {"candidates": [{"name": "张三", "unit": "清华", "source_url": "https://a.edu/x"}]},
    ),
    _structured("RecordDraft", {"name": "张三", "year": "2018", "confidence": "高"}),
]


def _runtime(
    replies: list[AIMessage],
    *,
    thread_index: bool = False,
    file_store: bool = False,
    settings: Settings | None = None,
) -> AgentRuntime:
    file_store_obj = None
    if file_store:
        file_store_obj = asyncio.run(build_uploaded_file_store(Settings(_env_file=None)))
    return AgentRuntime(
        settings=settings or _settings(),
        llm=ScriptedChatModel(replies),
        modules={"chat": ChatModule()},
        tools=[],
        checkpointer=InMemorySaver(),
        thread_index=CoreMemoryStore() if thread_index else None,
        file_store=file_store_obj,
    )


def _upload(client: TestClient, filename: str, payload: bytes, headers: dict[str, str]) -> str:
    resp = client.post(
        "/v1/agents/chat/files",
        files={"file": (filename, payload, "text/plain")},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["file_id"]


# ─────────────────────────── C3：审批互斥 ───────────────────────────


def test_invoke_on_pending_approval_thread_409() -> None:
    """C3：pending interrupt 在席时普通 invoke 必须 409（与 resume 对称）。

    修复前：200 正常开流，审批 pending 被物化覆盖丢弃，state 变为
    [human, ai(tool_calls), human, ai]——悬空序列落树与 checkpointer，
    该分支此后每轮物化重放非法序列（对真实 provider 是永久 400）。
    """
    model = ScriptedChatModel([_tool_call_msg(), AIMessage(content="已执行")])
    runtime = AgentRuntime(
        settings=_settings(tool_approval_enabled=True, tool_approval_tools="risky_tool"),
        llm=model,
        modules={"chat": ChatModule()},
        tools=[risky_tool],
        checkpointer=InMemorySaver(),
    )
    with TestClient(create_app(runtime=runtime)) as client:
        first = client.post("/v1/agents/chat/invoke", json={"message": "go"})
        assert first.status_code == 200
        thread_id = next(
            e["thread_id"] for e in _frames(first.text) if e["event"] == "approval_request"
        )
        second = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "换个话题", "thread_id": thread_id},
        )
        assert second.status_code == 409, f"期望 409，实际 {second.status_code}"


# ─────────────────────────── C4：bind 时序 ───────────────────────────


def test_non_owner_invoke_does_not_bind_attachments() -> None:
    """C4：非属主 invoke 404 时不得留下附件绑定副作用。

    修复前：bind_thread 先于 claim——bob 收到 404 但文件已被绑到 alice
    线程；alice 删线程即级联删除 bob 的文件（跨用户数据破坏链）。
    """
    runtime = _runtime([AIMessage(content="回复一")], thread_index=True, file_store=True)
    with TestClient(create_app(runtime=runtime)) as client:
        first = client.post("/v1/agents/chat/invoke", json={"message": "第一问"}, headers=ALICE)
        assert first.status_code == 200
        thread_id = next(e["thread_id"] for e in _frames(first.text) if e["event"] == "done")
        file_id = _upload(client, "bob-note.txt", "bob 的文档".encode(), BOB)
        # bob 对 alice 线程 invoke：claim 属主不符 → 404。
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "看附件", "thread_id": thread_id, "attachments": [file_id]},
            headers=BOB,
        )
        assert resp.status_code == 404, f"期望 404，实际 {resp.status_code}"
        # 副作用断言：alice 删线程后 bob 的文件必须仍然可访问。
        deleted = client.delete(f"/v1/agents/chat/threads/{thread_id}", headers=ALICE)
        assert deleted.status_code == 200, deleted.text
        raw = client.get(f"/v1/agents/chat/files/{file_id}/raw", headers=BOB)
        assert raw.status_code == 200, "非属主 invoke 的 404 级联删除了 bob 的文件"


# ─────────────────────────── C5/C6：regenerate 路由 ───────────────────────────


def test_regenerate_without_parent_routes_mining_round(tmp_path: Any) -> None:
    """C5：regenerate 缺省（无 parent_node_id）时按指针回溯原文路由。

    挖掘轮完成后指针在 AI 叶子上；前端自然的 {"regenerate": true} 不带
    parent_node_id——修复前 routing_text 空串 → 走 chat 图（0 plan 事件）。
    """
    settings = _settings(memory_enabled=False, miner_artifact_dir=str(tmp_path / "artifacts"))
    runtime = AgentRuntime(
        settings=settings,
        llm=ScriptedChatModel([*_MINER_REPLIES, *_MINER_REPLIES]),
        modules={"chat": ChatModule(), "miner": miner_module},
        tools=[web_search, web_fetch],
        checkpointer=InMemorySaver(),
        thread_index=CoreMemoryStore(),
    )
    with TestClient(create_app(runtime=runtime)) as client:
        first = client.post(
            "/v1/agents/chat/invoke", json={"message": _MINING_GOAL, "mode": "auto"}
        )
        assert first.status_code == 200
        thread_id = next(e["thread_id"] for e in _frames(first.text) if e["event"] == "done")
        second = client.post(
            "/v1/agents/chat/invoke",
            json={"regenerate": True, "thread_id": thread_id, "message": "", "mode": "auto"},
        )
        assert second.status_code == 200, second.text
        events = _frames(second.text)
        assert any(e["event"] == "plan" for e in events), "挖掘轮重放误路由到 chat 图（C5）"


def test_regenerate_multimodal_json_not_used_as_routing_text(tmp_path: Any) -> None:
    """C6：多模态 human 节点的路由原文须经 node_text 提取，不是 JSON dump。

    tree.py:181 把多段 content 以 JSON 形态落树；修复前
    isinstance(node.content, str) 放行 JSON 串——base64 blob 里的 "csv"
    命中路由正则，纯看图消息被误路由进 miner。
    """
    settings = _settings(
        memory_enabled=False,
        miner_artifact_dir=str(tmp_path / "artifacts"),
        task_routing={"patterns": "csv"},
    )
    runtime = AgentRuntime(
        settings=settings,
        llm=ScriptedChatModel([AIMessage(content="这是图片"), *_MINER_REPLIES]),
        modules={"chat": ChatModule(), "miner": miner_module},
        tools=[web_search, web_fetch],
        checkpointer=InMemorySaver(),
        thread_index=CoreMemoryStore(),
    )
    full = "chat:regimg"
    store = runtime.thread_index
    assert store is not None
    blob = "csv" + "Q" * 80  # base64 blob 内含 "csv"（路由正则只 re.search 不解码）
    content_json = json.dumps(
        [
            {"type": "text", "text": "看这张图"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blob}"}},
        ]
    )
    node = MessageNode(
        node_id="n1",
        thread_id=full,
        parent_id=None,
        role="human",
        content=content_json,
        content_json=1,
        msg_id="m1",
        seq=0,
    )

    async def _seed() -> None:
        await store.append_node(node)
        await store.set_current_node(full, "n1")

    asyncio.run(_seed())
    with TestClient(create_app(runtime=runtime)) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={
                "regenerate": True,
                "thread_id": "regimg",
                "message": "",
                "parent_node_id": "n1",
                "mode": "auto",
            },
            headers=ALICE,
        )
        assert resp.status_code == 200, resp.text
        events = _frames(resp.text)
        assert not [e for e in events if e["event"] == "plan"], "多模态 JSON 串被当路由原文（C6）"


# ─────────────────────────── C7：僵尸索引行 ───────────────────────────


def test_regenerate_failure_does_not_leave_zombie_thread() -> None:
    """C7：树写入失败（空树 regenerate → 400）不得留下幽灵索引行。"""
    runtime = _runtime([AIMessage(content="回复")], thread_index=True)
    with TestClient(create_app(runtime=runtime)) as client:
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"regenerate": True, "thread_id": "ghost-t", "message": ""},
            headers=ALICE,
        )
        assert resp.status_code == 400, f"期望 400，实际 {resp.status_code}"
        listing = client.get("/v1/agents/chat/threads", headers=ALICE).json()
        ids = [t["thread_id"] for t in listing["threads"]]
        assert "ghost-t" not in ids, f"失败请求留下幽灵线程：{ids}"


# ─────────────────────────── C8：重复附件 ───────────────────────────


def test_duplicate_attachment_ids_injected_once() -> None:
    """C8：attachments 含重复 id 时全文只注入一次。"""
    marker = "唯一附件正文标记X8"
    runtime = _runtime([AIMessage(content="好")], thread_index=True, file_store=True)
    with TestClient(create_app(runtime=runtime)) as client:
        fid = _upload(client, "doc.txt", marker.encode(), ALICE)
        resp = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "看附件", "attachments": [fid, fid]},
            headers=ALICE,
        )
        assert resp.status_code == 200, resp.text
        model = runtime.llm
        assert isinstance(model, ScriptedChatModel)
        first_input = model.received[0]
        count = sum(
            str(getattr(m, "content", "")).count(marker)
            for m in first_input
            if getattr(m, "type", "") == "system"
        )
        assert count == 1, f"重复附件 id 注入了 {count} 次"


# ─────────────────────────── C9：regenerate 忽略新附件 ───────────────────────────


def test_regenerate_ignores_new_attachments() -> None:
    """C9：regenerate 忽略 message 的同口径下也必须忽略 attachments。"""
    runtime = _runtime(
        [AIMessage(content="回复一"), AIMessage(content="回复二")],
        thread_index=True,
        file_store=True,
    )
    with TestClient(create_app(runtime=runtime)) as client:
        fid1 = _upload(client, "one.txt", "第一附件标记A1".encode(), ALICE)
        first = client.post(
            "/v1/agents/chat/invoke",
            json={"message": "第一问", "attachments": [fid1]},
            headers=ALICE,
        )
        assert first.status_code == 200, first.text
        thread_id = next(e["thread_id"] for e in _frames(first.text) if e["event"] == "done")
        fid2 = _upload(client, "two.txt", "第二附件标记B2".encode(), ALICE)
        second = client.post(
            "/v1/agents/chat/invoke",
            json={
                "regenerate": True,
                "thread_id": thread_id,
                "message": "",
                "attachments": [fid2],
            },
            headers=ALICE,
        )
        assert second.status_code == 200, second.text
        model = runtime.llm
        assert isinstance(model, ScriptedChatModel)
        reg_input = model.received[-1]
        leaked = [
            str(getattr(m, "content", ""))
            for m in reg_input
            if getattr(m, "type", "") == "system"
            and "第二附件标记B2" in str(getattr(m, "content", ""))
        ]
        assert not leaked, "regenerate 请求携带的新附件被注入（C9）"
