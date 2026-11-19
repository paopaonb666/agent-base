"""miner 模块契约、注册表与装配测试（module-guide 检查清单）。"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from agent_base.core.bootstrap import AgentRuntime
from agent_base.core.config import Settings
from agent_base.core.registry import load_modules
from agent_base.entrypoints.server import create_app
from agent_base.modules.chat.module import ChatModule
from agent_base.modules.miner.module import module as miner_module
from fakes import ScriptedChatModel


def test_contract_manifest_shape() -> None:
    """module-guide 步骤 2：__init__ 暴露 module，契约四件套齐备。"""
    assert miner_module.name == "miner"
    assert isinstance(miner_module.description, str) and miner_module.description
    assert callable(miner_module.build_graph)
    assert callable(miner_module.get_tools)
    assert miner_module.get_tools() == []  # 复用共享池


def test_registry_loads_miner_by_name() -> None:
    modules = load_modules(["miner"])
    assert modules["miner"].name == "miner"


def test_registry_rejects_supervisor_style_conflicts() -> None:
    # 名字即契约：模块名与目录名一致由 load_modules 把守，这里验证
    # miner 能与既有模块共存加载（无名字冲突）。
    modules = load_modules(["chat", "miner"])
    assert set(modules) == {"chat", "miner"}


def test_runtime_assembles_and_compiles_miner_graph(tmp_path: Any) -> None:
    """create_runtime 同构装配：miner 图可编译（MCP 关闭态）。"""
    runtime = AgentRuntime(
        settings=Settings(
            _env_file=None,
            llm_api_key="sk-test",
            memory_enabled=False,
            agent_modules=["chat", "miner"],
            miner_artifact_dir=str(tmp_path / "artifacts"),
        ),
        llm=ScriptedChatModel([]),
        modules={"chat": ChatModule(), "miner": miner_module},
        tools=[],
        checkpointer=InMemorySaver(),
    )
    graph = runtime.graph("miner")
    assert graph is not None


def test_miner_appears_in_modules_endpoint() -> None:
    """/v1/modules 拉取的模块清单含 miner（前端模块下拉的数据源）。"""
    runtime = AgentRuntime(
        settings=Settings(_env_file=None, llm_api_key="sk-test", memory_enabled=False),
        llm=ScriptedChatModel([]),
        modules={"miner": miner_module},
        tools=[],
        checkpointer=None,
    )
    with TestClient(create_app(runtime=runtime)) as client:
        resp = client.get("/v1/modules")
        assert resp.status_code == 200
        assert "miner" in resp.text
