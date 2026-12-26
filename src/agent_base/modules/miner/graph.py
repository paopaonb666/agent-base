"""miner 模块的图构建（ADR-014）：scope → discover → extract → merge → report。

线性五节点拓扑：抽取扇出内联在 extract 节点里（有界并发 gather），
外层图恒定 5 个节点步，recursion_limit 不随候选数膨胀。幂等续跑的
保证在节点内（extract 跳过 done 候选），不在图拓扑上——进程崩溃后
``astream(None, config)`` 从最后 checkpoint 重放未完成节点即可。
"""

from __future__ import annotations

from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from agent_base.core.contracts import Graph, ModuleContext
from agent_base.core.langgraph_compat import with_config_context
from agent_base.modules.miner.state import MinerState


def build_miner_graph(ctx: ModuleContext) -> Graph:
    """构建并编译 miner 图（以 name="miner" 编译）。"""
    from agent_base.modules.miner.nodes_discover import make_discover_node
    from agent_base.modules.miner.nodes_extract import make_extract_node
    from agent_base.modules.miner.nodes_merge import make_merge_node
    from agent_base.modules.miner.nodes_report import make_report_node
    from agent_base.modules.miner.nodes_scope import make_scope_node

    graph = StateGraph(MinerState)
    # add_node 的重载只认内联闭包的字面类型；工厂返回的节点函数是
    # NodeFn 别名，在此边界显式收窄（与 planner/graph.py 同款边界处理）。
    for name, make in (
        ("scope", make_scope_node),
        ("discover", make_discover_node),
        ("extract", make_extract_node),
        ("merge", make_merge_node),
        ("report", make_report_node),
    ):
        graph.add_node(name, cast(Any, with_config_context(make(ctx))))
    graph.add_edge(START, "scope")
    graph.add_edge("scope", "discover")
    graph.add_edge("discover", "extract")
    graph.add_edge("extract", "merge")
    graph.add_edge("merge", "report")
    graph.add_edge("report", END)
    return graph.compile(checkpointer=ctx.checkpointer, name="miner")
