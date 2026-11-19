"""miner 模块的 AgentModule 契约实现（ADR-014）。"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from agent_base.core.contracts import Graph, ModuleContext
from agent_base.modules.miner.graph import build_miner_graph


class MinerModule:
    """数据挖掘管线模块（ADR-014）：规划→发现→抽取→合并→报告。

    结构化实体挖掘专用——与 chat 的 ReAct 循环本质不同：搜索摘要只进
    抽取通道，产出是 CSV/JSON/Markdown 产物而不是对话文本；抽取扇出
    有界并发、逐候选幂等，长任务可断点续跑。
    """

    name = "miner"
    description = "把挖掘目标转化为结构化数据集（发现→抽取→去重→产物导出）"

    def build_graph(self, ctx: ModuleContext) -> Graph:
        return build_miner_graph(ctx)

    def get_tools(self) -> list[BaseTool]:
        # 复用共享工具池（web_search / web_fetch[MCP]）；本模块不贡献私有工具。
        return []


module = MinerModule()
