"""装配运行时：加载模块、构建 LLM、接线状态与工具。

这是 config / registry / llm / memory / tools 与各入口之间的薄“接线”层。
它不包含业务逻辑——只负责组合基座所拥有的各个部件，并把一个就绪的
运行时交给 CLI / 服务器。

阶段 3 新增：checkpointer（``extensions/memory``）与共享工具池
（``core/tools``）在此装配，并流入每个模块的 ``ModuleContext``。
``create_runtime`` 之所以是异步的，是因为 mysql checkpointer 会绑定到
调用它的事件循环。

M1（工具库）新增：``TOOLKIT_ENABLED`` 选中的基座内置工具在装配进池，
与模块工具共用重名检查与超时包装。

阶段 4 新增：保留的模块名 ``supervisor`` 会构建一个 supervisor 图
（``extensions/collab``），把每个已注册的模块编排为 sub-agent。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from agent_base.core.config import Settings
from agent_base.core.contracts import AgentModule, Graph, MemoryServicePort, ModuleContext
from agent_base.core.llm import ResilientLLM, build_llm
from agent_base.core.memory_plugin import build_memory_plugin
from agent_base.core.registry import RegistryError, load_modules
from agent_base.core.storage import CoreStore, build_core_store
from agent_base.core.tool_fewshot import build_tool_fewshot
from agent_base.core.tool_resilience import ToolResilience
from agent_base.core.tool_routing import build_tool_embedder, build_tool_router
from agent_base.core.tools import build_tool_pool
from agent_base.extensions.filestore import UploadedFileStore, build_uploaded_file_store
from agent_base.extensions.memory import build_checkpointer, close_checkpointer
from agent_base.extensions.redissvc import RedisService
from agent_base.extensions.toollog import ToolCallRecorder, build_tool_call_recorder
from agent_base.tools.mcp import load_mcp_tools
from agent_base.tools.registry import build_toolkit_tools, toolkit_tiers, toolkit_timeouts

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.extensions.logqueue import LogQueueForwarder

# 保留的模块名：不构建单个模块的图，而是在所有已加载模块之上构建
# supervisor 图（阶段 4）。
SUPERVISOR_MODULE = "supervisor"

logger = logging.getLogger(__name__)


class UnknownModuleError(KeyError):
    """请求的模块不在 AGENT_MODULES 清单中（入口层据此给出友好报错）。"""


def validate_module_names(modules: dict[str, AgentModule]) -> None:
    """启动时的清单完整性检查：supervisor 是保留名，不能被业务模块占用。"""
    if SUPERVISOR_MODULE in modules:
        raise RegistryError(
            f"module name {SUPERVISOR_MODULE!r} is reserved for the multi-agent "
            "supervisor; rename the module"
        )


@dataclass
class AgentRuntime:
    """一个装配完毕的运行时：settings + llm + modules + state + tools。"""

    settings: Settings
    llm: BaseChatModel
    modules: dict[str, AgentModule]
    tools: list[BaseTool] = field(default_factory=list)
    checkpointer: BaseCheckpointSaver[Any] | None = None
    tool_recorder: ToolCallRecorder | None = None
    file_store: UploadedFileStore | None = None
    # Redis 共享状态服务（ADR-012）：None = 未启用（REDIS_ENABLED=false，
    # 治理状态全部回退进程内实现）；启用即承诺——装配失败直接终止启动。
    redis: RedisService | None = None
    # 日志外送队列（ADR-015）：None 表示未启用（LOG_QUEUE_ENABLED=false，
    # 不导入 aio-pika、不起线程）。它是进程级资源，不随快档视图复制。
    log_queue: LogQueueForwarder | None = None
    # 任务队列/事件总线发布端（ADR-017，WP3）：None 表示未启用
    # （TASK_QUEUE_ENABLED=false，不导入 aio-pika）；启用后懒连接、失败回退。
    task_queue: Any = None
    # 韧性层（ADR-009）：黑名单/重试/结构化参数反馈；始终装配（保守
    # 默认），各开关在 ToolkitSettings 韧性节。
    tool_resilience: ToolResilience | None = None
    # 向量工具路由（ADR-010）：None = 未启用/降级；/health 可观测其状态。
    tool_router: Any = None
    # 工具 few-shot（ADR-011）：None = 未启用/无 embedder，零注入。
    tool_fewshot: Any = None
    # 记忆服务端口（M6）：None = 未启用；模块通过 ModuleContext.memory 取用。
    # 0.3.0 起由可选的记忆发行包实现（entry point 发现），基座不 import 它。
    memory: MemoryServicePort | None = None
    # 会话索引存储（S1）：thread_index 表的后端（跟随 checkpointer 后端）。
    # 由基座自己拥有——MEMORY_ENABLED=false 时仍提供线程属主数据面，
    # 也不再依赖记忆包是否安装。
    thread_index: CoreStore | None = None
    # 计划快照存储（M10）：plan_snapshots 表的后端（同为基座自有存储）；
    # planner 图写入，plan 检查端点读取。
    plan_store: CoreStore | None = None
    # 共享 MySQL 连接池（WP2 条目 1）：mysql 后端下由运行时持有并注入各
    # store（core / toollog / memory / filestore），由运行时统一关闭。
    mysql_pool: Any = None
    _graphs: dict[str, Graph] = field(default_factory=dict, repr=False)
    _supervisor: Graph | None = field(default=None, repr=False)
    # 快档视图缓存（成本治理 T1.2）：profile -> 共享状态的运行时副本。
    _profile_views: dict[str, AgentRuntime] = field(default_factory=dict, repr=False)

    def profile_view(self, profile: str) -> AgentRuntime | None:
        """同状态、不同模型的运行时视图（成本治理 T1.2：Tier 1/2 分流）。

        ``profile="main"`` 返回自身；``"fast"`` 在 ``LLM_FAST_*`` 已配置时
        返回共享 checkpointer/memory/tools 的轻量副本（仅 llm 与图缓存
        独立——线程历史跨档连续，同一 checkpointer 键空间）；未配置返回
        None（调用方显式 400，不静默降级——对齐 planner 503 的哲学）。
        """
        if profile == "main":
            return self
        if profile != "fast":
            raise ValueError(f"unknown llm profile {profile!r}; expected 'main' or 'fast'")
        cached = self._profile_views.get(profile)
        if cached is not None:
            return cached
        if not self.settings.llm_fast.is_configured:
            return None
        view = AgentRuntime(
            settings=self.settings,
            llm=build_llm(self.settings, profile="fast"),
            modules=self.modules,
            tools=self.tools,
            checkpointer=self.checkpointer,
            tool_recorder=self.tool_recorder,
            file_store=self.file_store,
            redis=self.redis,
            task_queue=self.task_queue,
            memory=self.memory,
            thread_index=self.thread_index,
            plan_store=self.plan_store,
            mysql_pool=self.mysql_pool,
            tool_resilience=self.tool_resilience,
            tool_router=self.tool_router,
            tool_fewshot=self.tool_fewshot,
        )
        self._profile_views[profile] = view
        return view

    def context(self) -> ModuleContext:
        """交给每个模块的 ``build_graph`` 的 ``ModuleContext``。"""
        return ModuleContext(
            settings=self.settings,
            llm=self.llm,
            checkpointer=self.checkpointer,
            tools=self.tools,
            memory=self.memory,
            plan_store=self.plan_store,
            tool_resilience=self.tool_resilience,
            tool_router=self.tool_router,
            tool_fewshot=self.tool_fewshot,
        )

    def graph(self, module_name: str) -> Graph:
        """构建（并编译）指定模块的图；编译结果按模块缓存。

        server 的每个请求都会调用这里——不缓存的话每次请求都要重新
        bind_tools + compile。``supervisor`` 是保留名：它返回编排所有
        已注册模块的多 Agent supervisor 图（同样缓存，阶段 4）。
        """
        if module_name == SUPERVISOR_MODULE:
            return self.supervisor_graph()
        cached = self._graphs.get(module_name)
        if cached is not None:
            return cached
        try:
            module = self.modules[module_name]
        except KeyError:
            available = ", ".join([*sorted(self.modules), SUPERVISOR_MODULE]) or "(none)"
            raise UnknownModuleError(
                f"module {module_name!r} is not enabled; "
                f"available: {available}. Add it to AGENT_MODULES."
            ) from None
        graph = module.build_graph(self.context())
        self._graphs[module_name] = graph
        return graph

    def supervisor_graph(self) -> Graph:
        """惰性地在所有已注册模块之上构建 supervisor 图。"""
        if self._supervisor is None:
            # 延迟导入：扩展可能会增多；core 不应在模块加载时依赖
            # 每个扩展的导入图。
            from agent_base.extensions.collab import build_supervisor_graph

            self._supervisor = build_supervisor_graph(self.context(), self.modules)
        return self._supervisor

    async def close(self) -> None:
        """释放运行时持有的资源（checkpointer 连接、审计写线程等）。"""
        if self.checkpointer is not None:
            await close_checkpointer(self.checkpointer)
        if self.tool_recorder is not None and hasattr(self.tool_recorder, "aclose"):
            await self.tool_recorder.aclose()
        if self.file_store is not None and hasattr(self.file_store, "aclose"):
            await self.file_store.aclose()
        if self.redis is not None:
            await self.redis.aclose()
        if self.memory is not None:
            await self.memory.aclose()
        # 基座存储与记忆存储相互独立（0.3.0）：两个都要关，不能 elif。
        if self.thread_index is not None:
            await self.thread_index.aclose()
        # 共享 MySQL 池最后关（各 store 的 aclose 对注入池不重复关闭）。
        if self.mysql_pool is not None:
            from agent_base.core.storage.mysql_pool import close_pool

            await close_pool(self.mysql_pool)
        # 日志外送队列放最后关：其他组件关闭时打的日志仍能被外送。
        if self.log_queue is not None:
            await self.log_queue.aclose()
        if self.task_queue is not None and hasattr(self.task_queue, "close"):
            await self.task_queue.close()


async def create_runtime(settings: Settings | None = None) -> AgentRuntime:
    """根据 settings（或默认值）创建运行时；配置错误时快速失败。

    必须在将要执行这些图的事件循环中运行（mysql checkpointer 会把
    aiomysql 连接绑定到调用它的循环）。
    """
    resolved = settings if settings is not None else Settings()
    resolved.ensure_production_ready()
    llm = build_llm(resolved)
    modules = load_modules(resolved.agent_modules, packages=resolved.agent_module_packages)
    validate_module_names(modules)
    checkpointer = await build_checkpointer(resolved)
    # 共享 MySQL 连接池（WP2 条目 1）：mysql 后端下建一个池注入各 store；
    # 建池失败不阻塞启动（各 store 回退自建池，与既有行为一致）。
    shared_pool: Any = None
    if resolved.checkpointer.backend == "mysql":
        from agent_base.core.storage.mysql_pool import create_pool, resolve_shared_pool_size

        try:
            from pymysql.constants import CLIENT  # type: ignore[import-untyped]

            shared_pool = await create_pool(
                resolved,
                component="shared",
                maxsize=resolve_shared_pool_size(resolved),
                # 共享池注入 CoreMysqlStore：必须保留 FOUND_ROWS，否则同值
                # UPDATE 的 rowcount=0 会被误判为节点不存在（路由 404）。
                client_flag=CLIENT.FOUND_ROWS,
            )
        except Exception:
            logger.warning("mysql pool: 共享池创建失败，各组件回退自建池", exc_info=True)
            shared_pool = None
    file_store = await build_uploaded_file_store(resolved, pool=shared_pool)
    # Redis 共享状态服务（ADR-012）：启用即承诺——不可达直接终止启动
    # （治理状态假共享比不可用更危险）；REDIS_ENABLED=false 时为 None，
    # 各消费方回退进程内实现。
    redis_service = await RedisService.create(resolved.redis) if resolved.redis.enabled else None
    # 日志外送队列（ADR-015）：默认关闭即 None（不导入 aio-pika、不起线程）。
    # 与 Redis 相反，启用后连不上 RabbitMQ **不**阻塞启动——日志是旁路
    # 数据，后台线程自动重连，/health 报 error 让它可见。处理器在入口的
    # setup_logging 里挂到 root logger 上。
    from agent_base.extensions.logqueue import build_log_queue

    log_queue = build_log_queue(resolved.log_queue)
    # 任务队列/事件总线（ADR-017，WP3）：默认关闭即 None（不导入 aio-pika）；
    # 启用后懒连接，发布失败由调用方回退进程内执行。
    from agent_base.extensions.taskqueue import build_task_queue

    task_queue = build_task_queue(resolved.task_queue)
    # 基座自有存储（S1/M10）：线程索引与计划快照的数据面由基座自己拥有，
    # 不随 MEMORY_ENABLED 关闭，也不依赖记忆包是否安装。装配失败只降级
    # （这两张表是体验增强面，不阻塞服务启动）。
    try:
        core_store = await build_core_store(resolved, pool=shared_pool)
    except Exception:
        logger.warning("core store: 装配失败（线程索引/计划快照降级为不可用）", exc_info=True)
        core_store = None
    # 快档侧（成本治理）：LLM_FAST_* 已配置且非 all_main 时，为形成管线
    # 装配限流回退包装（抽取/画像/摘要走它，整合裁决按 profile 决定）。
    # 组合根接线而非 memory 自建——memory 不在运行时依赖 core.llm。
    fast_llm = None
    if (
        resolved.memory.enabled
        and resolved.memory.pipeline_profile != "all_main"
        and resolved.llm_fast.is_configured
    ):
        fast_llm = ResilientLLM(
            primary=build_llm(resolved, profile="fast"),
            fallback=llm,
            # 全局上限与快档覆盖取较小值（WP2 条目 90）：尊重供应商配额。
            max_concurrency=min(
                resolved.llm_fast.concurrency,
                resolved.llm.max_concurrency,
            ),
        )
    # 记忆服务（M6）经 entry point 发现（0.3.0 拆分）：基座源码不 import
    # 记忆包；MEMORY_ENABLED=true 而发行包缺失时 fail-fast 提示安装。
    plugin = await build_memory_plugin(
        settings=resolved,
        llm=llm,
        fast_llm=fast_llm,
        redis=redis_service,
        mysql_pool=shared_pool,
    )
    memory_service = plugin.service if plugin is not None else None
    # 工具库的内置工具按 TOOLKIT_ENABLED 装配后并入共享池（模块工具在
    # 前，工具库在后）；重名在任何一侧发生都会快速失败。注册表声明的
    # per-tool 超时在这里下发给池；审计记录器挂上收口，全量落库。
    recorder = build_tool_call_recorder(resolved, pool=shared_pool)
    toolkit = build_toolkit_tools(resolved)
    extra_tools: list[BaseTool] = list(toolkit)
    if plugin is not None:
        # 记忆工具（M6e）由插件随服务一起返回；与模块/工具库工具同样受
        # 超时包装与审计收口。
        extra_tools.extend(plugin.tools)
    # MCP 工具来源（可选 extras）：MCP_ENABLED=true 时把外部 MCP Server
    # 的工具并入池——超时包装 / 审计收口 / 重名快速失败与基座工具同规。
    # 未启用时返回空列表（零解析零导入），装配路径保持不变。
    mcp_tools = await load_mcp_tools(resolved)
    extra_tools.extend(mcp_tools)
    # 分层（ADR-010）：TOOLKIT 声明优先；MCP 工具一律 advanced——
    # "几百个工具参与路由"的场景正是 MCP 接入。未列名者池内默认 basic。
    tiers = {**toolkit_tiers(resolved), **{t.name: "advanced" for t in mcp_tools}}
    # 韧性层（ADR-009）：始终装配（保守默认：重试瞬时错误 1 次、连续
    # 失败 3 次冷却 60s）；各阈值经 TOOL_* 环境变量调校或关闭。
    resilience = ToolResilience.from_settings(resolved.toolkit)
    tools = build_tool_pool(
        modules,
        timeout=resolved.tool_timeout_seconds,
        extra_tools=extra_tools,
        timeouts=toolkit_timeouts(resolved),
        recorder=recorder,
        resilience=resilience,
        tiers=tiers,
    )
    # 路由与 few-shot（ADR-010/011）：共享一个嵌入提供方（懒降级，记忆
    # 包缺席/未配 key 都安静退回"不启用"）；未启用时两者均为 None，
    # 图工厂保持建图时全量绑定的快路径，行为零变化。
    embedder = (
        build_tool_embedder(resolved, redis=redis_service)
        if (resolved.toolkit.routing_enabled or resolved.toolkit.fewshot_enabled)
        else None
    )
    router = build_tool_router(
        tools, settings=resolved, registry=resilience.registry, embedder=embedder
    )
    fewshot = build_tool_fewshot(resolved, embedder=embedder)
    return AgentRuntime(
        settings=resolved,
        llm=llm,
        modules=modules,
        tools=tools,
        checkpointer=checkpointer,
        tool_recorder=recorder,
        file_store=file_store,
        redis=redis_service,
        log_queue=log_queue,
        task_queue=task_queue,
        memory=memory_service,
        thread_index=core_store,
        plan_store=core_store,
        mysql_pool=shared_pool,
        tool_resilience=resilience,
        tool_router=router,
        tool_fewshot=fewshot,
    )
