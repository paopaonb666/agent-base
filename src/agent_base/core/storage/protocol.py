"""基座存储协议：线程索引、计划快照与会话消息树（与记忆子系统无关）。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.core.storage.models import MessageNode, ThreadIndex


@runtime_checkable
class ThreadIndexRepo(Protocol):
    """会话索引（thread_index 表，S1 线程作用域的数据面）。

    线程元数据自管：invoke 时 upsert（属主/模块/标题/更新时间），线程
    端点的列表与属主校验改查该表——不再全表扫描 checkpointer，也不再
    向任意用户返回全库线程列表。
    """

    async def upsert_thread_index(self, entry: ThreadIndex) -> None:
        """.. deprecated:: invoke 的属主写入走 ``claim_thread_index`` 原子
        认领（get→upsert 的两步形态在预检与写入之间有属主翻转窗口）。
        保留协议面仅为存量实现/测试兼容——新代码不得调用，退回本方法
        等于丢掉原子性（审查 F4）。"""

        ...

    async def get_thread_index(self, thread_id: str) -> ThreadIndex | None: ...

    async def list_thread_index(
        self, user_id: str, *, module: str | None = None, limit: int = 50
    ) -> list[ThreadIndex]: ...

    async def delete_thread_index(self, thread_id: str) -> None: ...

    async def list_idle_threads(self, older_than: float, limit: int) -> list[str]:
        """最后活跃时间（``updated_at``）早于 ``older_than`` 的线程 id：最久
        未活跃在前，至多 ``limit`` 条。保留期清理的候选枚举；不持久化的
        后端返回空表（进程内数据随进程消亡，无可清理）。"""
        ...

    async def claim_thread_index(self, entry: ThreadIndex) -> ThreadIndex:
        """原子认领：缺席则按 ``entry`` 插入；在席且属主一致则仅刷新
        ``updated_at``（标题保持首条语义）；在席但属主不一致则**不改动**。
        返回权威行——调用方比较 ``user_id`` 判定越权（invoke 端点的 P0
        属主校验 + 并发首发抢占都收敛在这一个原语里）。"""
        ...

    async def claim_or_get_thread_index(self, entry: ThreadIndex) -> tuple[ThreadIndex, bool]:
        """原子认领并返回 ``(权威行, 是否本次新建)``（WP2 条目 9）。

        合并调用方的 ``get_thread_index`` 预检与 ``claim_thread_index``：
        ``created=True`` 表示本次新插（原预检为 None）；属主永不翻转语义不变。
        """
        ...


@runtime_checkable
class PlanRepo(Protocol):
    """计划快照（plan_snapshots 表，M10 跨轮延续的数据面）。

    planner 图在每个状态变更点（拆解/推进/重规划/完成）upsert 快照；
    plan 检查端点读表而非图状态——chat 轮穿插不再重置计划（chat 图的
    checkpoint 只含 messages 通道）。``tasks`` 是序列化好的任务清单
    （``list[dict]``，后端自行 JSON 化）。
    """

    async def save_plan(
        self,
        *,
        thread_id: str,
        module: str,
        tasks: list[dict[str, Any]],
        cursor: int,
        replans: int,
    ) -> None: ...

    async def get_plan(self, thread_id: str) -> dict[str, Any] | None: ...

    async def delete_plan(self, thread_id: str) -> None: ...


@runtime_checkable
class MessageNodeRepo(Protocol):
    """会话消息树（message_nodes + tree_pointers 表，ADR-013 的数据面）。

    树的写路径（append / 维护操作）都在会话锁内执行；导航与子树计算
    是 ``tree.py`` 的纯函数，存储层只提供行集读写。``deleted_at`` 软删：
    前端的"已删除"分组从这里恢复。
    """

    async def next_node_seq(self, thread_id: str) -> int: ...

    async def append_node(self, node: MessageNode) -> None: ...

    async def get_node(self, thread_id: str, node_id: str) -> MessageNode | None: ...

    async def list_nodes(
        self,
        thread_id: str,
        *,
        include_deleted: bool = False,
        after_seq: int | None = None,
        limit: int | None = None,
    ) -> list[MessageNode]: ...

    async def update_node_meta(
        self,
        thread_id: str,
        node_id: str,
        *,
        label: str | None = None,
        starred: bool | None = None,
        archived: bool | None = None,
    ) -> bool: ...

    async def set_nodes_deleted(
        self, thread_id: str, node_ids: list[str], *, deleted: bool
    ) -> int: ...

    async def set_current_node(self, thread_id: str, node_id: str | None) -> bool: ...

    async def get_current_node(self, thread_id: str) -> str | None: ...

    async def delete_nodes_for_thread(self, thread_id: str) -> None: ...


@runtime_checkable
class OutboxRepo(Protocol):
    """outbox 事件表（WP2 条目 23；WP3 relay 消费）。"""

    async def insert_outbox_event(
        self, event_id: str, event_type: str, payload_json: str
    ) -> None: ...

    async def list_pending_outbox_events(self, limit: int = 100) -> list[dict[str, Any]]: ...

    async def count_pending_outbox_events(self) -> int: ...

    async def mark_outbox_published(self, event_id: str) -> None: ...

    async def mark_outbox_failed(self, event_id: str) -> None: ...


@runtime_checkable
class TaskIdempotencyRepo(Protocol):
    """任务消费幂等表（WP2 条目 24；WP3 worker 消费幂等）。"""

    async def claim_task_idempotency(
        self, task_id: str, *, owner_token: str = "", lease_seconds: int = 0
    ) -> bool: ...

    async def complete_task_idempotency(
        self, task_id: str, result_ref: str = "", *, owner_token: str = ""
    ) -> None: ...

    async def release_task_idempotency(self, task_id: str, *, owner_token: str = "") -> None: ...

    async def get_task_idempotency(self, task_id: str) -> str | None: ...


class CoreStore(
    ThreadIndexRepo, PlanRepo, MessageNodeRepo, OutboxRepo, TaskIdempotencyRepo, Protocol
):
    """基座存储：线程索引 + 计划快照 + 消息树 + outbox/任务幂等，外加连接释放。

    读方法（get/list）未来可路由只读副本（WP2 条目 26 预留）：写方法必须
    走主库；拆分 ``ReadStore``/``WriteStore`` 等读 QPS 或主库 CPU 触发条件
    满足后再做，当前协议不拆。
    """

    async def aclose(self) -> None: ...
