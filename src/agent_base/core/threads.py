"""线程标识值对象（P1-5）：把 ``{module}:{user_thread_id}`` 的隐式字符串
协议显式化。

一处定义、处处引用：core 的工具执行上下文、memory 的作用域解析与
server 的线程路由都经 ``ThreadId`` 拼接/解析，分隔符约定不再散落在
各文件的 ``split`` / f-string 里。raw 部分含分隔符在构造时即被拒绝
（静默错位是这类字符串协议最隐蔽的故障形态——module 拆错、作用域
串号都不会报错）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from agent_base.core.storage.tree import tree_write_lock

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.bootstrap import AgentRuntime

SEPARATOR = ":"


class ThreadIdError(ValueError):
    """非法的线程标识（空组成部分 / 含分隔符 / 解析输入缺分隔符）。"""


@dataclass(frozen=True)
class ThreadId:
    """命名空间线程标识：module（图/模块名）+ raw（用户侧 thread id）。

    ``str()`` 产出存储与 LangGraph configurable 使用的
    ``{module}{SEPARATOR}{raw}`` 形态。
    """

    module: str
    raw: str

    def __post_init__(self) -> None:
        if not self.module:
            raise ThreadIdError("ThreadId.module 不能为空")
        if not self.raw:
            raise ThreadIdError("ThreadId.raw 不能为空")
        if SEPARATOR in self.module:
            raise ThreadIdError(f"ThreadId.module 不能包含分隔符 {SEPARATOR!r}: {self.module!r}")
        if SEPARATOR in self.raw:
            raise ThreadIdError(f"ThreadId.raw 不能包含分隔符 {SEPARATOR!r}: {self.raw!r}")

    def __str__(self) -> str:
        return f"{self.module}{SEPARATOR}{self.raw}"

    @classmethod
    def parse(cls, value: str) -> ThreadId:
        """从存储/checkpointer 里的完整字符串解析；格式非法抛 ThreadIdError。"""
        module, sep, raw = value.partition(SEPARATOR)
        if not sep or not module or not raw:
            raise ThreadIdError(f"不是命名空间线程标识（应为 module{SEPARATOR}raw）: {value!r}")
        return cls(module=module, raw=raw)

    @classmethod
    def try_parse(cls, value: str) -> ThreadId | None:
        """宽松解析：空串 / 无分隔符 / 格式非法返回 None（调用方自行给默认值）。"""
        if not value:
            return None
        try:
            return cls.parse(value)
        except ThreadIdError:
            return None


async def purge_thread_data(rt: AgentRuntime, full_thread_id: str) -> list[str]:
    """删除一个线程的全部数据（DELETE 端点与保留期清理 ``thread_retention``
    调度任务共用的唯一收口）。

    顺序（全部在会话树写锁内）：
    1. **先拿树锁**——``TreeBusyError`` 时一行都不删："本轮跳过"才成立，
       在途 invoke 的对话状态/附件/树都完整无损（此前 checkpointer 与附件
       在锁外先删，树锁争用时它们已被删掉）。
    2. 删 checkpointer、附件、消息树与指针、计划快照、记忆级联（滚动
       摘要与知识库分块；跨会话记忆保留，出处仍在 source_thread_id）。
    3. **索引行最后删**——前面任一步失败时索引行还在，保留期清理下一轮
       仍能找到该线程并幂等重试；删掉即"线程消失"，不会留下永久孤儿。

    返回收集到的树节点 id（调用方一般不消费，供测试与审计）。

    前置条件由调用方负责：模块存在性、属主校验。checkpointer 未装配时抛
    ``RuntimeError``（对话状态删不掉，"删除线程"就名不副实——不静默
    跳过）。抛 ``TreeBusyError``（树写锁争用）——路由层转 503，调度层
    跳过本轮。
    """
    if rt.checkpointer is None:
        raise RuntimeError(f"checkpointer 未装配，无法删除线程数据：{full_thread_id}")
    tree_node_ids: list[str] = []
    # 持会话树写锁（审查 P2-4）：不持锁时与在途 invoke 的树临界区交叠——
    # invoke 的 append+推指针整体落在 delete_nodes 之后就是孤儿行，随后
    # 的原子认领还会把刚删掉的索引行复活成只剩一条 human 的僵尸线程。
    async with tree_write_lock(rt.redis, full_thread_id):
        await rt.checkpointer.adelete_thread(full_thread_id)
        if rt.file_store is not None:
            await rt.file_store.delete_for_thread(full_thread_id)
        # 消息树的节点 id 先取后删：记忆侧的节点摘要级联需要它（ADR-013）。
        if rt.thread_index is not None:
            tree_node_ids = [
                node.node_id for node in await rt.thread_index.list_nodes(full_thread_id)
            ]
            await rt.thread_index.delete_nodes_for_thread(full_thread_id)
            # 计划快照同属线程作用域数据面（M10）。
            await rt.thread_index.delete_plan(full_thread_id)
        memory = rt.memory
        if memory is not None:
            # 记忆级联（M6）：清该线程的滚动摘要与知识库分块；跨会话记忆
            # 刻意保留。树模式下摘要键控到节点，按节点 id 级联（ADR-013）。
            await memory.purge_thread(full_thread_id)
            purge_nodes = getattr(memory, "purge_nodes", None)
            if tree_node_ids and callable(purge_nodes):
                await purge_nodes(tree_node_ids)
        # 索引行最后删：前面任一步失败时它仍在，下一轮重试仍能找到该线程。
        if rt.thread_index is not None:
            await rt.thread_index.delete_thread_index(full_thread_id)
    return tree_node_ids
