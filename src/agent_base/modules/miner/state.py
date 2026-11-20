"""miner 状态模型、结构化 schema 与跨图访问助手（ADR-014）。

约定与 planner（决策 6）一致：**任何节点与路由函数都不得对非 messages
键做 ``state[...]`` 直读**，一律走这里的访问助手（``state.get`` 兜底
默认值）。checkpoint 里可能没有 miner 的任何键（图首次落在某线程上 /
或该线程此前由 chat 图写入）。

结构化 schema（仓库首个 ``with_structured_output`` 用户）：字段名用英文
标识符——tool-calling 协议对参数名敏感，中文键在部分 provider 上不稳；
中文表头在 report 渲染时映射（``nodes_report._HEADERS``）。
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

CandidateStatus = Literal["pending", "running", "done", "failed"]


class Candidate(TypedDict):
    """发现阶段产出的待抽取实体。"""

    id: int
    name: str
    # 已知单位（发现阶段常能从标题/URL 看出；可为空串）
    unit: str
    # 发现来源链接（extract 的抓取目标；空串 = 无来源，extract 判 failed）
    source_url: str
    status: CandidateStatus
    # 降级/失败原因（failed 时必有）
    note: str


class MinerState(MessagesState):
    goal: str
    seed_queries: list[str]
    candidates: list[Candidate]
    # RecordDraft.model_dump() 的列表（dict 形式入 state，checkpoint 友好）
    records: list[dict[str, Any]]
    errors: list[str]
    # report 是否已产出（continue 语义：已完成的运行不因续跑请求重跑）
    finished: bool


# ─────────────────────── 结构化输出 schema ───────────────────────


class SeedPlan(BaseModel):
    """scope 阶段输出：互补的种子搜索查询。"""

    queries: list[str] = Field(
        description="互补的中文搜索查询列表（不同批次/地域/子类各来一条）",
        min_length=1,
    )
    focus: str = Field(default="", description="一句话提炼的抽取要点（供后续阶段参考）")


class CandidateDraft(BaseModel):
    """discover 阶段输出的单个候选实体。"""

    name: str = Field(description="人物姓名")
    unit: str = Field(default="", description="所属单位（未知留空串）")
    source_url: str = Field(default="", description="支撑该候选的来源链接（http/https）")


class CandidateList(BaseModel):
    """discover 阶段输出：候选实体清单。"""

    candidates: list[CandidateDraft] = Field(default_factory=list)


class RecordDraft(BaseModel):
    """extract 阶段输出的单实体结构化记录。

    缺失字段**省略键**（Optional + ``model_dump(exclude_none=True)``，
    目录 #65：模型不再为空字段逐个写 `"unit": ""` 的输出 token；消费端
    全部 ``record.get(key) or ""`` 容错）——宁缺勿造；``confidence`` 由
    来源权威性与字段完整度共同决定；正文没有的信息**不得**由模型常识
    补齐。``source_url`` 不进 schema（目录 #64）：模型抄写 URL 是纯输出
    开销，extract 侧无条件以抓取链接覆盖。
    """

    name: str = Field(description="姓名")
    unit: str | None = Field(default=None, description="单位（全称）")
    year: str | None = Field(default=None, description="入选年份或批次（原文表述）")
    category: str | None = Field(default=None, description="入选类别（如科技创新领军人才）")
    research_field: str | None = Field(default=None, description="研究领域")
    position: str | None = Field(default=None, description="职务/职称")
    advisor: str | None = Field(default=None, description="导师（仅当正文明确'师从/导师为'时填写）")
    confidence: Literal["高", "中", "低"] = Field(default="低", description="信息置信度")
    notes: str | None = Field(default=None, description="歧义、冲突或需要人工复核的说明")


# ─────────────────────── 访问助手 ───────────────────────


def _messages(state: MinerState) -> list[Any]:
    return list(state.get("messages") or [])


def _goal(state: MinerState) -> str:
    return str(state.get("goal") or "")


def _seed_queries(state: MinerState) -> list[str]:
    return list(state.get("seed_queries") or [])


def _candidates(state: MinerState) -> list[Candidate]:
    return list(state.get("candidates") or [])


def _records(state: MinerState) -> list[dict[str, Any]]:
    return [dict(r) for r in (state.get("records") or [])]


def _errors(state: MinerState) -> list[str]:
    return list(state.get("errors") or [])


def _finished(state: MinerState) -> bool:
    return bool(state.get("finished"))


def _last_human_text(messages: list[Any]) -> str:
    """最后一条 human 消息的文本（兼容多模态 content blocks）。"""
    from agent_base.core.context import content_text

    for message in reversed(messages):
        if getattr(message, "type", "") == "human":
            return content_text(message.content).strip()
    return ""
