"""miner 状态模型与纯函数的测试（ADR-014）：访问助手、结构化 schema、
去重合并、产物渲染。"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agent_base.modules.miner.nodes_merge import merge_records, normalize_key
from agent_base.modules.miner.nodes_report import (
    _HEADERS,
    _thread_raw,
    render_csv,
    render_markdown,
)
from agent_base.modules.miner.state import (
    CandidateList,
    MinerState,
    RecordDraft,
    SeedPlan,
    _candidates,
    _errors,
    _finished,
    _goal,
    _last_human_text,
    _messages,
    _records,
    _seed_queries,
)

# ─────────────────────── 访问助手（checkpoint 缺键兜底） ───────────────────────


def test_accessors_default_on_empty_state() -> None:
    state: MinerState = {"messages": []}
    assert _messages(state) == []
    assert _goal(state) == ""
    assert _seed_queries(state) == []
    assert _candidates(state) == []
    assert _records(state) == []
    assert _errors(state) == []
    assert _finished(state) is False


def test_last_human_text_picks_latest() -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    state: MinerState = {
        "messages": [HumanMessage("第一个目标"), AIMessage("好"), HumanMessage("第二个目标")]
    }
    assert _last_human_text(_messages(state)) == "第二个目标"


def test_records_accessor_copies() -> None:
    record = {"name": "张三"}
    state: MinerState = {"messages": [], "records": [record]}
    out = _records(state)
    out[0]["name"] = "改动"
    assert record["name"] == "张三"  # 不透传引用


# ─────────────────────── 结构化 schema ───────────────────────


def test_record_draft_omits_missing_fields_in_dump() -> None:
    """回归（目录 #65）：缺失字段 Optional 默认 None，dump 排除空键——
    模型输出端不再为空字段逐个写 `"unit": ""`。"""
    record = RecordDraft(name="张三")
    assert record.unit is None
    assert record.advisor is None
    assert record.confidence == "低"
    # #64：source_url 不进 schema——extract 侧以抓取链接无条件覆盖，
    # 模型抄写 URL 是纯输出 token 开销。
    assert "source_url" not in RecordDraft.model_fields
    dumped = record.model_dump(exclude_none=True)
    assert dumped == {"name": "张三", "confidence": "低"}
    # 非空字段照常进 dump。
    filled = RecordDraft(name="张三", unit="清华大学").model_dump(exclude_none=True)
    assert filled["unit"] == "清华大学"


def test_record_draft_rejects_bad_confidence() -> None:
    with pytest.raises(ValidationError):
        RecordDraft(name="张三", confidence="极高")


def test_seed_plan_requires_queries() -> None:
    with pytest.raises(ValidationError):
        SeedPlan(queries=[])
    SeedPlan(queries=["q1"])  # 目录 #6：focus 字段已删（全链路无读者，构建不再带 focus）


def test_candidate_list_defaults_empty() -> None:
    assert CandidateList(candidates=[]).candidates == []


# ─────────────────────── 去重合并（纯函数） ───────────────────────


def test_normalize_key_ignores_punct_and_case() -> None:
    assert normalize_key("张 三", "清华大学") == normalize_key("张三", "清 华 大 学")
    assert normalize_key("Wang", "PKU") == normalize_key("wang", "pku")
    assert normalize_key("张三", "北大") != normalize_key("张三", "清华")


def _record(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "张三",
        "unit": "清华大学",
        "year": "2018",
        "category": "科技创新领军人才",
        "research_field": "AI",
        "position": "教授",
        "advisor": "",
        "source_url": "https://a.edu/x",
        "confidence": "高",
        "notes": "",
    }
    base.update(overrides)
    return base


def test_merge_keeps_higher_confidence_first() -> None:
    low = _record(confidence="低", year="")
    high = _record(confidence="高")
    merged, conflicts = merge_records([low, high])
    assert len(merged) == 1
    assert merged[0]["confidence"] == "高"
    assert merged[0]["year"] == "2018"
    assert conflicts == 0  # 低置信记录无差异化字段，不算冲突


def test_merge_discloses_conflicts_without_silent_drop() -> None:
    a = _record(year="2018", confidence="高")
    b = _record(year="2019", confidence="中", source_url="https://b.gov/y")
    merged, conflicts = merge_records([a, b])
    assert len(merged) == 1
    assert conflicts == 1
    assert merged[0]["year"] == "2018"  # 基底保留高置信值
    assert "[冲突]" in merged[0]["notes"]
    assert "2019" in merged[0]["notes"]  # 少数派字段披露，不静默丢弃
    assert merged[0]["confidence"] == "中"  # 有冲突 → 组内最低置信度


def test_merge_distinct_units_not_merged() -> None:
    merged, conflicts = merge_records([_record(), _record(unit="北京大学")])
    assert len(merged) == 2
    assert conflicts == 0


# ─────────────────────── 产物渲染（纯函数） ───────────────────────


def test_render_markdown_contains_headers_and_rows() -> None:
    text = render_markdown([_record()])
    for _, header in _HEADERS:
        assert header in text
    assert "张三" in text
    assert "https://a.edu/x" in text


def test_render_markdown_empty_records_has_placeholder() -> None:
    text = render_markdown([])
    assert "无有效记录" in text


def test_render_csv_row_count_and_escaping() -> None:
    text = render_csv([_record(notes="含,逗号")])
    lines = text.strip().split("\r\n")
    assert len(lines) == 2  # 表头 + 1 行
    assert '"含,逗号"' in text  # CSV 引号包裹含分隔符的值


def test_thread_raw_strips_module_prefix() -> None:
    assert _thread_raw("miner:abcd1234") == "abcd1234"
    assert _thread_raw("plain") == "plain"
    assert _thread_raw("") == "run"
