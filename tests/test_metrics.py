"""请求指标（阶段 4）的测试：路由模板 label、滑动窗口上限。"""

from __future__ import annotations

import pytest

from agent_base.extensions.metrics import (
    MAX_SAMPLES_PER_ROUTE,
    LlmMetrics,
    Metrics,
)


def test_observe_and_render_counters() -> None:
    metrics = Metrics()
    metrics.observe("GET", "/health", 200, 0.001)
    metrics.observe("GET", "/health", 200, 0.002)
    metrics.observe("POST", "/v1/agents/{module}/invoke", 200, 0.5)
    rendered = metrics.render()
    assert 'http_requests_total{method="GET",route="/health",status="200"} 2' in rendered
    assert (
        'http_requests_total{method="POST",route="/v1/agents/{module}/invoke",status="200"} 1'
        in rendered
    )
    assert 'http_request_duration_seconds_count{route="/health"} 2' in rendered


def test_duration_samples_capped_at_window() -> None:
    """样本数超过窗口上限时只保留最近的样本（内存有界）。"""
    metrics = Metrics()
    for i in range(MAX_SAMPLES_PER_ROUTE + 50):
        metrics.observe("GET", "/health", 200, float(i))
    metrics.observe("GET", "/health", 200, 0.0)
    rendered = metrics.render()
    # *_count 反映窗口内样本数，而不是累计请求数。
    assert f'http_request_duration_seconds_count{{route="/health"}} {MAX_SAMPLES_PER_ROUTE}' in (
        rendered
    )
    # 窗口滑动后，最早的样本已被挤出：最近的 0.0 在，最早的 0.0（第 1 个）不在。
    assert 'http_request_duration_seconds_bucket{route="/health",le="0.01"} 1' in rendered
    assert 'http_request_duration_seconds_bucket{route="/health",le="+Inf"}' in rendered


# ─────────────────────── LLM 用量观测（#89：只记不限） ───────────────────────


def test_llm_metrics_accumulates_tokens_and_calls() -> None:
    """token 按方向累计、调用按 profile 计数——优化轮次的收益量化靠它。"""
    metrics = LlmMetrics()
    metrics.observe("main", 100, 20)
    metrics.observe("main", 50, 10)
    metrics.observe("fast", 30, 5)
    rendered = metrics.render()
    assert 'llm_tokens_total{direction="input",profile="main"} 150' in rendered
    assert 'llm_tokens_total{direction="output",profile="main"} 30' in rendered
    assert 'llm_tokens_total{direction="input",profile="fast"} 30' in rendered
    assert 'llm_tokens_total{direction="output",profile="fast"} 5' in rendered
    assert 'llm_calls_total{profile="main"} 2' in rendered
    assert 'llm_calls_total{profile="fast"} 1' in rendered


def test_llm_metrics_zero_usage_still_counts_call() -> None:
    """provider 未回报用量的调用只计次数——观测尽力而为，绝不倒推估算。"""
    metrics = LlmMetrics()
    metrics.observe("main", 0, 0)
    rendered = metrics.render()
    assert "llm_tokens_total" not in rendered
    assert 'llm_calls_total{profile="main"} 1' in rendered


def test_llm_metrics_rejects_unknown_profile() -> None:
    """profile 是封闭枚举（main/fast），与 TOOL_OUTCOMES 同源防基数爆炸。"""
    with pytest.raises(ValueError, match="unknown llm profile"):
        LlmMetrics().observe("ultra", 1, 1)


def test_llm_metrics_empty_render_is_empty_string() -> None:
    """空渲染与 tool/memory 指标一致输出空串（拼接进 /metrics 不产生噪声）。"""
    assert LlmMetrics().render() == ""
