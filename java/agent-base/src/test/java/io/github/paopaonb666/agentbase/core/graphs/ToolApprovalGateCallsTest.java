package io.github.paopaonb666.agentbase.core.graphs;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import io.github.paopaonb666.agentbase.core.tools.ApprovalLedger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * GUI 验收三轮 R3-D2 回归锁：审批门判定返回待审批调用明细（id/name），
 * 落盘进 pending_approval 标记后审批端点可校验 call_id、GUI 可渲染逐调用
 * 按钮——此前 execute 子任务内暂停只有 detail 摘要、调用 id 不可发现，
 * 审批三路死锁（GUI 死卡/approve 404/resume 无限环）。另锁 byTool 决定
 * 回退：execute 子任务重跑（resume 续跑）重新生成 provider call_id，门
 * 判定按工具名延续既有批准/拒绝，不产生二段式审批。
 */
class ToolApprovalGateCallsTest {

    private static final Set<String> DANGEROUS = ToolApprovalGate.parseDangerous("current_time");

    private static ToolExecutionRequest call(String id, String tool) {
        return ToolExecutionRequest.builder().id(id).name(tool).arguments("{}").build();
    }

    @AfterEach
    void cleanLedger() {
        ApprovalLedger.clear("r3d2", "c1");
        ApprovalLedger.clearWithTool("r3d2", "c1", "current_time");
        ApprovalLedger.clearWithTool("r3d2", "regen", "current_time");
    }

    @Test
    void evaluateReturnsCallsAlongsideDetail() {
        ToolApprovalGate.PauseDecision decision = ToolApprovalGate.evaluate(
                List.of(call("c1", "current_time"), call("c2", "calculator")),
                DANGEROUS, "r3d2", 600);
        assertNotNull(decision);
        assertEquals("pending_calls=1;tools=current_time", decision.detail());
        assertEquals(1, decision.calls().size());
        Map<String, Object> entry = decision.calls().get(0);
        assertEquals("c1", String.valueOf(entry.get("id")));
        assertEquals("current_time", String.valueOf(entry.get("name")));
        // pauseReason 兼容形态 = evaluate().detail()。
        assertEquals(decision.detail(),
                ToolApprovalGate.pauseReason(
                        List.of(call("c1", "current_time")), DANGEROUS, "r3d2", 600));
    }

    @Test
    void byToolFallbackContinuesDecisionAcrossRegeneratedCallIds() {
        // 第一轮：call_id c1 被批准（审批端点带工具名落账）。
        ApprovalLedger.recordWithTool("r3d2", "c1", "current_time", true);
        // 第二轮（resume 重跑 execute）：provider 重新生成 call_id "regen"——
        // 门判定按工具名回退延续批准（此前 ABSENT → 再次暂停 = 二段式审批）。
        assertNull(ToolApprovalGate.pauseReason(
                List.of(call("regen", "current_time")), DANGEROUS, "r3d2", 600));
        // 拒绝同口径：byTool 拒绝 → hintText 给拒绝文本（不执行）。
        ApprovalLedger.recordWithTool("r3d2x", "c9", "current_time", false);
        String hint = ToolApprovalGate.hintText(
                call("fresh-id", "current_time"), DANGEROUS, "r3d2x", 600);
        assertTrue(hint.contains("已被用户拒绝"), hint);
        ApprovalLedger.clearWithTool("r3d2x", "c9", "current_time");
    }

    @Test
    void derivedNamespaceFallsBackToParentThreadDecision() {
        // R3-D3 配套：supervisor 子线程（<父>@<模块>）内的同名调用回退父
        // 线程 byTool 决定——父审批端点落账在父线程键下，一次批准放行子代理。
        ApprovalLedger.recordWithTool("sup:parent", "c1", "current_time", true);
        try {
            assertNull(ToolApprovalGate.pauseReason(
                    List.of(call("regen-child", "current_time")),
                    DANGEROUS, "sup:parent@chat", 600));
        } finally {
            ApprovalLedger.clearWithTool("sup:parent", "c1", "current_time");
        }
    }
}
