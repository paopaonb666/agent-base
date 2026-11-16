package io.github.paopaonb666.agentbase.core.graph;

import java.util.List;
import java.util.Map;

/**
 * 审批暂停信号（A-#26）：工具节点在执行前发现命中危险名单且尚无决定的
 * 调用时抛出——图执行层接住后把状态带 pending_approval 标记落盘并以
 * PAUSED 终态收口，等审批端点决策后续跑（entryOverride 指回本节点）。
 * 携带暂停发生时的节点名（resume_node）与待审批调用的摘要（事件 detail）。
 *
 * <p>GUI 验收三轮 R3-D2：额外携带待审批调用的 id/name 明细——落盘进
 * pending_approval 标记后，审批端点可对「快照尾无悬挂 tool_calls」的暂停
 * （如 planner execute 子任务内）校验 call_id、GUI 可渲染逐调用按钮；此前
 * 只有 detail 摘要字符串，调用 id 不可发现 → 审批三路死锁（GUI 死卡 /
 * approve 404 / resume 无限环）。R3-D3：supervisor handoffs 对暂停子图
 * 也以此透传子代理的待审批调用到父线程（calls 继承）。
 */
public final class PauseForApprovalException extends RuntimeException {

    private final String resumeNode;
    private final String detail;
    /** 待审批调用明细（{id, name}），null=旧构造（无明细——marker 不落 calls）。 */
    private final List<Map<String, Object>> calls;

    public PauseForApprovalException(String resumeNode, String detail) {
        this(resumeNode, detail, null);
    }

    public PauseForApprovalException(String resumeNode, String detail,
                                     List<Map<String, Object>> calls) {
        super("approval required: " + detail);
        this.resumeNode = resumeNode;
        this.detail = detail;
        this.calls = calls;
    }

    /** 续跑入口节点（抛出暂停的节点——工具执行在批准后从它继续）。 */
    public String resumeNode() {
        return resumeNode;
    }

    /** 事件 detail（pending_calls=N;tools=name1|name2 形态）。 */
    public String detail() {
        return detail;
    }

    /** 待审批调用明细（{id,name} 形态），null=无明细。 */
    public List<Map<String, Object>> calls() {
        return calls;
    }
}
