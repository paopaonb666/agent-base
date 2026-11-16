package io.github.paopaonb666.agentbase.core.tools;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 工具审批决定账本（A-#26）：threadId+provider call_id → 批准/拒绝。
 * 静态进程级（与 THREAD_LOCKS 同口径——单进程部署语义）；键用 provider
 * 侧 tool_call id（快照悬挂 AiMessage 的 id 在续跑时稳定，审计 callId
 * 不是）。决定带时间戳，消费方按 TTL 判过期（过期=视同拒绝，提示文本
 * 说明超时）；决定被消费（工具执行或回喂拒绝文本）后由消费方清除。
 *
 * <p>GUI 验收三轮 R3-D2：另维护「threadId+工具名 → 最近决定」副索引——
 * planner execute 子任务重跑（含 resume 续跑）会重新生成 provider call_id，
 * 门判定对 ABSENT 调用按工具名回退查询（ToolApprovalGate.statusOf），批准
 * /拒绝一次即对重生成的同名调用生效，不产生二段式审批。副索引与主索引
 * 同写同清；TTL 判定同口径。派生命名空间（supervisor 子线程
 * {@code <父线程>@<模块>}）的查询回退父线程键——父审批端点落账在父线程，
 * 子代理内的同名调用凭此延续决定（R3-D3 配套）。
 */
public final class ApprovalLedger {

    /** 决定状态（消费方视角）。 */
    public enum Status {
        /** 无决定（调用方不该执行——pause 分支的前提）。 */
        ABSENT,
        /** 已批准：正常执行。 */
        APPROVED,
        /** 已拒绝：回喂拒绝文本，不执行。 */
        REJECTED,
        /** 决定超时未被消费：视同拒绝（提示文本说明超时）。 */
        EXPIRED
    }

    public record Decision(boolean approved, long decidedAtMillis) {
    }

    private static final ConcurrentHashMap<String, Decision> LEDGER = new ConcurrentHashMap<>();
    /** 副索引：threadId|toolName → 最近决定（R3-D2 byTool 回退查询）。 */
    private static final ConcurrentHashMap<String, Decision> BY_TOOL = new ConcurrentHashMap<>();

    private ApprovalLedger() {
    }

    private static String key(String threadId, String callId) {
        return threadId + "|" + callId;
    }

    private static String toolKey(String threadId, String toolName) {
        return threadId + "|" + toolName;
    }

    /** 记录审批决定（审批端点调用；重复决定覆盖——最后一次为准）。 */
    public static void record(String threadId, String callId, boolean approved) {
        LEDGER.put(key(threadId, callId), new Decision(approved, System.currentTimeMillis()));
    }

    /** 记录审批决定并同步 byTool 副索引（R3-D2：审批端点携带工具名时用）。 */
    public static void recordWithTool(String threadId, String callId, String toolName,
                                      boolean approved) {
        Decision decision = new Decision(approved, System.currentTimeMillis());
        LEDGER.put(key(threadId, callId), decision);
        if (toolName != null && !toolName.isEmpty()) {
            BY_TOOL.put(toolKey(threadId, toolName), decision);
        }
    }

    /** 测试注记形态：显式决定时刻（超时路径的确定性验证）。 */
    public static void recordAt(String threadId, String callId, boolean approved,
                                long decidedAtMillis) {
        LEDGER.put(key(threadId, callId), new Decision(approved, decidedAtMillis));
    }

    /**
     * 查决定状态：无记录=ABSENT；记录过期（{@code ttlSeconds > 0} 且超过
     * 有效期）返回 EXPIRED 并清除记录；否则 APPROVED/REJECTED。
     */
    public static Status status(String threadId, String callId, long ttlSeconds) {
        return status(threadId, callId, ttlSeconds, true);
    }

    /**
     * 查决定状态，{@code consumeExpired} 决定 EXPIRED 时是否同时清除记录。
     * 消费方（hintText / ExecuteNode 的回喂与执行点）用 true——过期即消费；
     * 判定方用 false：同一门判定里 pauseReason 先问、hintText 后问，判定
     * 阶段若把过期记录提前清掉，回喂文本只能落到 ABSENT 分支（GUI 验收
     * 二轮 D6：「缺少审批决定」冒充「审批已超时」，模型收到错误归因）。
     */
    public static Status status(String threadId, String callId, long ttlSeconds,
                                boolean consumeExpired) {
        Decision decision = LEDGER.get(key(threadId, callId));
        if (decision == null) {
            return Status.ABSENT;
        }
        if (ttlSeconds > 0
                && System.currentTimeMillis() - decision.decidedAtMillis() > ttlSeconds * 1000L) {
            if (consumeExpired) {
                LEDGER.remove(key(threadId, callId));
            }
            return Status.EXPIRED;
        }
        return decision.approved() ? Status.APPROVED : Status.REJECTED;
    }

    /**
     * byTool 回退查询（R3-D2）：同线程+同工具名的最近决定。call_id 精确
     * 查询 ABSENT 时由门判定调用——execute 子任务重跑重新生成的调用凭此
     * 延续既有决定。{@code threadId} 为派生命名空间（含 {@code @}）时同
     * 步回退父线程查询（父审批端点落账在父线程键下）。
     */
    public static Status decisionForTool(String threadId, String toolName, long ttlSeconds,
                                         boolean consume) {
        if (toolName == null || toolName.isEmpty()) {
            return Status.ABSENT;
        }
        Decision decision = BY_TOOL.get(toolKey(threadId, toolName));
        if (decision == null && threadId.contains("@")) {
            String base = threadId.substring(0, threadId.indexOf('@'));
            decision = BY_TOOL.get(toolKey(base, toolName));
        }
        if (decision == null) {
            return Status.ABSENT;
        }
        if (ttlSeconds > 0
                && System.currentTimeMillis() - decision.decidedAtMillis() > ttlSeconds * 1000L) {
            if (consume) {
                BY_TOOL.remove(toolKey(threadId, toolName));
            }
            return Status.EXPIRED;
        }
        return decision.approved() ? Status.APPROVED : Status.REJECTED;
    }

    /** 决定已被消费（执行或回喂拒绝文本）后清除。 */
    public static void clear(String threadId, String callId) {
        LEDGER.remove(key(threadId, callId));
    }

    /**
     * 精确清除并同步副索引（R3-D2）：{@code toolName} 非空时 byTool 回退
     * 一并失效（决定被消费后，重生成调用不应再延续旧决定）。
     */
    public static void clearWithTool(String threadId, String callId, String toolName) {
        clear(threadId, callId);
        if (toolName != null && !toolName.isEmpty()) {
            BY_TOOL.remove(toolKey(threadId, toolName));
        }
    }
}
