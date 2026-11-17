package io.github.paopaonb666.agentbase.entrypoints.server.routes;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import io.github.paopaonb666.agentbase.core.AgentModule;
import io.github.paopaonb666.agentbase.core.config.Settings;
import io.github.paopaonb666.agentbase.core.graph.CompiledGraph;
import io.github.paopaonb666.agentbase.core.graph.GraphBuilder;
import io.github.paopaonb666.agentbase.core.graph.GraphState;
import io.github.paopaonb666.agentbase.core.graph.InMemoryCheckpointer;
import io.github.paopaonb666.agentbase.core.graph.PauseForApprovalException;
import io.github.paopaonb666.agentbase.core.llm.ModelRuntime;
import org.junit.jupiter.api.Test;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * GUI 验收三轮 R3-D1 回归锁：审批暂停标记携带来源图名（graph），resume
 * 端点据此选执行图——auto 分流线程（快照在请求模块命名空间、节点属于
 * planner 图）此前按请求模块取图，chat 图拒绝 resume_node=execute
 * （IllegalStateException「未知节点 execute」，批准即崩）。
 *
 * <p>锁定两层：
 * <ul>
 *   <li>CompiledGraph 层——暂停标记落盘带 graph=本图名（节点写入方不感知
 *       图身份，图执行层统一补齐）；</li>
 *   <li>marker 富化层——A-#62 marker 型暂停（节点自产 pending_approval，
 *       如 PlanNode）同样在图执行层补 graph。</li>
 * </ul>
 */
class AgentsRoutesResumeGraphTest {

    /** 脚本化模型：按序弹出响应。 */
    private static final class ScriptedModel implements ModelRuntime {
        private final Deque<AiMessage> script = new ArrayDeque<>();

        ScriptedModel(AiMessage... responses) {
            for (AiMessage response : responses) {
                script.add(response);
            }
        }

        private AiMessage next() {
            AiMessage next = script.poll();
            if (next == null) {
                throw new IllegalStateException("scripted responses exhausted");
            }
            return next;
        }

        @Override
        public ChatModel chat() {
            return new ChatModel() {
                @Override
                public ChatResponse doChat(ChatRequest request) {
                    return ChatResponse.builder().aiMessage(next()).build();
                }
            };
        }

        @Override
        public StreamingChatModel streaming() {
            return null;
        }

        @Override
        public AiMessage stream(List<ChatMessage> messages, List<dev.langchain4j.agent.tool.ToolSpecification> tools,
                                Consumer<String> onDelta) {
            return next();
        }

        @Override
        public AiMessage invoke(List<ChatMessage> messages) {
            return next();
        }
    }

    /** pauseNode：命中即抛 PauseForApprovalException（带 resume_node/detail）。 */
    private static final class PauseGate {
        volatile boolean armed;
    }

    @Test
    void pauseMarkerCarriesSourceGraphName() {
        PauseGate gate = new PauseGate();
        gate.armed = true;
        ScriptedModel model = new ScriptedModel(AiMessage.from("done"));
        CompiledGraph graph = GraphBuilder.begin()
                .addNode("tools", (GraphState state, io.github.paopaonb666.agentbase.core.graph.NodeContext ctx) -> {
                    if (gate.armed) {
                        gate.armed = false;
                        throw new PauseForApprovalException("tools", "pending_calls=1;tools=dangerous");
                    }
                    return Map.of();
                })
                .entry("tools")
                .addEdge("tools", GraphBuilder.END)
                .compile(new InMemoryCheckpointer(), "chatgraph");
        GraphState result = graph.stream(
                new GraphState(List.of(UserMessage.from("hi")), Map.of()),
                new io.github.paopaonb666.agentbase.core.graph.RunConfig("r3d1:pause", "u1", 25),
                event -> {
                });
        // 暂停落盘后快照 marker 带 graph=编译名（chatgraph）——resume 路由
        // 据此选执行图。
        Object marker = result.extra().get("pending_approval");
        assertTrue(marker instanceof Map<?, ?>, "暂停后应有 pending_approval 标记: " + result.extra());
        assertEquals("chatgraph", String.valueOf(((Map<?, ?>) marker).get("graph")));
        assertEquals("tools", String.valueOf(((Map<?, ?>) marker).get("resume_node")));
    }

    @Test
    void markerStylePauseAlsoEnrichedWithGraphName() {
        // A-#62 marker 型暂停：节点自产 pending_approval（不带 graph）→
        // 图执行层统一富化（PlanNode 不感知图身份的同款保障）。
        ScriptedModel model = new ScriptedModel(AiMessage.from("done"));
        CompiledGraph graph = GraphBuilder.begin()
                .addNode("agent", (GraphState state, io.github.paopaonb666.agentbase.core.graph.NodeContext ctx) -> {
                    if (!state.extra().containsKey("pending_approval")) {
                        Map<String, Object> marker = new LinkedHashMap<>();
                        marker.put("resume_node", "execute");
                        marker.put("detail", "plan");
                        return Map.of("pending_approval", marker);
                    }
                    return Map.of();
                })
                .entry("agent")
                .addEdge("agent", GraphBuilder.END)
                .compile(new InMemoryCheckpointer(), "planner");
        GraphState result = graph.stream(
                new GraphState(List.of(UserMessage.from("hi")), Map.of()),
                new io.github.paopaonb666.agentbase.core.graph.RunConfig("r3d1:marker", "u1", 25),
                event -> {
                });
        Object marker = result.extra().get("pending_approval");
        assertTrue(marker instanceof Map<?, ?>);
        assertEquals("planner", String.valueOf(((Map<?, ?>) marker).get("graph")),
                "marker 型暂停同样补来源图名");
        assertEquals("plan", String.valueOf(((Map<?, ?>) marker).get("detail")));
    }
}
