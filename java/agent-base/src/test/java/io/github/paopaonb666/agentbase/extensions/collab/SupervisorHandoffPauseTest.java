package io.github.paopaonb666.agentbase.extensions.collab;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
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
import io.github.paopaonb666.agentbase.core.graph.RunConfig;
import io.github.paopaonb666.agentbase.core.llm.ModelRuntime;
import io.github.paopaonb666.agentbase.modules.chat.ChatModule;
import org.junit.jupiter.api.Test;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * GUI 验收三轮 R3-D3 回归锁：supervisor handoff 的子代理撞审批门时——
 * 子图以 PAUSED 收口、lastAi=null——此前 runHandoff 返回空串，上游
 * ToolExecutionResultMessage.from(…, "") 被 langchain4j ensureNotBlank
 * 拒绝（IllegalArgumentException: text cannot be null or blank），父图
 * handoffs 整流崩溃。修复后向父图抛 PauseForApprovalException：父线程
 * 走暂停落盘（detail 带 handoff_target 前缀、calls 继承子代理明细），
 * 批准后 resume 父线程从 handoffs 重入。
 */
class SupervisorHandoffPauseTest {

    /** 脚本化替身：supervisor 首轮发起 handoff；子图内再脚本。 */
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

    private static AgentModule.ModuleContext ctx(ModelRuntime model) {
        return new AgentModule.ModuleContext(new Settings(), model, new InMemoryCheckpointer(),
                List.of(), null, null);
    }

    private static AiMessage handoff(String target, String callId) {
        return new AiMessage("", List.of(ToolExecutionRequest.builder()
                .id(callId)
                .name(SupervisorGraphs.HANDOFF_TOOL_PREFIX + target)
                .arguments("{}")
                .build()));
    }

    /** 子代理图：LLM 产出对 current_time 的调用，tools 节点抛审批暂停。 */
    private static CompiledGraph pausingSubgraph() {
        return GraphBuilder.begin()
                .addNode("agent", (GraphState state, io.github.paopaonb666.agentbase.core.graph.NodeContext nodeCtx) -> {
                    if (state.messages().stream().noneMatch(m -> m instanceof AiMessage ai && ai.hasToolExecutionRequests())) {
                        return Map.of(io.github.paopaonb666.agentbase.core.graph.GraphState.MESSAGES,
                                List.of(new AiMessage("", List.of(ToolExecutionRequest.builder()
                                        .id("child-call-1").name("current_time").arguments("{}").build()))));
                    }
                    return Map.of();
                })
                .entry("agent")
                .addEdge("agent", "tools")
                .addNode("tools", (GraphState state, io.github.paopaonb666.agentbase.core.graph.NodeContext nodeCtx) -> {
                    throw new PauseForApprovalException("tools", "pending_calls=1;tools=current_time",
                            List.of(Map.of("id", "child-call-1", "name", "current_time")));
                })
                .addEdge("tools", "agent")
                .compile(new InMemoryCheckpointer(), "chat");
    }

    @Test
    void handoffToPausedSubgraphPropagatesPauseInsteadOfCrashing() {
        // 脚本：supervisor 决策交接 →（子图 LLM 由 pausingSubgraph 自产）→
        // 修复前此处 IAE 崩溃；修复后父图暂停、marker 继承子代理 calls。
        ScriptedModel model = new ScriptedModel(
                handoff("chat", "h1"),
                AiMessage.from("final: 收尾"));
        Map<String, AgentModule> modules = Map.of("chat", new AgentModule() {
            @Override
            public String name() {
                return "chat";
            }

            @Override
            public String description() {
                return "test chat stand-in with a pausing subgraph";
            }

            @Override
            public CompiledGraph buildGraph(AgentModule.ModuleContext moduleCtx) {
                return pausingSubgraph();
            }

            @Override
            public java.util.List<io.github.paopaonb666.agentbase.core.tools.AgentTool> getTools() {
                return java.util.List.of();
            }
        });
        CompiledGraph graph = SupervisorGraphs.buildSupervisorGraph(ctx(model), modules);
        List<Object> events = new ArrayList<>();
        GraphState result = graph.stream(
                new GraphState(List.of(UserMessage.from("交接给 chat 查时间")), Map.of()),
                new RunConfig("sup:r3d3", "u1", 25),
                events::add);

        // 父图暂停（不是崩溃）：marker 带 handoff_target 前缀 + 子代理明细。
        Object marker = result.extra().get("pending_approval");
        assertTrue(marker instanceof Map<?, ?>, "父图应暂停落盘: " + result.extra());
        Map<?, ?> m = (Map<?, ?>) marker;
        assertEquals("handoffs", String.valueOf(m.get("resume_node")));
        assertTrue(String.valueOf(m.get("detail")).contains("handoff_target=chat"),
                "detail 应带 handoff_target 前缀: " + m.get("detail"));
        assertTrue(String.valueOf(m.get("detail")).contains("pending_calls=1"),
                "detail 应继承子代理摘要: " + m.get("detail"));
        assertEquals("supervisor", String.valueOf(m.get("graph")),
                "暂停标记带父图（supervisor）来源图名——resume 路由据此选 supervisor 图");
        assertTrue(m.get("calls") instanceof List<?> calls && calls.size() == 1,
                "calls 应继承子代理待审批明细: " + m.get("calls"));
    }
}
