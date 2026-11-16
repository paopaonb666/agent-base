package io.github.paopaonb666.agentbase.toolkit;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import io.github.paopaonb666.agentbase.core.config.Settings;
import io.github.paopaonb666.agentbase.core.tools.AgentTool;
import io.github.paopaonb666.agentbase.toolkit.search.WebSearchTool;

/**
 * 工具库注册表（对应 Python 侧 {@code tools/registry.py}）：把基座内置
 * 工具以声明式元数据的形式登记，{@link #buildToolkitTools} 在 bootstrap
 * 时按 {@code TOOLKIT_ENABLED} 装配启用的工具并追加进共享池。
 *
 * <p>治理语义（继承自 Python 侧注释，R3-D5 起按默认名单调整）：
 *
 * <ul>
 *   <li><b>web_search 进默认名单</b>——GUI 验收三轮 R3-D5：默认名单纳入
 *       web_search（引擎可用时开箱即用）；引擎缺席（未配 key）→ 跳过装配
 *       + WARN，与 Python「引擎缺席即工具缺席」同构。显式配置引擎优先级
 *       但 key 缺失时同样降级（配置断层不再静默）。</li>
 *   <li><b>启用即承诺（其余工具）</b>——显式启用的工具若依赖缺失或配置不
 *       全，是启动时的配置错误（{@link ToolkitException}），不是运行时的
 *       静默缺席；错误信息带上可执行的修复指引。</li>
 *   <li><b>名字即契约</b>——{@code TOOLKIT_ENABLED} 的合法取值就是注册表
 *       的键，拼错在启动时快速失败（与 {@code AGENT_MODULES} 一致）。</li>
 *   <li><b>per-tool 超时</b>——注册表声明的独立超时（如网络搜索显著短于
 *       全局预算）经 {@link #toolkitTimeouts} 下发到共享池。</li>
 * </ul>
 *
 * <p>MCP 工具来源不随工具库迁移——它由基座 bootstrap 阶段接入
 * （toolkit/mcp 包，#331/#333），此处不再留位。
 * TODO(repl)：{@code python_repl} 第一期未迁移（见 buildToolkitTools 的
 * 分支文案）。
 */
public final class Toolkits {

    private static final Logger LOG = LoggerFactory.getLogger(Toolkits.class);

    /** 注册表全部工具名——名单单源在 Settings（#103），此处保留别名兼容既有引用。 */
    public static final List<String> KNOWN_TOOLKIT_NAMES = Settings.KNOWN_TOOLKIT_NAMES;

    private Toolkits() {
    }

    /**
     * 按 {@code settings.toolkit.enabled} 装配启用的内置工具。
     *
     * <p>web_search 引擎缺席 → 跳过 + WARN（R3-D5，默认名单成员的降级语
     * 义）；其余启用但不可用 → {@link ToolkitException}（快速失败 + 修复
     * 指引）；未启用 → 工厂根本不会被调用（依赖缺失完全无感）。
     */
    public static List<AgentTool> buildToolkitTools(Settings settings) {
        return buildToolkitTools(settings, null, null);
    }

    /** A-31 形态（只注入嵌入函数）。 */
    public static List<AgentTool> buildToolkitTools(Settings settings,
                                                    java.util.function.Function<java.util.List<String>, java.util.List<java.util.List<Float>>> embedBatch) {
        return buildToolkitTools(settings, embedBatch, null);
    }

    /**
     * 同上，附批量嵌入与查询改写函数（A-31/A-52）：记忆插件端口与
     * AgentRuntime 注入（null=对应能力不可用）——web_search 的语义
     * rerank 复用嵌入、多查询扩展复用改写，检索侧零新增 LLM 成本。
     */
    public static List<AgentTool> buildToolkitTools(Settings settings,
                                                    java.util.function.Function<java.util.List<String>, java.util.List<java.util.List<Float>>> embedBatch,
                                                    java.util.function.Function<String, java.util.List<String>> queryRewriter) {
        List<AgentTool> tools = new ArrayList<>();
        for (String name : settings.toolkit.enabled) {
            switch (name) {
                case CurrentTimeTool.NAME -> tools.add(new CurrentTimeTool());
                case CalculatorTool.NAME -> tools.add(new CalculatorTool());
                case JsonQueryTool.NAME -> tools.add(new JsonQueryTool());
                case WebSearchTool.NAME -> {
                    // GUI 验收三轮 R3-D5：web_search 进入默认名单后，「引擎
                    // 不可用（未配 TAVILY_API_KEY）」是合法配置状态——跳过
                    // 装配 + WARN，不再启动失败（默认名单与显式配置无法区
                    // 分；Python 侧同为引擎缺席即工具缺席）。显式配置了
                    // 引擎优先级但仍不可用时由启动日志给出可见线索。
                    if (!WebSearchTool.available(settings)) {
                        LOG.warn("toolkit: web_search 跳过装配——搜索引擎不可用（{}）；"
                                + "配置 TAVILY_API_KEY 后重启即启用", WebSearchTool.UNAVAILABLE_REASON);
                        break;
                    }
                    tools.add(WebSearchTool.build(settings, embedBatch, queryRewriter));
                }
                case "python_repl" -> throw new ToolkitException(
                        "python_repl 第一期未迁移：启用即承诺子进程隔离执行的 exec 级语义"
                                + "（-I 隔离、超时强制 kill、资源限额、输出封顶），"
                                + "Java 重构第一期不提供该承诺；请从 TOOLKIT_ENABLED 移除"
                                + "该条目，或等待后续迁移。");
                default -> throw new ToolkitException(
                        "unknown TOOLKIT_ENABLED entry '" + name + "'; known toolkit tools: "
                                + KNOWN_TOOLKIT_NAMES);
            }
        }
        return tools;
    }

    /**
     * 收集已启用工具声明的独立超时（供共享池覆盖全局预算；对应 Python 的
     * {@code toolkit_timeouts}）：web_search 25.0（引擎自身有更短的搜索
     * 超时，池预算只做兜底）、python_repl 60.0（子进程启动/产物回收的
     * 开销余量）。未列出的工具沿用全局 {@code TOOL_TIMEOUT_SECONDS}。
     */
    public static Map<String, Double> toolkitTimeouts(Settings settings) {
        Map<String, Double> out = new LinkedHashMap<>();
        for (String name : settings.toolkit.enabled) {
            switch (name) {
                case WebSearchTool.NAME -> out.put(name, 25.0);
                case "python_repl" -> out.put(name, 60.0);
                default -> {
                    // 基础三工具无独立超时（沿用全局预算）。
                }
            }
        }
        return out;
    }

    /** 注册表里的全部工具名（错误信息与文档用）。 */
    public static List<String> knownToolkitNames() {
        return KNOWN_TOOLKIT_NAMES;
    }
}
