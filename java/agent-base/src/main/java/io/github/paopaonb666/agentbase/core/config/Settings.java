package io.github.paopaonb666.agentbase.core.config;

import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * agent 基座的配置，供运行时消费（按域嵌套的配置节）。
 *
 * <p>本模块是 {@code .env.example} 中声明的配置契约（CONTRACT）的唯一
 * 消费方。设计说明（继承自 Python 侧 config.py）：
 * <ul>
 *   <li>"配置即校验"：每个可能出错的字段都在启动时校验，而不是静默地
 *       使用默认值；校验随配置节就近放置。</li>
 *   <li>不用弱默认密钥；production 环境在没有 {@code LLM_API_KEY} 时
 *       拒绝启动。</li>
 *   <li><b>按域嵌套</b>：{@code LlmSettings} / {@code CheckpointerSettings} /
 *       {@code ToolkitSettings} / {@code SearchSettings} / {@code DocParseSettings} /
 *       {@code MemorySettings} / {@code ObservabilitySettings} 各一个配置节，
 *       子系统只消费自己那一节（接口隔离）。</li>
 *   <li><b>环境变量契约保持平铺不变</b>：嵌套节的 env 名 = 节前缀 + 内部
 *       字段名（{@code MEMORY_ENABLED} / {@code CHECKPOINTER_MYSQL_HOST}…），
 *       {@code .env.example} 无需任何迁移。</li>
 * </ul>
 *
 * <p>加载优先级：显式 overrides（测试/编程装配）&gt; 环境变量 &gt; {@code .env}。
 * 未知键被忽略。对应 Python 侧 {@code core/config.py}。
 */
public final class Settings {

    private static final Logger LOG = LoggerFactory.getLogger(Settings.class);

    // ── 合法取值集合（与 Python 侧常量一一对应） ──────────────────────

    /** 基座知道如何装配的 openai 兼容 provider（仅用于防止配置拼写错误）。 */
    public static final Set<String> KNOWN_PROVIDERS = Set.of("deepseek", "zhipu", "openai-compatible");
    /** 基座识别的 checkpointer 后端。 */
    public static final Set<String> KNOWN_CHECKPOINTER_BACKENDS = Set.of("memory", "sqlite", "mysql");
    /**
     * 注册表全部工具名（与 Python 注册表的键集一致，含未迁移条目）。
     * #103：名单单源下放到 Settings——TOOLKIT_ENABLED 在配置期即校验，
     * 装配期（Toolkits）只引用同一份名单。
     */
    public static final List<String> KNOWN_TOOLKIT_NAMES =
            List.of("calculator", "current_time", "json_query", "python_repl", "web_search");
    /**
     * 工具库搜索引擎实现清单（SEARCH_ENGINE_PRIORITY 的合法取值，#276 终局）：
     * Java 侧只实现了 tavily；duckduckgo 是 Python 侧的 ddgs 可选依赖引擎
     * （{@code pip install 'agent-base[search]'}），Java 配它会在启动时
     * 显式报错而不是构建途中炸出「第一期未迁移」。
     */
    public static final Set<String> KNOWN_SEARCH_ENGINES = Set.of("tavily");
    public static final Set<String> KNOWN_ENVIRONMENTS = Set.of("development", "production");
    /** 记忆形成管线的模型分派档位（MEMORY_PIPELINE_PROFILE 的合法取值）。 */
    public static final Set<String> KNOWN_PIPELINE_PROFILES = Set.of("split", "all_main", "all_fast");
    /** 预算超限行为（COST_ACTION 的合法取值）。 */
    public static final Set<String> KNOWN_COST_ACTIONS = Set.of("warn", "block");
    /** 常见 OpenAI 兼容 provider 的 host（#110：base_url 缺 /v1 的启动期提示用）。 */
    private static final Set<String> KNOWN_OPENAI_HOSTS =
            Set.of("api.deepseek.com", "open.bigmodel.cn", "api.openai.com");

    /** 当配置校验失败时抛出（快速失败）。 */
    public static final class SettingsError extends IllegalArgumentException {
        public SettingsError(String message) { super(message); }
    }

    // ── 根级字段 ─────────────────────────────────────────────────────

    /** 要加载的模块名；顺序即装配顺序。 */
    public List<String> agentModules = List.of("chat");
    /** 模块包搜索顺序；默认只有基座自带的样板模块包。 */
    public List<String> agentModulePackages = List.of("agent_base.modules");
    /** 单轮 invoke 的图步数上限（含工具往返）。 */
    public int agentRecursionLimit = 25;
    /**
     * 单轮 run 的 handoff 次数上限（#68）：超限后 supervisor 收到结构化
     * 提示强制收敛出最终回答——supervisor↔子模块乒乓循环不再烧满全局
     * recursionLimit 才被用户看到。0 = 不限。
     */
    public int agentHandoffMaxPerRun = 10;
    /**
     * 工具循环检测阈值（条目 5）：连续以相同 (工具名, 参数) 调用达到阈值后，
     * 第 {@code threshold + 1} 次同参请求被拦截——不执行，回喂一条结构化
     * 提示 ToolMessage 引导模型换参数/换工具/直接收尾（判据单源
     * {@code ToolLoopDetector}）。0 = 关闭（逐字节旧行为）。
     */
    public int agentToolLoopThreshold = 2;
    /** 允许跨域调用本服务的来源（浏览器客户端，如 agent-base-ui）。 */
    public List<String> corsOrigins = List.of("http://localhost:3000");
    /** 运行环境：development | production。 */
    public String env = "development";
    /**
     * per-user 请求限流（次/分钟，#78 多用户硬前提）：0 = 不限（本机开发）。
     * 令牌桶按 user 维度在 invoke 入口 enforcement；production 必须显式
     * 配置（ensureProductionReady）——单用户无限并发是 LLM 成本与线程
     * 资源的无保护暴露面。
     */
    public int rateLimitPerMinute = 0;
    /**
     * 全局 run 并发上限（#79）：同时在途的 SSE 对话轮数——每轮 3 个线程
     * （生产者/心跳/消费者），50 并发用户=150+ 线程起，无上限时负载下
     * JVM 线程膨胀→GC 压力→全站抖动。饱和请求 429 + Retry-After（快速
     * 失败而非排队——排队只把超时推迟到客户端断连之后）。0 = 不限；
     * 默认 32 对单机部署是保守健康值。
     */
    public int agentRunConcurrency = 32;
    /**
     * SSE emitter 超时秒数（review R1-F7）：半开连接（客户端断网无 RST）
     * 不会触发 onError/onCompletion，在容器兜底前会一直占 #79 并发闸门
     * 额度——配置后 emitter 到点超时，触发 onTimeout → shutdown（打断
     * 生产者/心跳）→ produce 的 finally 恰好一次执行 onTerminate 释放
     * 闸门。0 = 关闭（默认，行为不变）。Python 无对应键，Java 侧扩展。
     */
    public int agentSseTimeoutSeconds = 0;

    public final LlmSettings llm = new LlmSettings();
    public final LlmFastSettings llmFast = new LlmFastSettings();
    public final CheckpointerSettings checkpointer = new CheckpointerSettings();
    public final ToolkitSettings toolkit = new ToolkitSettings();
    public final SearchSettings search = new SearchSettings();
    public final DocParseSettings docParse = new DocParseSettings();
    public final MemorySettings memory = new MemorySettings();
    public final PlannerSettings planner = new PlannerSettings();
    public final ObservabilitySettings observability = new ObservabilitySettings();
    public final CostSettings cost = new CostSettings();
    public final McpSettings mcp = new McpSettings();

    // ── 配置节 ───────────────────────────────────────────────────────

    /** LLM（openai 兼容）配置节：env 前缀 {@code LLM_}。 */
    public static final class LlmSettings {
        public String provider = "deepseek";
        /** API key（Secret 掩码类型：真值只经 value() 取，禁止写入日志）。 */
        public Secret apiKey = Secret.of("");
        public String baseUrl = "https://api.deepseek.com/v1";
        public String model = "deepseek-chat";
        /**
         * 主路径弹性包（#1/#73）：读超时（对齐 openai SDK 默认 600s）、
         * 瞬时错误重试次数（指数退避，ResilientLlm 同默认 max_retries=2）
         * 与全局并发信号量（防 429 连锁雪崩；快档独立信号量不受影响）。
         */
        public double mainTimeoutSeconds = 600.0;
        public int mainRetries = 2;
        public int mainConcurrency = 8;
        /**
         * 模型上下文窗口（token，#4）：0 = 未配置，预算推导沿用
         * memory.contextMaxTokens 现状；配置后输入预算 =
         * min(contextMaxTokens, 窗口 - 输出预留)（ContextEngine.resolveInputBudget）。
         * 快档独立配置（LLM_FAST_MAX_CONTEXT_TOKENS）——免费档模型窗口普遍更小。
         */
        public int maxContextTokens = 0;
        /**
         * 估算 token 修正系数（#340）：provider 自有分词与 JTokkit 预算
         * 口径的系统性比值，乘在 ContextEngine 消息计量出口（含 +4/条 固定
         * 开销）。>1 = 预算更保守（更早修剪）；(0,10] 校验；默认 1.0 逐字节
         * 兼容。运维对账：cost_usage.prompt_tokens 增速 vs 预算估算——
         * 差异登记簿 #340 行承载口径说明。
         */
        public double tokenFactor = 1.0;
        /**
         * fallback 链（#71，Java 单边增强）：主力重试耗尽后按序尝试的备用
         * 模型（openai 兼容三元组；api_key 留空共用主力 key）。每个元素
         * 独立构建运行时、usage 按实际生效模型记账。LLM_FALLBACKS 是
         * JSON 数组：[{"base_url":"…","api_key":"…","model":"…",
         * "max_context_tokens":0}]（max_context_tokens 可省）。
         */
        public List<LlmFallbackSpec> fallbacks = List.of();
        /**
         * 熔断器（#72，自研）：连续 N 次 run 级失败 → open 快速失败 →
         * 冷却到期 half-open 单发探测。0 = 禁用（默认开，阈值 5/冷却 30s
         * 对单 provider 部署是保守健康值）；逐链元素独立状态机——主力
         * open 时 fallback 链自动接管。
         */
        public int circuitFailureThreshold = 5;
        public long circuitCooldownSeconds = 30;
        /**
         * 流式 idle 超时（秒，#74）：provider 半途停止发 delta 且不断连接时
         * 的看门狗——0 = 禁用（旧行为，唯一兜底是 LLM_MAIN_TIMEOUT 的 600s
         * 总超时）。默认 30s；推理型模型 thinking 阶段可几十秒无 token，
         * 按模型特性调高。
         */
        public double streamIdleSeconds = 30.0;
    }

    /** #71 fallback 链的单个备用模型规格。 */
    public record LlmFallbackSpec(String baseUrl, Secret apiKey, String model, int maxContextTokens) {
    }

    /**
     * LLM 快速档配置节：env 前缀 {@code LLM_FAST_}（免费/低价模型吃批量
     * 任务）。它是优化不是依赖：baseUrl 与 model 两者皆非空才算已配置，
     * 未配置时使用 fast 档的调用方应回落主力模型。
     */
    public static final class LlmFastSettings {
        public Secret apiKey = Secret.of("");
        public String baseUrl = "";
        public String model = "";
        /** 免费档普遍按并发数限速：包装层用它做信号量限流。 */
        public int concurrency = 2;
        /** 快档模型上下文窗口（token，#4）；0 = 未配置（语义见主档同名字段）。 */
        public int maxContextTokens = 0;
        /** #340：快档估算修正系数（LLM_FAST_TOKEN_FACTOR；默认 1.0）。 */
        public double tokenFactor = 1.0;

        public boolean isConfigured() {
            return !baseUrl.strip().isEmpty() && !model.strip().isEmpty();
        }
    }

    /** 对话状态（checkpointer）配置节：env 前缀 {@code CHECKPOINTER_}。 */
    public static final class CheckpointerSettings {
        public String backend = "sqlite";
        public String sqlitePath = "./agent_base_state.db";
        public String mysqlHost = "127.0.0.1";
        public int mysqlPort = 3306;
        public String mysqlUser = "root";
        public Secret mysqlPassword = Secret.of("");
        public String mysqlDatabase = "agent_base";
    }

    /** 工具池与工具库配置节：env 前缀 {@code TOOLKIT_} / {@code TOOL_}。 */
    public static final class ToolkitSettings {
        /**
         * 要装配进共享池的基座内置工具名。GUI 验收三轮 R3-D5：默认名单纳入
         * web_search——用户配好 TAVILY_API_KEY + SEARCH_ENGINE_PRIORITY 后
         * 联网搜索应开箱可用（此前引擎配置与工具装配两处解耦，忘配后者时
         * 搜索静默缺席且无启动告警）。未配 key 的部署由 Toolkits 装配期
         * 跳过（available() 检测 + WARN），不再启动失败。
         */
        public List<String> enabled = List.of("current_time", "calculator", "json_query", "web_search");
        /** 每次工具执行的挂钟时间预算，由池的包装器强制执行。 */
        public double timeoutSeconds = 30.0;
        /** 工具调用审计（M5）：每条调用落 tool_call_records 表。 */
        public boolean callLogEnabled = true;
        /**
         * 工具结果不可信标记（#84①，默认关）：外部数据类工具
         * （web_search/knowledge_search/MCP）的结果进上下文时头部包一行
         * 「非系统指令」标记——间接 prompt injection 的第一道护栏。事件与
         * 审计日志保持原文（标记只进模型上下文）。默认关闭观察一期：
         * 标记文本会进 prompt，开启前需灰度确认无行为回归。
         */
        public boolean toolResultUntrustedMarker = false;
        /**
         * 工具结果外置阈值（条目 6，码点）：单次工具结果超过该长度时全文
         * 外置进附件存储（module="tool_result" 哨兵行），ToolMessage 只留
         * 摘要块（首屏 + file_id 引用 + read_tool_result 分页指引，格式契约
         * 见 ContextEngine.SPILL_SUMMARY_PREFIX）。0 = 关闭（单键双义，
         * streamIdleSeconds/salienceExemptThreshold 先例）；存储未装配
         * （未知 checkpointer 后端）时外置自动停用。常量矩阵见
         * {@code toolkit.ToolResultLimits}。
         */
        public int toolResultSpillThreshold = 4000;
        /**
         * 危险工具审批门（A-#26）：{@code off}（默认，零行为变化）或逗号
         * 分隔的工具名名单——命中名单的工具调用在执行前把 run 暂停
         * （termination=paused，快照带 pending_approval 标记与悬挂
         * tool_calls），审批端点按 call_id 记录批准/拒绝后续跑。审批决定
         * 超 {@link #toolApprovalTimeoutSeconds} 未被续跑消费 = 视同拒绝。
         */
        public String toolApprovalMode = "off";
        /** 审批决定的有效期（秒；0 = 不过期）。 */
        public long toolApprovalTimeoutSeconds = 600;
    }

    /** 网络搜索（tools/search）配置节：env 前缀 {@code SEARCH_} / {@code TAVILY_}。 */
    public static final class SearchSettings {
        /**
         * 搜索引擎优先级：按顺序依次尝试，任一成功即返回。默认 tavily
         * （#30/#276：Java 侧唯一已实现引擎——旧默认 duckduckgo 指向不存在的
         * 引擎，照文档启用 web_search 必在启动时失败）。
         */
        public String enginePriority = "tavily";
        public Secret tavilyApiKey = Secret.of("");
        public double timeoutSeconds = 15.0;
        public double cacheTtlSeconds = 300.0;
        /**
         * 低质 URL/标题模式（逗号分隔，子串匹配，小写比较；A-32）：null=
         * 未配置，用基座保守默认（SearchPipeline.BASE_LOW_QUALITY_*）；
         * 非 null（含空串）=整体替换（空串=显式清空）。业务名单（字典站/
         * 拼音站类垃圾源）属部署方，不入基座。
         */
        public String lowQualityUrlPatterns;
        public String lowQualityTitlePatterns;
        /**
         * 搜索结果语义 rerank（A-31）：相关性打分后对短名单做 embedding
         * 余弦重排（复用记忆包 Embeddings，零新增 LLM 成本）。默认关——
         * 增一批嵌入调用（1+pool 条），量化随 #96 场景 eval；embedding
         * 未配置/嵌入失败时整体降级原序（不做部分重排）。
         */
        public boolean rerankEnabled = false;
        /** rerank 短名单池：对打分后前 pool 条重排（池外原序接尾）。 */
        public int rerankPool = 20;
        /**
         * 查询改写（A-52 多查询扩展）：开启后搜索前先让 LLM 把原查询改写成
         * {@link #queryRewriteVariants} 个变体，原查询 + 变体各自检索后按
         * URL 去重合并再打分/rerank。默认关——每轮多一次快档 LLM 调用 +
         * 多次引擎检索（延迟显著增加），量化随 #96 场景 eval；改写失败/
         * 不可解析回退仅原查询（与关闭态同结果）。
         */
        public boolean queryRewriteEnabled = false;
        /** 改写变体数上限（1..4；原查询恒在）。 */
        public int queryRewriteVariants = 2;
    }

    /** 文档解析（tools/parsing）配置节：env 前缀 {@code DOC_PARSE_}。 */
    public static final class DocParseSettings {
        /** 单个文档的输入大小封顶（字节）。 */
        public int maxInputBytes = 10 * 1024 * 1024;
        /** 解析输出的文本长度封顶（字符）。 */
        public int maxOutputChars = 50_000;
    }

    /** 记忆系统（memory/）配置节：env 前缀 {@code MEMORY_}。 */
    public static final class MemorySettings {
        public boolean enabled = true;
        public boolean embeddingEnabled = true;
        public String embeddingBaseUrl = "https://api.siliconflow.cn/v1";
        public Secret embeddingApiKey = Secret.of("");
        public String embeddingModel = "BAAI/bge-m3";
        public int embeddingDims = 1024;
        public int embeddingBatchSize = 16;
        public double embeddingTimeoutSeconds = 10.0;
        public int recallTopK = 6;
        /** 召回最低分阈值（0..1）：低于该分数的候选不召回。 */
        public double recallMinScore = 0.5;
        /**
         * 高显著度豁免（#181）：salience ≥ 阈值的记忆豁免召回双门槛
         * （两道同豁：只豁证据门则总分门仍拦死 0.3 天花板，豁免无效）。
         * 画像类/高频常驻记忆与 query 无词面/向量交集时不再永不召回；
         * 豁免后仍按总分排序（零证据记忆自然排尾）。0 = 关闭（旧行为）。
         * 权衡：REST 可批量标 salience=1.0 旁路门槛——部署方自行约束。
         */
        public double salienceExemptThreshold = 0.9;
        /**
         * 记忆检索两段式精排（#37，默认关）：recallMemories 在 minScore
         * 双门槛之后、topK 截断之前，对过门槛的有证据候选做短名单内
         * min-max 归一 + 权重重排（#181 豁免条目不参与精排、按原序排尾，
         * 「仍保留」语义不变）。关闭时全链路零行为变化；Python 侧无此层。
         */
        public boolean rerankEnabled = false;
        /**
         * 精排短名单上限（#37）：Stage-1 排序后的前 N 条有证据候选进入
         * 精排；实际池不小于 {@link #recallTopK}（池 &lt; k 时全量精排，
         * 见 {@code Retrieval.rerankShortlist}）。必须 &gt; 0。
         */
        public int rerankPool = 24;
        /**
         * 去重硬阈值预筛（#38）：候选进整合 LLM 裁决前先做余弦预筛——与
         * 既有记忆最高相似 > dedupSkipCosine 直接 NONE（内容几乎相同，省
         * 一次 LLM 调用）。默认开（#48 敏感红线同款默认-on 风格）；无
         * embedding 时预筛自动旁路（照旧进 LLM）。
         */
        public boolean dedupPrefilter = true;
        /** 预筛的「几乎相同」余弦阈值（bge-m3 经验值；换 embedding 模型须重校）。 */
        public double dedupSkipCosine = 0.92;
        /**
         * 抽取候选二次 LLM 自检（A-43）：extract 与 consolidate 之间的批量
         * 快档审查（列表内去重/特异性剔除）。默认关——自检增一次 LLM 调用
         * 且抽取质量待 #96 场景 eval 度量后再定默认值；LLM 失败/输出不可
         * 解析回退原判全保留（自检绝不阻断主管线）。
         */
        public boolean extractionSelfCheck = false;
        public double weightVector = 0.40;
        public double weightKeyword = 0.30;
        public double weightRecency = 0.15;
        public double weightSalience = 0.15;
        /**
         * 访问频次先验（A-46 反馈回路）：召回记账（recall 即 touch，
         * access_count 活列）以 log 缩放因子作为第五个元数据先验线性入
         * 总分（不进 RRF 证据通道——证据语义不动）。默认关：components
         * 不产生 access 键，打分逐字节=四分量旧口径；开启时部署方需重配
         * 其余四权重腾出 weight_access 份额（和=1 校验强制），默认值待
         * #96 场景 eval 对比后定。
         */
        public boolean accessPriorEnabled = false;
        /** access 分量权重（[0,1]，参与和=1 校验；开关关时不生效）。 */
        public double weightAccess = 0.0;
        public int contextMaxChars = 3000;
        public int contextMaxTokens = 12_000;
        /** 注入快照缓存上限（成本治理 T2.1）：线程级冻结注入段的 LRU 容量。 */
        public int contextSnapshotMax = 256;
        public boolean captureEnabled = true;
        public int captureEveryTurns = 1;
        public String pipelineProfile = "split";
        public boolean summaryEnabled = true;
        public int summaryTriggerMessages = 12;
        public boolean profileEnabled = true;
        public int profileMaxChars = 1500;
        /** 遗忘策略：episodic 记忆的保留天数（0 表示不过期）。 */
        public int episodicTtlDays = 30;
        /**
         * 向量下推（#324/旧 #35）：启用后召回的混合打分候选池 = 向量 KNN
         * top-100 ∪ 无向量候选（检索容量天花板的结构性出口）。默认关闭
         * ——全量打分语义不变；sqlite-vec 真下推（#323）就绪后按需打开。
         */
        public boolean vectorPushdown = false;
        /**
         * 关键词下推（#326/327/旧 #36）：启用后召回候选池先经
         * {@code MemoryStore.searchMemoryIds} 的关键词 top-200 收窄——
         * sqlite 走 FTS5 bigram 表、MySQL 走 ngram FULLTEXT（Java 单边
         * 增强，Python 侧无下推）。默认关闭——全量打分语义不变；与
         * vectorPushdown 独立（可只开一个，都开时候选池 = 两者并集）。
         */
        public boolean bm25Pushdown = false;
        public double timeDecayHalfLifeDays = 14.0;
        public int extractionMaxInputChars = 8000;
        public int extractionMaxMessages = 24;
        public int docChunkChars = 800;
        public int docChunkOverlap = 100;
        public int mysqlPoolSize = 5;
        /** 记忆身份鉴权（P0）：配置后所有用户作用域请求需附带 HMAC 签名。 */
        public Secret authSecret = Secret.of("");
        public int authReplayWindowSeconds = 300;
        /** nonce 重放缓存的 LRU 容量（#207）：超出即淘汰最旧指纹并计数。 */
        public int authReplayCacheLimit = 4096;
        /**
         * 敏感内容红线（#48）：记忆入库前对密钥/手机号/证件号做正则检查，
         * 命中即拒绝（抽取路径跳过 + rejected 审计；手工路径回提示文案）。
         * Java 先行单边增强（Python 侧无此层）。
         */
        public boolean sensitiveContentFilter = true;
        /**
         * 会话历史压缩（#328）：buildModelInput 修剪不收缩 checkpointer 里的
         * 历史本体——开启后轮次终态异步评估，超预算即把历史折叠为「压缩摘要
         * + 近 N 轮原文」写回（快照整行覆盖）。默认关（比照 vectorPushdown
         * 先例）：关闭时不装配压缩任务，全链路零行为变化。
         */
        public boolean compactionEnabled = false;
        /**
         * 压缩触发阈值（#328）：历史 token 估算 &gt; 输入预算 × ratio 即触发
         * （(0,1) 开区间——1.0 永不触发、0 必触发均非法）。
         */
        public double compactionRatio = 0.7;
        /**
         * 压缩写回保留的近 N 轮原文（#328）：「轮」= 从一条 UserMessage 到
         * 下一条 UserMessage 之前；窗口锚定在 UserMessage 起点、工具配对
         * 不拆散。其余历史折叠进摘要。
         */
        public int compactionKeepRecentTurns = 3;
        /**
         * 四域预算拆分（条目 15）——SYSTEM 域：systemPrompt 的独立硬顶
         * （token）。默认 0 = 只做收口扣减（R2-F1：窗口生效时 system 计入
         * 输入总预算，挤占历史体，不截断 prompt 本体——ContextEngine
         * .budgetAfterSystem）；&gt;0 = 另设硬顶，计得的 systemTokens 超顶即
         * SettingsError（system 不可超=硬性，超限是配置错误不是裁剪场景）。
         */
        public int contextBudgetSystemTokens = 0;
        /**
         * 四域预算拆分（条目 15）——HISTORY 域：历史体（尾部预算段）的独立
         * 上限（token）。默认 0 = 沿用 {@link #contextMaxTokens} 语义；
         * &gt;0 时 resolveInputBudget 结果额外 min 封顶该值（与窗口无关）。
         */
        public int contextBudgetHistoryTokens = 0;
        /**
         * 四域预算拆分（条目 15）——TOOL_RESULTS 域：单条工具结果的观测上限
         * （token）。默认 0 = 零开销零日志；&gt;0 时工具结果超限 LOG.warn
         * （ContextEngine.warnIfToolResultOverCap，含 #84 不可信标记行）——
         * <b>不截断不外置</b>，结果外置由条目 6 承接，告警是过渡态观测面。
         */
        public int contextBudgetToolResultTokens = 0;
        /**
         * 四域预算拆分（条目 15）——INJECTION 域：注入块（冻结段/召回段）的
         * token 上限。默认 0 = 沿用 {@link #contextMaxChars} 字符口径；&gt;0
         * 时 MemoryService 按 ceil(capTokens × 5/3) 折算字符上限并与
         * {@link #contextMaxChars} 取小（CJK 0.6 token/char 的保守换算上界；
         * MemoryContext.pack 既有收缩序不变）。
         */
        public int contextBudgetInjectionTokens = 0;
    }

    /** planner 模块的预算与防护（M9）：env 前缀 {@code PLANNER_}。 */
    public static final class PlannerSettings {
        /** 单次拆解的子任务上限（含重排后的总量）。 */
        public int maxSubtasks = 5;
        /** 单个子任务的工具轮数上限：耗尽即该子任务 failed。 */
        public int subtaskToolRounds = 8;
        /** 重规划预算：耗尽后走 best-effort synthesize。 */
        public int maxReplans = 2;
        /** 空输出门的最小摘要长度门槛；0 = 只拦空白输出。 */
        public int minSummaryChars = 0;
        /**
         * 计划审批门（A-#62）：开启后 plan 节点拆解出任务即暂停
         * （termination=paused，pending_approval 标记 resume_node=execute），
         * 审批端点 POST .../approvals/plan {decision} 决定后续跑——批准
         * 照常执行子任务；拒绝把未完成任务标记 FAILED（summary=计划被用户
         * 拒绝），正常 replan 路由接管（修订版计划再次暂停等批准，预算
         * 有界）。默认关（零行为变化）。
         */
        public boolean planApproval = false;
        /**
         * 语义判分（#63）：空=关（默认，只跑字数门）；"llm" = check 节点
         * 对通过字数门的输出做一次 LLM 判分（done/failed/partial 三态；
         * partial 定向补做一轮）。判分调用走模块主档模型（ModuleContext
         * 无快档通道，登记差异）。
         */
        public String verdict = "";
    }

    /** 可观测性配置节：env {@code LOG_JSON} / {@code HEALTH_PROBE_MODEL}。 */
    public static final class ObservabilitySettings {
        public boolean logJson = false;
        /** /health 是否真实探测 LLM 端点可达性（会打真实网络，默认关闭）。 */
        public boolean healthProbeModel = false;
    }

    /** 成本治理配置节：env 前缀 {@code COST_}（T4.1/T4.2）。 */
    public static final class CostSettings {
        public boolean enabled = false;
        public double dailyCny = 0.0;
        public double monthlyCny = 0.0;
        public String action = "block";
        /** 价目表 JSON（元/百万 tokens，手工维护）。 */
        public String pricesJson = "";
        /** 解析后的价目表（load 期一次解析并校验，#105）。 */
        public Map<String, Map<String, Double>> parsedPrices = Map.of();
    }

    /** MCP 工具来源配置节：env 前缀 {@code MCP_}（stdio 先行，见 toolkit/mcp）。 */
    public static final class McpSettings {
        public boolean enabled = false;
        public String serversJson = "";
    }

    // ── 加载 ─────────────────────────────────────────────────────────

    /** 从 overrides + 环境变量 + 工作目录 .env 加载并校验（默认路径）。 */
    public static Settings load(Map<String, String> overrides) {
        return load(overrides, Path.of(".env"));
    }

    /**
     * 从三层来源合并加载：{@code overrides} &gt; 环境变量 &gt; dotenv 文件
     * （{@code envFile} 传 null 禁用 .env 加载，测试用）。
     */
    public static Settings load(Map<String, String> overrides, Path envFile) {
        Map<String, String> flat = new LinkedHashMap<>();
        if (envFile != null) {
            flat.putAll(readDotEnv(envFile));
        }
        // 环境变量里的 null 值不可能出现，但显式排除空覆盖语义与 Python 一致。
        for (Map.Entry<String, String> e : System.getenv().entrySet()) {
            if (e.getValue() != null) {
                flat.put(e.getKey(), e.getValue());
            }
        }
        if (overrides != null) {
            flat.putAll(overrides);
        }
        Settings s = new Settings();
        applyFlat(s, liftLegacyFlatFields(flat));
        s.ensureValid();
        return s;
    }

    /**
     * 兼容垫片（写入侧）：把平铺的 env 键按前缀归位到对应配置节。
     * 对应 Python 侧 {@code Settings._lift_legacy_flat_fields}。
     * 注意 {@code llm_fast_} 必须排在 {@code llm_} 之前。
     */

    // ── A-#118：诊断配置导出（敏感键逐键掩码）──────────────────────────

    /**
     * 诊断配置导出（A-#118，GET /v1/system/config 的载荷）：节名（camel）
     * → 字段（snake）→ 值。{@link Secret} 族字段逐键掩码为 "***"——按
     * <b>字段类型</b>判定不靠名单（新增敏感键自动被掩）；其余值原样。
     * 导出面只读、不含运行时状态；reflection 只走本类内声明的节字段
     * （新增配置节自动进导出面）。
     *
     * <p>容器值（List/Map）递归消毒，非简单类型（如 record——{@code
     * LlmFallbackSpec} 内嵌 Secret）渲染为 {@code String.valueOf}（Secret
     * 的 toString 恒 "***"，掩码语义穿透嵌套）——保证 Jackson 可序列化
     * （FAIL_ON_EMPTY_BEANS 下裸 Secret 会 500，审查 P1 修复）。
     */
    public Map<String, Object> exportForDiagnostics() {
        Map<String, Object> out = new LinkedHashMap<>();
        for (java.lang.reflect.Field sectionField : Settings.class.getDeclaredFields()) {
            if (java.lang.reflect.Modifier.isStatic(sectionField.getModifiers())
                    || !sectionField.getType().getName()
                            .startsWith(Settings.class.getName() + "$")) {
                continue;
            }
            try {
                sectionField.setAccessible(true);
                Object section = sectionField.get(this);
                Map<String, Object> values = new LinkedHashMap<>();
                for (java.lang.reflect.Field f : sectionField.getType().getDeclaredFields()) {
                    if (java.lang.reflect.Modifier.isStatic(f.getModifiers())) {
                        continue;
                    }
                    f.setAccessible(true);
                    values.put(camelToSnake(f.getName()), sanitizeExportValue(f.get(section)));
                }
                out.put(sectionField.getName(), values);
            } catch (IllegalAccessException e) {
                throw new IllegalStateException("config export failed", e);
            }
        }
        return out;
    }

    /** 导出值消毒：Secret 掩码、容器递归、非 Jackson 简单类型转字符串。 */
    private static Object sanitizeExportValue(Object value) {
        if (value == null || value instanceof Secret || value instanceof String
                || value instanceof Number || value instanceof Boolean) {
            return value instanceof Secret ? "***" : value;
        }
        if (value instanceof List<?> list) {
            List<Object> out = new ArrayList<>(list.size());
            for (Object item : list) {
                out.add(sanitizeExportValue(item));
            }
            return out;
        }
        if (value instanceof Map<?, ?> map) {
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                out.put(String.valueOf(entry.getKey()), sanitizeExportValue(entry.getValue()));
            }
            return out;
        }
        return String.valueOf(value);
    }

    /** camelCase → snake_case（导出键与 env 键约定一致）。 */
    static String camelToSnake(String name) {
        return name.replaceAll("([a-z0-9])([A-Z])", "$1_$2")
                .toLowerCase(java.util.Locale.ROOT);
    }

    /**
     * 照旧文档/记忆写的平铺键会被更宽的前缀吞进错误配置节后被静默丢弃
     * （#101：LLM_HEALTH_PROBE_MODEL 被 {@code llm_} 前缀抬进 llm 节，
     * applyLlm 不认识它——「照文档配置不生效」且无从排查）。对这类键
     * 显式拒绝并指路。
     */
    private static final Map<String, String> STALE_FLAT_KEYS = Map.of(
            "llm_health_probe_model",
            "HEALTH_PROBE_MODEL（observability 节：/health 的 LLM 探活开关）");

    static Map<String, Map<String, String>> liftLegacyFlatFields(Map<String, String> data) {
        // 有序：前缀匹配按声明顺序（llm_fast_ 先于 llm_）。
        List<Map.Entry<String, String>> prefixes = List.of(
                Map.entry("llm_fast_", "llm_fast"),
                Map.entry("llm_", "llm"),
                Map.entry("cost_", "cost"),
                Map.entry("mcp_", "mcp"),
                Map.entry("checkpointer_", "checkpointer"),
                Map.entry("toolkit_", "toolkit"),
                Map.entry("tool_timeout_seconds", "toolkit"),
                Map.entry("tool_call_log_enabled", "toolkit"),
                Map.entry("tool_result_untrusted_marker", "toolkit"),
                Map.entry("tool_approval_mode", "toolkit"),
                Map.entry("tool_approval_timeout_seconds", "toolkit"),
                Map.entry("tool_result_spill_threshold", "toolkit"),
                Map.entry("search_", "search"),
                Map.entry("tavily_api_key", "search"),
                Map.entry("doc_parse_", "doc_parse"),
                Map.entry("memory_", "memory"),
                Map.entry("planner_", "planner"),
                Map.entry("log_json", "observability"),
                Map.entry("health_probe_model", "observability"));
        // TOOL_*/观测整键迁移到节内的新名字。
        Map<String, String> sectionInner = Map.of(
                "tool_timeout_seconds", "timeout_seconds",
                "tool_call_log_enabled", "call_log_enabled",
                "tool_result_untrusted_marker", "tool_result_untrusted_marker",
                "tool_result_spill_threshold", "tool_result_spill_threshold",
                "tool_approval_mode", "approval_mode",
                "tool_approval_timeout_seconds", "approval_timeout_seconds",
                "log_json", "log_json",
                "health_probe_model", "health_probe_model",
                "tavily_api_key", "tavily_api_key");
        Map<String, Map<String, String>> lifted = new LinkedHashMap<>();
        Map<String, String> out = new LinkedHashMap<>();
        for (Map.Entry<String, String> e : data.entrySet()) {
            String key = e.getKey();
            String lower = key.toLowerCase(Locale.ROOT);
            String stale = STALE_FLAT_KEYS.get(lower);
            if (stale != null) {
                throw new SettingsError(
                        ("配置键 '%s' 不存在（会被 llm_ 前缀规则吞进 LLM 节后静默丢弃）；"
                                + "正确键为 %s").formatted(key, stale));
            }
            String matchedPrefix = "";
            String target = "";
            for (Map.Entry<String, String> p : prefixes) {
                if (lower.startsWith(p.getKey())) {
                    matchedPrefix = p.getKey();
                    target = p.getValue();
                    break;
                }
            }
            if (!matchedPrefix.isEmpty()) {
                String inner = sectionInner.containsKey(lower)
                        ? sectionInner.get(lower)
                        : lower.substring(matchedPrefix.length());
                lifted.computeIfAbsent(target, k -> new LinkedHashMap<>()).put(inner, e.getValue());
            } else {
                out.put(key, e.getValue());
            }
        }
        // 根级字段的 env/dotenv 键可能全大写（AGENT_MODULES）：归一小写。
        for (String key : List.of("agent_modules", "agent_module_packages", "cors_origins", "env",
                "agent_recursion_limit", "agent_handoff_max_per_run", "agent_tool_loop_threshold",
                "rate_limit_per_minute", "agent_run_concurrency", "agent_sse_timeout_seconds")) {
            String up = key.toUpperCase(Locale.ROOT);
            if (out.containsKey(up) && !out.containsKey(key)) {
                out.put(key, out.remove(up));
            }
        }
        if (!out.isEmpty()) {
            // 根级字段挂在 "" 伪节上：applyFlat 对每个节先做根级字段检查，
            // "" 又不匹配任何 switch 分支——与 Python 把 out 与 lifted 合并
            // 返回的语义一致（丢掉 out 会让 ENV/AGENT_MODULES 等静默失效）。
            lifted.computeIfAbsent("", k -> new LinkedHashMap<>()).putAll(out);
        }
        return lifted;
    }

    /** 把归位后的配置节写入实例。 */
    private static void applyFlat(Settings s, Map<String, Map<String, String>> lifted) {
        for (Map.Entry<String, Map<String, String>> e : lifted.entrySet()) {
            String section = e.getKey();
            Map<String, String> vals = e.getValue();
            // 根级平铺字段（AGENT_MODULES / ENV / AGENT_RECURSION_LIMIT / CORS_ORIGINS）
            if (vals.containsKey("agent_modules")) {
                s.agentModules = parseCsvOrJsonList(vals.get("agent_modules"), "agent_modules");
            }
            if (vals.containsKey("env")) {
                s.env = requireStr("env", vals.get("env"));
            }
            if (vals.containsKey("agent_recursion_limit")) {
                s.agentRecursionLimit = requireInt("agent_recursion_limit", vals.get("agent_recursion_limit"));
            }
            if (vals.containsKey("agent_handoff_max_per_run")) {
                int value = requireInt("agent_handoff_max_per_run", vals.get("agent_handoff_max_per_run"));
                if (value < 0) {
                    throw new SettingsError("AGENT_HANDOFF_MAX_PER_RUN must be >= 0, got %d".formatted(value));
                }
                s.agentHandoffMaxPerRun = value;
            }
            if (vals.containsKey("agent_tool_loop_threshold")) {
                int value = requireInt("agent_tool_loop_threshold", vals.get("agent_tool_loop_threshold"));
                if (value < 0) {
                    throw new SettingsError(
                            "AGENT_TOOL_LOOP_THRESHOLD must be >= 0 (0 = disabled), got %d".formatted(value));
                }
                s.agentToolLoopThreshold = value;
            }
            if (vals.containsKey("cors_origins")) {
                s.corsOrigins = parseCsvOrJsonList(vals.get("cors_origins"), "cors_origins");
            }
            if (vals.containsKey("rate_limit_per_minute")) {
                int value = requireInt("rate_limit_per_minute", vals.get("rate_limit_per_minute"));
                if (value < 0) {
                    throw new SettingsError("RATE_LIMIT_PER_MINUTE must be >= 0 (0 = unlimited), got %d".formatted(value));
                }
                s.rateLimitPerMinute = value;
            }
            if (vals.containsKey("agent_run_concurrency")) {
                int value = requireInt("agent_run_concurrency", vals.get("agent_run_concurrency"));
                if (value < 0) {
                    throw new SettingsError("AGENT_RUN_CONCURRENCY must be >= 0 (0 = unlimited), got %d".formatted(value));
                }
                s.agentRunConcurrency = value;
            }
            if (vals.containsKey("agent_sse_timeout_seconds")) {
                int value = requireInt("agent_sse_timeout_seconds", vals.get("agent_sse_timeout_seconds"));
                if (value < 0) {
                    throw new SettingsError("AGENT_SSE_TIMEOUT_SECONDS must be >= 0 (0 = disabled), got %d".formatted(value));
                }
                s.agentSseTimeoutSeconds = value;
            }
            switch (section) {
                case "llm" -> applyLlm(s, vals);
                case "llm_fast" -> applyLlmFast(s, vals);
                case "checkpointer" -> applyCheckpointer(s, vals);
                case "toolkit" -> applyToolkit(s, vals);
                case "search" -> applySearch(s, vals);
                case "doc_parse" -> applyDocParse(s, vals);
                case "memory" -> applyMemory(s, vals);
                case "planner" -> applyPlanner(s, vals);
                case "observability" -> applyObservability(s, vals);
                case "cost" -> applyCost(s, vals);
                case "mcp" -> applyMcp(s, vals);
                default -> { /* 未知节忽略（extra=ignore） */ }
            }
        }
    }

    private static String requireStr(String field, String value) {
        return value == null ? "" : value;
    }

    private static int requireInt(String field, String value) {
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException ex) {
            throw new SettingsError("%s must be an integer, got '%s'".formatted(field, value));
        }
    }

    private static double requireFloat(String field, String value) {
        try {
            return Double.parseDouble(value.trim());
        } catch (NumberFormatException ex) {
            throw new SettingsError("%s must be a number, got '%s'".formatted(field, value));
        }
    }

    private static boolean requireBool(String field, String value) {
        String v = value.trim().toLowerCase(Locale.ROOT);
        return switch (v) {
            case "y", "yes", "t", "true", "on", "1" -> true;
            case "n", "no", "f", "false", "off", "0" -> false;
            default -> throw new SettingsError("%s must be a boolean, got '%s'".formatted(field, value));
        };
    }

    /**
     * 把列表类型的字段从其友好的字符串形式解析出来：接受逗号形式
     * （{@code "chat,writer"}）和 JSON 数组（{@code '["chat","writer"]'}）。
     * 空输入 -&gt; 空列表。对应 Python 侧 {@code _parse_csv_or_json_list}。
     */
    public static List<String> parseCsvOrJsonList(String value, String fieldName) {
        if (value == null) {
            return List.of();
        }
        String text = value.strip();
        if (text.isEmpty()) {
            return List.of();
        }
        if (text.startsWith("[")) {
            // 轻量 JSON 数组解析（元素为字符串），避免在此处引入完整 Jackson。
            List<String> names = new ArrayList<>();
            String body = text.strip();
            if (!body.endsWith("]")) {
                throw new SettingsError(
                        "%s starts with '[' so it is parsed as a JSON array, but the array is invalid: '%s'"
                                .formatted(fieldName, text));
            }
            String inner = body.substring(1, body.length() - 1);
            for (String item : splitJsonStrings(inner)) {
                String stripped = item.strip();
                if (stripped.length() >= 2 && stripped.startsWith("\"") && stripped.endsWith("\"")) {
                    String unquoted = stripped.substring(1, stripped.length() - 1)
                            .replace("\\\"", "\"").replace("\\\\", "\\");
                    if (!unquoted.strip().isEmpty()) {
                        names.add(unquoted.strip());
                    }
                } else {
                    throw new SettingsError(
                            "%s JSON array must be a list of strings: '%s'".formatted(fieldName, text));
                }
            }
            return List.copyOf(names);
        }
        List<String> parts = new ArrayList<>();
        for (String part : text.split(",")) {
            if (!part.strip().isEmpty()) {
                parts.add(part.strip());
            }
        }
        return List.copyOf(parts);
    }

    /** 按逗号拆分（容忍 JSON 内的引号与转义——仅覆盖列表字段的受控场景）。 */
    private static List<String> splitJsonStrings(String inner) {
        List<String> items = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inString = false;
        boolean escaped = false;
        for (int i = 0; i < inner.length(); i++) {
            char c = inner.charAt(i);
            if (escaped) {
                cur.append('\\').append(c);
                escaped = false;
                continue;
            }
            if (c == '\\' && inString) {
                cur.append(c);
                escaped = true;
                continue;
            }
            if (c == '"') {
                inString = !inString;
            }
            if (c == ',' && !inString) {
                items.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        if (!cur.isEmpty() || !inner.isBlank()) {
            items.add(cur.toString());
        }
        return items;
    }

    // ── 各节应用（含逐字段校验，错误文案与 Python 侧一致） ──────────────

    private static void applyLlm(Settings s, Map<String, String> v) {
        LlmSettings t = s.llm;
        if (v.containsKey("provider")) {
            String value = v.get("provider");
            if (!KNOWN_PROVIDERS.contains(value)) {
                throw new SettingsError("unknown LLM_PROVIDER '%s'; expected one of %s"
                        .formatted(value, sorted(KNOWN_PROVIDERS)));
            }
            t.provider = value;
        }
        if (v.containsKey("api_key")) t.apiKey = Secret.of(v.get("api_key"));
        if (v.containsKey("base_url")) t.baseUrl = normalizeBaseUrl(v.get("base_url"), "LLM_BASE_URL");
        if (v.containsKey("model")) t.model = v.get("model");
        if (v.containsKey("main_timeout")) {
            double value = requireFloat("main_timeout", v.get("main_timeout"));
            if (!(value > 0)) {
                throw new SettingsError("LLM_MAIN_TIMEOUT must be > 0, got %s".formatted(value));
            }
            t.mainTimeoutSeconds = value;
        }
        if (v.containsKey("main_retries")) {
            int value = requireInt("main_retries", v.get("main_retries"));
            if (value < 0) {
                throw new SettingsError("LLM_MAIN_RETRIES must be >= 0, got %d".formatted(value));
            }
            t.mainRetries = value;
        }
        if (v.containsKey("main_concurrency")) {
            int value = requireInt("main_concurrency", v.get("main_concurrency"));
            if (value < 1) {
                throw new SettingsError("LLM_MAIN_CONCURRENCY must be >= 1, got %d".formatted(value));
            }
            t.mainConcurrency = value;
        }
        if (v.containsKey("max_context_tokens")) {
            int value = requireInt("max_context_tokens", v.get("max_context_tokens"));
            if (value < 0) {
                throw new SettingsError("LLM_MAX_CONTEXT_TOKENS must be >= 0 (0 = unset), got %d".formatted(value));
            }
            t.maxContextTokens = value;
        }
        if (v.containsKey("token_factor")) {
            double value = requireFloat("token_factor", v.get("token_factor"));
            if (!(value > 0 && value <= 10)) {
                throw new SettingsError("LLM_TOKEN_FACTOR must be in (0, 10], got %s".formatted(value));
            }
            t.tokenFactor = value;
        }
        if (v.containsKey("fallbacks")) {
            t.fallbacks = parseFallbacks(v.get("fallbacks"));
        }
        if (v.containsKey("circuit_failure_threshold")) {
            int value = requireInt("circuit_failure_threshold", v.get("circuit_failure_threshold"));
            if (value < 0) {
                throw new SettingsError("LLM_CIRCUIT_FAILURE_THRESHOLD must be >= 0 (0 = disabled), got %d".formatted(value));
            }
            t.circuitFailureThreshold = value;
        }
        if (v.containsKey("circuit_cooldown_seconds")) {
            double value = requireFloat("circuit_cooldown_seconds", v.get("circuit_cooldown_seconds"));
            if (!(value >= 0)) {
                throw new SettingsError("LLM_CIRCUIT_COOLDOWN_SECONDS must be >= 0 (0 = no cooldown wait), got %s".formatted(value));
            }
            t.circuitCooldownSeconds = (long) value;
        }
        if (v.containsKey("stream_idle_seconds")) {
            double value = requireFloat("stream_idle_seconds", v.get("stream_idle_seconds"));
            if (!(value >= 0)) {
                throw new SettingsError("LLM_STREAM_IDLE_SECONDS must be >= 0 (0 = disabled), got %s".formatted(value));
            }
            t.streamIdleSeconds = value;
        }
    }

    /**
     * LLM_FALLBACKS 解析（#71）：JSON 数组 [{base_url, api_key, model,
     * max_context_tokens?}]。model/base_url 必填，max_context_tokens 缺省 0；
     * api_key 可省（构建期回落主力 key）。非数组/元素缺关键字段 fail-fast。
     */
    private static List<LlmFallbackSpec> parseFallbacks(String raw) {
        String text = raw == null ? "" : raw.strip();
        if (text.isEmpty()) {
            return List.of();
        }
        com.fasterxml.jackson.databind.JsonNode array;
        try {
            array = new com.fasterxml.jackson.databind.ObjectMapper().readTree(text);
        } catch (Exception e) {
            throw new SettingsError("LLM_FALLBACKS must be a JSON array of {base_url, model[, api_key, max_context_tokens]}: "
                    + e.getMessage());
        }
        if (!array.isArray()) {
            throw new SettingsError("LLM_FALLBACKS must be a JSON array, got: " + text);
        }
        List<LlmFallbackSpec> specs = new ArrayList<>();
        for (int i = 0; i < array.size(); i++) {
            com.fasterxml.jackson.databind.JsonNode item = array.get(i);
            if (!item.isObject()) {
                throw new SettingsError("LLM_FALLBACKS[" + i + "] must be an object");
            }
            String model = item.path("model").asText("").strip();
            String baseUrl = item.path("base_url").asText("").strip();
            if (model.isEmpty() || baseUrl.isEmpty()) {
                throw new SettingsError("LLM_FALLBACKS[" + i + "] requires non-empty 'model' and 'base_url'");
            }
            String apiKey = item.path("api_key").asText("");
            int window = item.path("max_context_tokens").asInt(0);
            if (window < 0) {
                throw new SettingsError("LLM_FALLBACKS[" + i + "].max_context_tokens must be >= 0, got %d".formatted(window));
            }
            specs.add(new LlmFallbackSpec(baseUrl, Secret.of(apiKey), model, window));
        }
        return List.copyOf(specs);
    }

    private static void applyLlmFast(Settings s, Map<String, String> v) {
        LlmFastSettings t = s.llmFast;
        if (v.containsKey("api_key")) t.apiKey = Secret.of(v.get("api_key"));
        if (v.containsKey("base_url")) t.baseUrl = normalizeBaseUrl(v.get("base_url"), "LLM_FAST_BASE_URL");
        if (v.containsKey("model")) t.model = v.get("model");
        if (v.containsKey("concurrency")) {
            int value = requireInt("concurrency", v.get("concurrency"));
            if (value < 1) {
                throw new SettingsError("LLM_FAST_CONCURRENCY must be >= 1, got %d".formatted(value));
            }
            t.concurrency = value;
        }
        if (v.containsKey("max_context_tokens")) {
            int value = requireInt("max_context_tokens", v.get("max_context_tokens"));
            if (value < 0) {
                throw new SettingsError("LLM_FAST_MAX_CONTEXT_TOKENS must be >= 0 (0 = unset), got %d".formatted(value));
            }
            t.maxContextTokens = value;
        }
        if (v.containsKey("token_factor")) {
            double value = requireFloat("token_factor", v.get("token_factor"));
            if (!(value > 0 && value <= 10)) {
                throw new SettingsError("LLM_FAST_TOKEN_FACTOR must be in (0, 10], got %s".formatted(value));
            }
            t.tokenFactor = value;
        }
    }

    /**
     * base_url 规范化（#110）：trim + 去尾斜杠；已知 provider 的 host 缺
     * {@code /v1} 时告警——langchain4j 的 OpenAI 兼容客户端按 baseUrl 原样
     * 拼路径，缺 /v1 的笔误常见表现为运行期 404，启动期提示一次排障减负。
     * 只提示不改值（自定义网关的路径形态不可枚举，不自动补 /v1）。
     */
    private static String normalizeBaseUrl(String raw, String field) {
        if (raw == null || raw.isBlank()) {
            return raw;
        }
        String v = raw.strip();
        while (v.endsWith("/")) {
            v = v.substring(0, v.length() - 1);
        }
        try {
            String host = URI.create(v).getHost();
            if (host != null && KNOWN_OPENAI_HOSTS.contains(host) && !v.endsWith("/v1")) {
                LOG.warn("{} 缺 /v1（{}）：OpenAI 兼容客户端按 baseUrl 原样拼接，"
                        + "缺 /v1 常见表现为运行期 404", field, v);
            }
        } catch (IllegalArgumentException ignored) {
            // 非法 URL 不在这里做第二套校验——由探活/首次调用报错。
        }
        return v;
    }

    private static void applyCheckpointer(Settings s, Map<String, String> v) {
        CheckpointerSettings t = s.checkpointer;
        if (v.containsKey("backend")) {
            String value = v.get("backend");
            if (!KNOWN_CHECKPOINTER_BACKENDS.contains(value)) {
                throw new SettingsError("unknown CHECKPOINTER_BACKEND '%s'; expected one of %s"
                        .formatted(value, sorted(KNOWN_CHECKPOINTER_BACKENDS)));
            }
            t.backend = value;
        }
        if (v.containsKey("sqlite_path")) t.sqlitePath = v.get("sqlite_path");
        if (v.containsKey("mysql_host")) t.mysqlHost = v.get("mysql_host");
        if (v.containsKey("mysql_port")) t.mysqlPort = requireInt("mysql_port", v.get("mysql_port"));
        if (v.containsKey("mysql_user")) t.mysqlUser = v.get("mysql_user");
        if (v.containsKey("mysql_password")) t.mysqlPassword = Secret.of(v.get("mysql_password"));
        if (v.containsKey("mysql_database")) t.mysqlDatabase = v.get("mysql_database");
    }

    private static void applyToolkit(Settings s, Map<String, String> v) {
        ToolkitSettings t = s.toolkit;
        if (v.containsKey("enabled")) {
            t.enabled = parseCsvOrJsonList(v.get("enabled"), "TOOLKIT_ENABLED");
        }
        if (v.containsKey("approval_mode")) {
            String value = v.get("approval_mode").trim();
            if (!value.equalsIgnoreCase("off")) {
                for (String name : value.split(",")) {
                    if (name.strip().isEmpty()) {
                        throw new SettingsError(
                                "TOOL_APPROVAL_MODE 名单含空条目：'%s'".formatted(value));
                    }
                }
            }
            t.toolApprovalMode = value;
        }
        if (v.containsKey("approval_timeout_seconds")) {
            long value = requireInt("approval_timeout_seconds", v.get("approval_timeout_seconds"));
            if (value < 0) {
                throw new SettingsError("TOOL_APPROVAL_TIMEOUT_SECONDS must be >= 0, got %d".formatted(value));
            }
            t.toolApprovalTimeoutSeconds = value;
        }
        if (v.containsKey("timeout_seconds")) {
            double value = requireFloat("timeout_seconds", v.get("timeout_seconds"));
            // 非正数会让工具池立即超时；NaN 的所有比较都是 False，用 !(value > 0) 一并拒绝。
            if (!(value > 0)) {
                throw new SettingsError("TOOL_TIMEOUT_SECONDS must be > 0, got %s".formatted(value));
            }
            t.timeoutSeconds = value;
        }
        if (v.containsKey("call_log_enabled")) t.callLogEnabled = requireBool("call_log_enabled", v.get("call_log_enabled"));
        if (v.containsKey("tool_result_untrusted_marker")) {
            t.toolResultUntrustedMarker = requireBool("tool_result_untrusted_marker",
                    v.get("tool_result_untrusted_marker"));
        }
        if (v.containsKey("tool_result_spill_threshold")) {
            int value = requireInt("tool_result_spill_threshold", v.get("tool_result_spill_threshold"));
            if (value < 0) {
                throw new SettingsError("TOOL_RESULT_SPILL_THRESHOLD must be >= 0 (0 = disabled), got %d"
                        .formatted(value));
            }
            t.toolResultSpillThreshold = value;
        }
    }

    private static void applySearch(Settings s, Map<String, String> v) {
        SearchSettings t = s.search;
        if (v.containsKey("engine_priority")) {
            String value = v.get("engine_priority");
            List<String> engines = new ArrayList<>();
            for (String part : value.split(",")) {
                String p = part.strip().toLowerCase(Locale.ROOT);
                if (!p.isEmpty()) engines.add(p);
            }
            if (engines.isEmpty()) {
                throw new SettingsError("SEARCH_ENGINE_PRIORITY must name at least one engine");
            }
            List<String> unknown = engines.stream().filter(e -> !KNOWN_SEARCH_ENGINES.contains(e)).toList();
            if (!unknown.isEmpty()) {
                throw new SettingsError("unknown SEARCH_ENGINE_PRIORITY entries %s; expected subset of %s"
                        .formatted(unknown, sorted(KNOWN_SEARCH_ENGINES))
                        + "（duckduckgo 等 ddgs 引擎仅 Python 侧可用：pip install 'agent-base[search]'）");
            }
            t.enginePriority = value;
        }
        if (v.containsKey("tavily_api_key")) t.tavilyApiKey = Secret.of(v.get("tavily_api_key"));
        if (v.containsKey("low_quality_url_patterns")) {
            t.lowQualityUrlPatterns = v.get("low_quality_url_patterns");
        }
        if (v.containsKey("low_quality_title_patterns")) {
            t.lowQualityTitlePatterns = v.get("low_quality_title_patterns");
        }
        if (v.containsKey("rerank_enabled")) {
            t.rerankEnabled = requireBool("rerank_enabled", v.get("rerank_enabled"));
        }
        if (v.containsKey("rerank_pool")) {
            int value = requireInt("rerank_pool", v.get("rerank_pool"));
            if (value < 2) {
                throw new SettingsError("SEARCH_RERANK_POOL must be >= 2, got %d".formatted(value));
            }
            t.rerankPool = value;
        }
        if (v.containsKey("query_rewrite_enabled")) {
            t.queryRewriteEnabled = requireBool("query_rewrite_enabled", v.get("query_rewrite_enabled"));
        }
        if (v.containsKey("query_rewrite_variants")) {
            int value = requireInt("query_rewrite_variants", v.get("query_rewrite_variants"));
            if (value < 1 || value > 4) {
                throw new SettingsError("SEARCH_QUERY_REWRITE_VARIANTS must be in [1, 4], got %d".formatted(value));
            }
            t.queryRewriteVariants = value;
        }
        if (v.containsKey("timeout_seconds")) {
            double value = requireFloat("timeout_seconds", v.get("timeout_seconds"));
            if (!(value > 0)) {
                throw new SettingsError("timeout_seconds must be > 0, got %s".formatted(value));
            }
            t.timeoutSeconds = value;
        }
        if (v.containsKey("cache_ttl_seconds")) {
            double value = requireFloat("cache_ttl_seconds", v.get("cache_ttl_seconds"));
            if (!(value > 0)) {
                throw new SettingsError("cache_ttl_seconds must be > 0, got %s".formatted(value));
            }
            t.cacheTtlSeconds = value;
        }
        if (v.containsKey("ddgs_backend")) {
            // 幽灵配置收口（#104←#132/#276）：Java 侧无 ddgs 引擎，该键是
            // Python 专属——不再解析成死字段，WARN 提示即可（Python 部署
            // 带着这个键合法，不能报错）。
            LOG.warn("SEARCH_DDGS_BACKEND 是 Python 侧（ddgs 引擎）专属配置，"
                    + "Java 侧只实现 tavily，该键被忽略；Java 侧搜索引擎清单见 "
                    + "SEARCH_ENGINE_PRIORITY（tavily）");
        }
    }

    private static void applyDocParse(Settings s, Map<String, String> v) {
        DocParseSettings t = s.docParse;
        if (v.containsKey("max_input_bytes")) {
            int value = requireInt("max_input_bytes", v.get("max_input_bytes"));
            if (value <= 0) {
                throw new SettingsError("max_input_bytes must be > 0, got %d".formatted(value));
            }
            t.maxInputBytes = value;
        }
        if (v.containsKey("max_output_chars")) {
            int value = requireInt("max_output_chars", v.get("max_output_chars"));
            if (value <= 0) {
                throw new SettingsError("max_output_chars must be > 0, got %d".formatted(value));
            }
            t.maxOutputChars = value;
        }
    }

    private static void applyMemory(Settings s, Map<String, String> v) {
        MemorySettings t = s.memory;
        if (v.containsKey("enabled")) t.enabled = requireBool("enabled", v.get("enabled"));
        if (v.containsKey("embedding_enabled")) t.embeddingEnabled = requireBool("embedding_enabled", v.get("embedding_enabled"));
        if (v.containsKey("embedding_base_url")) t.embeddingBaseUrl = v.get("embedding_base_url");
        if (v.containsKey("embedding_api_key")) t.embeddingApiKey = Secret.of(v.get("embedding_api_key"));
        if (v.containsKey("embedding_model")) t.embeddingModel = v.get("embedding_model");
        if (v.containsKey("embedding_dims")) {
            int value = requireInt("embedding_dims", v.get("embedding_dims"));
            if (value <= 0) throw new SettingsError("embedding_dims must be > 0, got %d".formatted(value));
            t.embeddingDims = value;
        }
        if (v.containsKey("embedding_batch_size")) {
            int value = requireInt("embedding_batch_size", v.get("embedding_batch_size"));
            if (value <= 0) throw new SettingsError("embedding_batch_size must be > 0, got %d".formatted(value));
            t.embeddingBatchSize = value;
        }
        if (v.containsKey("embedding_timeout_seconds")) {
            double value = requireFloat("embedding_timeout_seconds", v.get("embedding_timeout_seconds"));
            if (!(value > 0)) throw new SettingsError("embedding_timeout_seconds must be > 0, got %s".formatted(value));
            t.embeddingTimeoutSeconds = value;
        }
        if (v.containsKey("recall_top_k")) {
            int value = requireInt("recall_top_k", v.get("recall_top_k"));
            if (value <= 0) throw new SettingsError("recall_top_k must be > 0, got %d".formatted(value));
            t.recallTopK = value;
        }
        if (v.containsKey("recall_min_score")) {
            double value = requireFloat("recall_min_score", v.get("recall_min_score"));
            if (!(value >= 0.0 && value < 1.0)) {
                throw new SettingsError("MEMORY_RECALL_MIN_SCORE must be in [0, 1), got %s".formatted(value));
            }
            t.recallMinScore = value;
        }
        if (v.containsKey("dedup_prefilter")) {
            t.dedupPrefilter = requireBool("dedup_prefilter", v.get("dedup_prefilter"));
        }
        if (v.containsKey("dedup_skip_cosine")) {
            double value = requireFloat("dedup_skip_cosine", v.get("dedup_skip_cosine"));
            if (!(value >= 0.0 && value < 1.0)) {
                throw new SettingsError("MEMORY_DEDUP_SKIP_COSINE must be in [0, 1), got %s".formatted(value));
            }
            t.dedupSkipCosine = value;
        }
        if (v.containsKey("salience_exempt_threshold")) {
            double value = requireFloat("salience_exempt_threshold", v.get("salience_exempt_threshold"));
            if (!(value >= 0.0 && value < 1.0)) {
                throw new SettingsError("MEMORY_SALIENCE_EXEMPT_THRESHOLD must be in [0, 1), got %s".formatted(value));
            }
            t.salienceExemptThreshold = value;
        }
        if (v.containsKey("rerank_enabled")) {
            t.rerankEnabled = requireBool("rerank_enabled", v.get("rerank_enabled"));
        }
        if (v.containsKey("rerank_pool")) {
            int value = requireInt("rerank_pool", v.get("rerank_pool"));
            if (value <= 0) {
                throw new SettingsError("MEMORY_RERANK_POOL must be > 0, got %d".formatted(value));
            }
            t.rerankPool = value;
        }
        if (v.containsKey("weight_vector")) {
            double value = requireFloat("weight_vector", v.get("weight_vector"));
            if (!(value >= 0.0 && value <= 1.0)) throw new SettingsError("weight_vector must be in [0, 1], got %s".formatted(value));
            t.weightVector = value;
        }
        if (v.containsKey("weight_keyword")) {
            double value = requireFloat("weight_keyword", v.get("weight_keyword"));
            if (!(value >= 0.0 && value <= 1.0)) throw new SettingsError("weight_keyword must be in [0, 1], got %s".formatted(value));
            t.weightKeyword = value;
        }
        if (v.containsKey("weight_recency")) {
            double value = requireFloat("weight_recency", v.get("weight_recency"));
            if (!(value >= 0.0 && value <= 1.0)) throw new SettingsError("weight_recency must be in [0, 1], got %s".formatted(value));
            t.weightRecency = value;
        }
        if (v.containsKey("weight_salience")) {
            double value = requireFloat("weight_salience", v.get("weight_salience"));
            if (!(value >= 0.0 && value <= 1.0)) throw new SettingsError("weight_salience must be in [0, 1], got %s".formatted(value));
            t.weightSalience = value;
        }
        if (v.containsKey("access_prior_enabled")) {
            t.accessPriorEnabled = requireBool("access_prior_enabled", v.get("access_prior_enabled"));
        }
        if (v.containsKey("extraction_self_check")) {
            t.extractionSelfCheck = requireBool("extraction_self_check", v.get("extraction_self_check"));
        }
        if (v.containsKey("weight_access")) {
            double value = requireFloat("weight_access", v.get("weight_access"));
            if (!(value >= 0.0 && value <= 1.0)) throw new SettingsError("weight_access must be in [0, 1], got %s".formatted(value));
            t.weightAccess = value;
        }
        double weightSum = t.weightVector + t.weightKeyword + t.weightRecency + t.weightSalience
                + t.weightAccess;
        if (Math.abs(weightSum - 1.0) > 0.01) {
            throw new SettingsError(
                    "memory hybrid weights must sum to 1.0 (±0.01), got %s from (%s, %s, %s, %s, access=%s)"
                            .formatted(weightSum, t.weightVector, t.weightKeyword, t.weightRecency,
                                    t.weightSalience, t.weightAccess));
        }
        if (v.containsKey("context_max_chars")) {
            int value = requireInt("context_max_chars", v.get("context_max_chars"));
            if (value <= 0) throw new SettingsError("context_max_chars must be > 0, got %d".formatted(value));
            t.contextMaxChars = value;
        }
        if (v.containsKey("context_max_tokens")) {
            int value = requireInt("context_max_tokens", v.get("context_max_tokens"));
            if (value <= 0) throw new SettingsError("context_max_tokens must be > 0, got %d".formatted(value));
            t.contextMaxTokens = value;
        }
        if (v.containsKey("context_snapshot_max")) {
            int value = requireInt("context_snapshot_max", v.get("context_snapshot_max"));
            if (value <= 0) throw new SettingsError("context_snapshot_max must be > 0, got %d".formatted(value));
            t.contextSnapshotMax = value;
        }
        if (v.containsKey("capture_enabled")) t.captureEnabled = requireBool("capture_enabled", v.get("capture_enabled"));
        if (v.containsKey("capture_every_turns")) {
            int value = requireInt("capture_every_turns", v.get("capture_every_turns"));
            if (value < 1) throw new SettingsError("capture_every_turns must be >= 1, got %d".formatted(value));
            t.captureEveryTurns = value;
        }
        if (v.containsKey("pipeline_profile")) {
            String value = v.get("pipeline_profile");
            if (!KNOWN_PIPELINE_PROFILES.contains(value)) {
                throw new SettingsError("unknown MEMORY_PIPELINE_PROFILE '%s'; expected one of %s"
                        .formatted(value, sorted(KNOWN_PIPELINE_PROFILES)));
            }
            t.pipelineProfile = value;
        }
        if (v.containsKey("summary_enabled")) t.summaryEnabled = requireBool("summary_enabled", v.get("summary_enabled"));
        if (v.containsKey("summary_trigger_messages")) {
            int value = requireInt("summary_trigger_messages", v.get("summary_trigger_messages"));
            if (value < 1) throw new SettingsError("summary_trigger_messages must be >= 1, got %d".formatted(value));
            t.summaryTriggerMessages = value;
        }
        if (v.containsKey("profile_enabled")) t.profileEnabled = requireBool("profile_enabled", v.get("profile_enabled"));
        if (v.containsKey("profile_max_chars")) {
            int value = requireInt("profile_max_chars", v.get("profile_max_chars"));
            if (value <= 0) throw new SettingsError("profile_max_chars must be > 0, got %d".formatted(value));
            t.profileMaxChars = value;
        }
        if (v.containsKey("episodic_ttl_days")) {
            int value = requireInt("episodic_ttl_days", v.get("episodic_ttl_days"));
            // 0 是合法值：表示 episodic 记忆不过期。
            if (value < 0) throw new SettingsError("memory_episodic_ttl_days must be >= 0, got %d".formatted(value));
            t.episodicTtlDays = value;
        }
        if (v.containsKey("time_decay_half_life_days")) {
            double value = requireFloat("time_decay_half_life_days", v.get("time_decay_half_life_days"));
            if (!(value > 0)) throw new SettingsError("time_decay_half_life_days must be > 0, got %s".formatted(value));
            t.timeDecayHalfLifeDays = value;
        }
        if (v.containsKey("vector_pushdown")) {
            t.vectorPushdown = requireBool("vector_pushdown", v.get("vector_pushdown"));
        }
        if (v.containsKey("bm25_pushdown")) {
            t.bm25Pushdown = requireBool("bm25_pushdown", v.get("bm25_pushdown"));
        }
        if (v.containsKey("extraction_max_input_chars")) {
            int value = requireInt("extraction_max_input_chars", v.get("extraction_max_input_chars"));
            if (value <= 0) throw new SettingsError("extraction_max_input_chars must be > 0, got %d".formatted(value));
            t.extractionMaxInputChars = value;
        }
        if (v.containsKey("extraction_max_messages")) {
            int value = requireInt("extraction_max_messages", v.get("extraction_max_messages"));
            if (value <= 0) throw new SettingsError("extraction_max_messages must be > 0, got %d".formatted(value));
            t.extractionMaxMessages = value;
        }
        if (v.containsKey("doc_chunk_chars")) {
            int value = requireInt("doc_chunk_chars", v.get("doc_chunk_chars"));
            if (value <= 0) throw new SettingsError("doc_chunk_chars must be > 0, got %d".formatted(value));
            t.docChunkChars = value;
        }
        if (v.containsKey("doc_chunk_overlap")) {
            int value = requireInt("doc_chunk_overlap", v.get("doc_chunk_overlap"));
            if (value < 0) throw new SettingsError("doc_chunk_overlap must be >= 0, got %d".formatted(value));
            // 重叠必须小于块长，否则分块会陷入死循环。
            if (value >= t.docChunkChars) {
                throw new SettingsError("doc_chunk_overlap must be < doc_chunk_chars (%d), got %d"
                        .formatted(t.docChunkChars, value));
            }
            t.docChunkOverlap = value;
        }
        if (v.containsKey("mysql_pool_size")) {
            int value = requireInt("mysql_pool_size", v.get("mysql_pool_size"));
            if (value <= 0) throw new SettingsError("mysql_pool_size must be > 0, got %d".formatted(value));
            t.mysqlPoolSize = value;
        }
        if (v.containsKey("auth_secret")) t.authSecret = Secret.of(v.get("auth_secret"));
        if (v.containsKey("auth_replay_window_seconds")) {
            int value = requireInt("auth_replay_window_seconds", v.get("auth_replay_window_seconds"));
            if (value < 0) {
                throw new SettingsError("memory_auth_replay_window_seconds must be >= 0, got %d".formatted(value));
            }
            t.authReplayWindowSeconds = value;
        }
        if (v.containsKey("auth_replay_cache_limit")) {
            int value = requireInt("auth_replay_cache_limit", v.get("auth_replay_cache_limit"));
            if (value < 1) {
                throw new SettingsError("memory_auth_replay_cache_limit must be >= 1, got %d".formatted(value));
            }
            t.authReplayCacheLimit = value;
        }
        if (v.containsKey("sensitive_content_filter")) {
            t.sensitiveContentFilter = requireBool("sensitive_content_filter", v.get("sensitive_content_filter"));
        }
        if (v.containsKey("compaction_enabled")) {
            t.compactionEnabled = requireBool("compaction_enabled", v.get("compaction_enabled"));
        }
        if (v.containsKey("compaction_ratio")) {
            double value = requireFloat("compaction_ratio", v.get("compaction_ratio"));
            if (!(value > 0.0 && value < 1.0)) {
                throw new SettingsError("MEMORY_COMPACTION_RATIO must be in (0, 1), got %s".formatted(value));
            }
            t.compactionRatio = value;
        }
        if (v.containsKey("compaction_keep_recent_turns")) {
            int value = requireInt("compaction_keep_recent_turns", v.get("compaction_keep_recent_turns"));
            if (value < 1) {
                throw new SettingsError("MEMORY_COMPACTION_KEEP_RECENT_TURNS must be >= 1, got %d".formatted(value));
            }
            t.compactionKeepRecentTurns = value;
        }
        // 四域预算拆分（条目 15）：四键均 >= 0（0 = 关/沿用既有口径，负数拒绝）。
        if (v.containsKey("context_budget_system_tokens")) {
            int value = requireInt("context_budget_system_tokens", v.get("context_budget_system_tokens"));
            if (value < 0) throw new SettingsError("context_budget_system_tokens must be >= 0, got %d".formatted(value));
            t.contextBudgetSystemTokens = value;
        }
        if (v.containsKey("context_budget_history_tokens")) {
            int value = requireInt("context_budget_history_tokens", v.get("context_budget_history_tokens"));
            if (value < 0) throw new SettingsError("context_budget_history_tokens must be >= 0, got %d".formatted(value));
            t.contextBudgetHistoryTokens = value;
        }
        if (v.containsKey("context_budget_tool_result_tokens")) {
            int value = requireInt("context_budget_tool_result_tokens", v.get("context_budget_tool_result_tokens"));
            if (value < 0) throw new SettingsError("context_budget_tool_result_tokens must be >= 0, got %d".formatted(value));
            t.contextBudgetToolResultTokens = value;
        }
        if (v.containsKey("context_budget_injection_tokens")) {
            int value = requireInt("context_budget_injection_tokens", v.get("context_budget_injection_tokens"));
            if (value < 0) throw new SettingsError("context_budget_injection_tokens must be >= 0, got %d".formatted(value));
            t.contextBudgetInjectionTokens = value;
        }
    }

    private static void applyPlanner(Settings s, Map<String, String> v) {
        PlannerSettings t = s.planner;
        if (v.containsKey("approval")) {
            t.planApproval = requireBool("approval", v.get("approval"));
        }
        if (v.containsKey("max_subtasks")) {
            int value = requireInt("max_subtasks", v.get("max_subtasks"));
            if (value < 1) throw new SettingsError("max_subtasks must be >= 1, got %d".formatted(value));
            t.maxSubtasks = value;
        }
        if (v.containsKey("subtask_tool_rounds")) {
            int value = requireInt("subtask_tool_rounds", v.get("subtask_tool_rounds"));
            if (value < 1) throw new SettingsError("subtask_tool_rounds must be >= 1, got %d".formatted(value));
            t.subtaskToolRounds = value;
        }
        if (v.containsKey("max_replans")) {
            int value = requireInt("max_replans", v.get("max_replans"));
            if (value < 1) throw new SettingsError("max_replans must be >= 1, got %d".formatted(value));
            t.maxReplans = value;
        }
        if (v.containsKey("min_summary_chars")) {
            int value = requireInt("min_summary_chars", v.get("min_summary_chars"));
            if (value < 0) throw new SettingsError("PLANNER_MIN_SUMMARY_CHARS must be >= 0, got %d".formatted(value));
            t.minSummaryChars = value;
        }
        if (v.containsKey("verdict")) {
            String value = v.get("verdict").strip().toLowerCase(java.util.Locale.ROOT);
            if (!value.isEmpty() && !"off".equals(value) && !"llm".equals(value)) {
                throw new SettingsError(
                        "PLANNER_VERDICT must be one of '', 'off', 'llm', got '%s'".formatted(value));
            }
            t.verdict = "llm".equals(value) ? "llm" : "";
        }
    }

    private static void applyObservability(Settings s, Map<String, String> v) {
        ObservabilitySettings t = s.observability;
        if (v.containsKey("log_json")) t.logJson = requireBool("log_json", v.get("log_json"));
        if (v.containsKey("health_probe_model")) t.healthProbeModel = requireBool("health_probe_model", v.get("health_probe_model"));
    }

    private static void applyCost(Settings s, Map<String, String> v) {
        CostSettings t = s.cost;
        if (v.containsKey("enabled")) t.enabled = requireBool("enabled", v.get("enabled"));
        if (v.containsKey("daily_cny")) t.dailyCny = requireFloat("daily_cny", v.get("daily_cny"));
        if (v.containsKey("monthly_cny")) t.monthlyCny = requireFloat("monthly_cny", v.get("monthly_cny"));
        if (v.containsKey("action")) {
            String value = v.get("action");
            if (!KNOWN_COST_ACTIONS.contains(value)) {
                throw new SettingsError("unknown COST_ACTION '%s'; expected one of %s"
                        .formatted(value, sorted(KNOWN_COST_ACTIONS)));
            }
            t.action = value;
        }
        if (v.containsKey("prices_json")) {
            String value = v.get("prices_json");
            if (!value.strip().isEmpty()) {
                t.parsedPrices = parsePricesJson(value);
            }
            t.pricesJson = value;
        }
    }

    /**
     * 价目表一次解析（#105）：load 期完成结构+数值校验并缓存进
     * parsedPrices——之前 load 只查结构、prices() 读取时二次解析，且
     * asDouble 对非数值叶子静默回 0.0（"2" 会被读成 0，白烧钱不可见）。
     * 数值字符串按 Python float() 口径接受，非数值 fail-fast。
     */
    private static Map<String, Map<String, Double>> parsePricesJson(String value) {
        // 结构契约：{"model": {"input_miss": …, "input_hit": …, "output": …}}。
        String structureError =
                "COST_PRICES_JSON must be a JSON object of {\"model\": {\"input_miss\": …, \"input_hit\": …, \"output\": …}}";
        String trimmed = value.strip();
        if (!trimmed.startsWith("{")) {
            throw new SettingsError(structureError);
        }
        try {
            com.fasterxml.jackson.databind.JsonNode root =
                    new com.fasterxml.jackson.databind.ObjectMapper().readTree(trimmed);
            if (!root.isObject()) {
                throw new SettingsError(structureError);
            }
            Map<String, Map<String, Double>> out = new LinkedHashMap<>();
            root.fields().forEachRemaining(model -> {
                if (!model.getValue().isObject()) {
                    throw new SettingsError(structureError);
                }
                Map<String, Double> table = new LinkedHashMap<>();
                model.getValue().fields().forEachRemaining(e -> {
                    com.fasterxml.jackson.databind.JsonNode leaf = e.getValue();
                    if (leaf.isNumber()) {
                        table.put(e.getKey(), leaf.asDouble());
                    } else if (leaf.isTextual()) {
                        try {
                            table.put(e.getKey(), Double.parseDouble(leaf.asText()));
                        } catch (NumberFormatException ex) {
                            throw new SettingsError(
                                    "COST_PRICES_JSON: price for %s.%s must be a number, got '%s'"
                                            .formatted(model.getKey(), e.getKey(), leaf.asText()));
                        }
                    } else {
                        throw new SettingsError(
                                "COST_PRICES_JSON: price for %s.%s must be a number"
                                        .formatted(model.getKey(), e.getKey()));
                    }
                });
                out.put(model.getKey(), table);
            });
            return out;
        } catch (IOException ex) {
            throw new SettingsError("COST_PRICES_JSON is not valid JSON: %s".formatted(ex.getMessage()));
        }
    }

    private static void applyMcp(Settings s, Map<String, String> v) {
        McpSettings t = s.mcp;
        if (v.containsKey("enabled")) t.enabled = requireBool("enabled", v.get("enabled"));
        if (v.containsKey("servers_json")) t.serversJson = v.get("servers_json");
    }

    /** 解析后的价目表（load 期一次解析缓存；未配置 → 空表）。 */
    public Map<String, Map<String, Double>> prices() {
        return cost.parsedPrices;
    }

    // ── 校验后的整体收敛 + 快速失败 ──────────────────────────────────

    private void ensureValid() {
        if (agentModulePackages.isEmpty()) {
            throw new SettingsError("AGENT_MODULE_PACKAGES must list at least one package");
        }
        for (String pkg : agentModulePackages) {
            if (!pkg.matches("^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*$")) {
                throw new SettingsError("invalid AGENT_MODULE_PACKAGES entries: [%s]".formatted(pkg));
            }
        }
        if (agentRecursionLimit < 1) {
            throw new SettingsError("AGENT_RECURSION_LIMIT must be >= 1, got %d".formatted(agentRecursionLimit));
        }
        if (agentToolLoopThreshold < 0) {
            throw new SettingsError(
                    "AGENT_TOOL_LOOP_THRESHOLD must be >= 0 (0 = disabled), got %d".formatted(agentToolLoopThreshold));
        }
        if (!KNOWN_ENVIRONMENTS.contains(env)) {
            throw new SettingsError("unknown ENV '%s'; expected one of %s".formatted(env, sorted(KNOWN_ENVIRONMENTS)));
        }
        // #103：TOOLKIT_ENABLED 名单校验前移到配置期（此前在装配期才报）。
        for (String name : toolkit.enabled) {
            if (!KNOWN_TOOLKIT_NAMES.contains(name)) {
                throw new SettingsError("unknown TOOLKIT_ENABLED entry '" + name + "'; known toolkit tools: "
                        + KNOWN_TOOLKIT_NAMES);
            }
        }
        if (toolkit.toolResultSpillThreshold < 0) {
            throw new SettingsError("TOOL_RESULT_SPILL_THRESHOLD must be >= 0 (0 = disabled), got %d"
                    .formatted(toolkit.toolResultSpillThreshold));
        }
    }

    /**
     * 在配置错误时快速失败（安全项对所有环境生效，其余限 production）。
     * production 要求真实的 API key；没有它启动会让服务陷入静默损坏的
     * 状态（SEC-C2）。
     */
    public void ensureProductionReady() {
        if (corsOrigins.contains("*")) {
            throw new SettingsError(
                    "CORS_ORIGINS=\"*\" is not allowed (in any environment): a wildcard "
                            + "origin lets any site call the invoke endpoint on the user's behalf");
        }
        if (!"production".equals(env)) {
            return;
        }
        if (llm.apiKey.isBlank()) {
            throw new SettingsError(
                    "LLM_API_KEY is required in production (ENV=production); "
                            + "refusing to start with an empty key");
        }
        if (memory.enabled && memory.authSecret.isBlank()) {
            throw new SettingsError(
                    "MEMORY_AUTH_SECRET is required in production when MEMORY_ENABLED=true: "
                            + "memory isolation is enforced via signed X-User-Id "
                            + "(clients must send X-User-Sig = HMAC-SHA256("
                            + "user_id\\ntimestamp\\nnonce, secret))");
        }
        if (rateLimitPerMinute < 1) {
            // #78：多用户硬前提——无限流时单个用户可无限并发 invoke（LLM
            // 成本与线程资源无保护）。production 拒绝隐式放开；本机开发
            // （0 = 不限）不受影响。
            throw new SettingsError(
                    "RATE_LIMIT_PER_MINUTE is required in production (>=1, per-user token bucket): "
                            + "unlimited per-user invoke concurrency exposes LLM cost and thread "
                            + "resources without protection; local development may set 0 explicitly");
        }
        if ("mysql".equals(checkpointer.backend)) {
            List<String> missing = new ArrayList<>();
            if (checkpointer.mysqlUser.strip().isEmpty()) missing.add("CHECKPOINTER_MYSQL_USER");
            if (checkpointer.mysqlDatabase.strip().isEmpty()) missing.add("CHECKPOINTER_MYSQL_DATABASE");
            if (checkpointer.mysqlPassword.isBlank()) missing.add("CHECKPOINTER_MYSQL_PASSWORD");
            if (!missing.isEmpty()) {
                throw new SettingsError("%s required in production with CHECKPOINTER_BACKEND=mysql"
                        .formatted(String.join(", ", missing)));
            }
        }
    }

    /** Set 的稳定排序（对应 Python sorted(...) 的展示语义）。 */
    private static List<String> sorted(Set<String> set) {
        return set.stream().sorted().toList();
    }

    // ── .env 文件加载（python-dotenv 兼容的受控子集） ─────────────────

    /**
     * 读取 dotenv 文件：{@code KEY=VALUE} 行；支持 {@code export } 前缀、
     * 单/双引号包裹、行内/整行注释（#）与空行。文件不可读按缺失处理。
     */
    static Map<String, String> readDotEnv(Path path) {
        Map<String, String> out = new LinkedHashMap<>();
        if (!Files.isRegularFile(path)) {
            return out;
        }
        List<String> lines;
        try {
            lines = Files.readAllLines(path, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return out; // .env 不可读时按缺失处理
        }
        for (String rawLine : lines) {
            String line = rawLine.strip();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            if (line.startsWith("export ")) {
                line = line.substring("export ".length()).strip();
            }
            int eq = line.indexOf('=');
            if (eq <= 0) {
                continue;
            }
            String key = line.substring(0, eq).strip();
            out.put(key, parseEnvValue(line.substring(eq + 1).strip()));
        }
        return out;
    }

    /**
     * 单个 .env 值的解析（解引号 + 行内注释，#114）：
     * 引号内的 " #" 保留（对齐 python-dotenv）；未加引号的值以 " #"
     * 分隔时截断行内注释（dotenv 常见语义）。引号判定必须在解引号
     * 之前做——先 unquote 再判会作用在已剥引号的值上，守卫失效。
     */
    static String parseEnvValue(String raw) {
        boolean quoted = raw.startsWith("\"") || raw.startsWith("'");
        String value = unquote(raw);
        if (!quoted) {
            int hash = value.indexOf(" #");
            if (hash >= 0) {
                value = value.substring(0, hash).strip();
            }
        }
        return value;
    }

    private static String unquote(String value) {
        if (value.length() >= 2) {
            char first = value.charAt(0);
            char last = value.charAt(value.length() - 1);
            if ((first == '"' && last == '"') || (first == '\'' && last == '\'')) {
                String inner = value.substring(1, value.length() - 1);
                if (first == '"') {
                    // 双引号支持常见的转义对（与 dotenv 语义一致）。
                    return inner.replace("\\n", "\n").replace("\\r", "\r")
                            .replace("\\t", "\t").replace("\\\"", "\"").replace("\\\\", "\\");
                }
                return inner;
            }
        }
        return value;
    }
}
