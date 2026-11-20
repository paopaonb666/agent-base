# ADR-014：miner 数据挖掘管线（五阶段图 + 断点续跑）

状态：已采纳（0.5.x）
日期：2026-11-19
关联：ADR-002（模块契约）、ADR-005（审批门）、ADR-012（Redis 治理状态）、
ADR-013（消息树）、`core/config.py` MinerSettings、
`src/agent_base/modules/miner/`

## 背景

实体挖掘类任务（"把某人才名单挖成结构化表格"）在 chat 的单轮 ReAct
循环里跑出了架构级失败：46 次搜索、26 次 LLM 调用后，原始搜索摘要
（单条 8k–13k 字符）把上下文灌满，模型把预算耗在复述来源上，最终产出
是"对话文本"而非"数据集"。根因：**ReAct 循环没有结构化状态累积**——
搜索结果不沉淀为数据、无法逐实体续跑、产出永远不可机读。

## 决策

### 1. 专用模块而非 chat 增强

miner 是独立 AgentModule（ADR-002 五步接入），五阶段线性图
`scope → discover → extract → merge → report`。chat 循环保持通用对话
语义；挖掘的"结构化状态累积"由图状态（candidates/records 通道）承载。

### 2. 节点内有界扇出，不用 Send API

抽取扇出 = `asyncio.gather` + `Semaphore(extract_concurrency)` 内联在
extract 节点里，外层图恒定 5 个节点步——recursion_limit 不随候选数
膨胀（与 planner 的"内联 ReAct"决策同源）。Send API 会把每个候选变
成独立 super-step，步数预算与成本核算都被候选数放大；放弃。

### 3. 正文抓取走 MCP fetch server

基座零抓取能力（SearchResult 只有 title/url/snippet）。选型对比：
自建 httpx 工具（要自己处理 HTML→文本、编码、反爬）、Tavily /extract
（按次计费且只覆盖 Tavily 搜到的页）、**MCP fetch server（选定）**——
`mcp-server-fetch` 的正文简化（readability）质量好，走既有
`MCP_SERVERS_JSON` 路径零代码接入，工具自动获得池的全部治理
（超时/审计/熔断/向量路由）。fetch 失败降级为搜索摘要抽取（extract
节点两级正文来源），降级原因写入记录 notes 与 errors——透明披露。

### 4. 结构化输出契约

`with_structured_output(SeedPlan/CandidateList/RecordDraft)`——仓库
首次引入结构化输出。字段名用英文标识符（tool-calling 协议对参数名
敏感），中文表头在 report 渲染层映射。抽取纪律写死在提示词：**只依据
正文、宁缺勿造**；"导师"字段仅当正文明确表述时填写。

### 5. 幂等续跑：节点内跳过，不靠新端点语义

extract 跳过 `status == "done"` 的候选——任何时刻流中断/进程重启，
`POST /{module}/threads/{thread_id}/continue` 以 `astream(None, config)`
从最后 checkpoint 重放未完成节点，已抽取候选零重复消耗。与 resume
（ADR-005 审批门）分工：resume 要求 pending interrupt（409 拒绝普通
续跑），continue 要求已有落盘状态（404 拒绝未知线程），二者互不越界。

### 6. 进度走 PlanEvent 契约 + plan_snapshots 表

展示任务表 = 阶段行（发现候选/合并去重/生成报告）+ 每候选一行，经
既有 `plan` SSE 事件全量推送（前端零改动整表替换）；进度快照照
planner 的旁路模式落 `plan_snapshots` 表（写失败只记日志）。

### 7. 产物三件套，正文永不进对话

report 节点确定性渲染（无 LLM）：CSV（utf-8-sig，Excel 直开）+
JSON（下游消费）+ Markdown（对话内直接可读），写 `MINER_ARTIFACT_DIR`；
最终 AI 消息只含产物路径、数量摘要与冲突提示。原始网页正文只进抽取
通道，永不进对话上下文——这是与 chat 循环的本质分界。

### 8. 合并去重的保守语义

去重键 = NFKC 归一（姓名, 单位）；同键记录按置信度取最优为基底，
**差异化字段一律披露进备注（`[冲突]` 标记）并整体降级为组内最低置信
度**，绝不静默取舍；纯冗余重复（无差异字段）不算冲突。宁可多留一行
人工复核，不可错并两个人。

### 9. 融入 chat 主入口：意图路由，而不是新入口

 miner 不是用户要切换的"另一个模块"——**长任务能力长在 chat 主入口
里**。复用 M9 难度分流的 sanctioned 机制（决策 5：mode 只决定调哪张
图，thread 前缀 / 记忆 agent_id / 树回写 / thread_index 属主全部维持
请求模块不变），auto 模式（UI 默认）下的路由优先级：

```
挖掘意图（规则命中）→ miner 图
否则 长消息 >200 字 / 带附件 → planner 图
否则 → chat 图
```

- **判定是规则不是 LLM**（`core/task_routing.py` + 可配置正则
  `TASK_ROUTING_PATTERNS`）：判错代价不对称——普通对话误入 miner
  白付搜索成本，挖掘目标漏判只是回到旧行为，故默认模式保守（挖掘类
  动词 + 名单类宾语的近邻共现、多字段枚举、表格化诉求）；
- **静默降级与 planner 同款**：miner 不在 `AGENT_MODULES` 或
  `TASK_ROUTING_ENABLED=false` 时回落原启发链，行为与升级前逐字节一致；
- **`mode="chat"` 是显式出口**：命中意图也不分流（普通对话语义保留）；
- **重发（regenerate）看原文**：重发既有 human 节点时消息为空，路由
  回溯该节点原文判定——否则重发一个挖掘轮会掉回 chat 图；
- **穿插续聊天然可用**：挖掘轮结束后同线程追问（"哪些是高校的？"）
  不命中意图 → chat 图接手，messages 通道对两个图同构（决策 5）。

被否：把 mining 图内联进 chat 模块的 build_graph（chat 图承担双职责，
所有 chat 请求背上 miner 的节点装配）；前端强制 supervisor 编排（多
一次模型决策、行为不可预测）。

## 后台批跑

scheduler job type `miner_batch`（`SCHEDULER_JOBS_JSON` 声明）：目标
清单逐条跑完整管线，线程 id = 目标哈希（重跑=续跑），Redis 全局锁
多实例去重，单目标失败不中断批次。

## 明确不做

- 前端产物下载按钮（消息内路径已可用；后续可挂 files.py 的 raw 端点模式）
- 每任务动态 schema（固定 10 字段 + notes 兜底）
- Tavily /extract 引擎 fallback（MCP fetch 已满足）

## 修订（2026-11-20，实战审查驱动）

运行三个真实挖掘后复核（产物六成骨架行、5 次运行 2 次死跑），本 ADR
的决策 5 与决策 6 在最关键的失败点上不成立，按以下修订补齐：

### 修订 1：候选级断点续跑落在旁路表（补强决策 5/6）

决策 5 的"已抽取候选零重复消耗"只覆盖"extract 已提交、merge/report
中断"的窄窗口——extract 的状态只在节点返回时提交，分钟级 extract
节点中途断流/崩溃会整批重付。修订：extract 逐候选完成即
`emit_plan` + 落 `plan_snapshots`（record 嵌入候选任务行，带
`candidate_id` 血缘键；`emit_plan` 按契约剥离非契约字段，SSE 不变），
节点中止时收割已完成 future 后再上抛；节点入口按旁路快照收割跳过
已完成候选。副作用：`plan_snapshots` 的 miner 任务行带两个非契约字段
（`candidate_id`/`record`），plan 端点与前端不可见。

### 修订 2：薄记录补源回路（数据质量主修复）

真实产物中骨架行（仅姓名+年度）的主因：discover 接受栏目页当支撑
链接，extract 抓到入口页后正文无详情、降级摘要也只有一句话，记录
仍以 `done`/中置信出货——纪律执行得越好，越放大上游来源质量问题。
修订：首源抽取的非空实质字段 ≤1 时定向补搜一次（`MINER_THIN_EXTRACT_RETRY`，
默认开），字段级择优合并（首源权威性不变，只填空字段），notes 披露。

### 修订 3：失败语义（空产出不出货、垃圾正文不入模）

- records 为空：不写产物、不标 `finished`（batch 不误跳过），返回
  含首要原因的失败摘要——"挖掘完成：0 条"的空三件套是误导性出货；
- 池的空结果指引/黑名单短路文案按特征识别为无正文，不再喂给抽取
  模型（垃圾进垃圾出）。

### 修订 4：运行互斥与二次挖掘

- 同线程同时只允许一个图执行流（进程内锁；invoke/continue/resume
  认领，流终结释放）——并发流会交错写同一 checkpointer 线程；
- scope 节点重置数据面通道：同线程第二次挖掘从干净状态起跑，records
  不再跨目标合流（此前两次挖掘的数据混进同一份产物文件）。

### 修订 5：外围（路由、进度、批跑）

- 路由默认正则收紧（否定守卫 + 实体名词宾语 + 三字段共现）：旧默认
  对日常对话 4/9 误伤，与"判错代价不对称故默认保守"的声称相反；
- extract 逐候选 emit + persist：任务表"逐行翻状态"不再只在节点结束
  瞬间成立；
- `/plan` 端点读快照不再要求 planner 在位（miner-only 部署此前恒 503）；
- `miner_batch` 全局锁补续租心跳（TTL/3，compare-and-expire）——多目标
  批时长必然超过默认 TTL，无续租会让另一实例重复跑全量批（夜间批
  同款修复此前只修了一半）。
