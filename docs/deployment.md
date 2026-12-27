# 部署指南

本文覆盖 agent-base 的三种部署形态、环境变量最小集、健康与指标口径、
数据库迁移、身份安全，以及容器用法。**多 worker 共享层**（Redis，ADR-012）
自 0.4 起默认开启：nonce 防重放、记忆捕获锁与注入快照跨进程共享；
未启用 Redis 时全部回退进程内实现（单进程口径，见下文口径表）。

## 1. 三种部署形态

| 形态 | 入口 | 适用场景 | 状态存储 | 身份 |
| --- | --- | --- | --- | --- |
| CLI 单机 | `python -m agent_base` | 本机自用、脚本化、快速验证 | `mysql` 或 `memory` | 无（单用户） |
| HTTP 单进程 | `uvicorn agent_base.entrypoints.server:app` | 配合 agent-base-ui / 自建前端，单机多用户 | `mysql`（默认）；Redis（治理状态，默认开） | `HmacHeaderAuth`（`X-User-Id` + `X-User-Sig`） |
| 容器（app + MySQL + Redis） | `docker compose up` | 可复现部署、迁移与升级 | `mysql` + `redis` | 同上；生产必须配 `MEMORY_AUTH_SECRET` |

### CLI 单机

```bash
pip install -e ".[dev]" -e packages/agent-base-memory   # 记忆子系统是独立包
cp .env.example .env            # 至少填 LLM_API_KEY
python -m agent_base --module chat --message "你好"
```

CLI 不注入记忆上下文、不跑记忆形成管线、不支持附件与多用户作用域——
这些能力只在 HTTP 入口提供（见 `docs/design-review.md` H4）。

### HTTP 单进程

```bash
uvicorn agent_base.entrypoints.server:app --host 0.0.0.0 --port 8000
```

默认 `CHECKPOINTER_BACKEND=mysql`（ADR-016；sqlite 后端已移除，残留旧值
会启动失败并给出迁移指引）。需要先跑两条迁移链建表（见「数据库迁移」）。
TLS 由前置反向代理终止，应用不内置证书管理。

### 容器（app + MySQL 8.0 + Redis 7.4）

```bash
cp .env.example .env            # 填 LLM_API_KEY / MEMORY_AUTH_SECRET
docker compose up --build
```

`docker-compose.yml` 定义三个服务：`app`（本仓库镜像，非 root，8000 端口）、
`mysql`（`mysql:8.0`，utf8mb4，健康检查，命名卷）与 `redis`（`redis:7.4`，
AOF 持久化，健康检查，命名卷——承载治理状态共享，ADR-012）。`app` 在启动前
依次执行两条迁移链（基座 `alembic upgrade head`、记忆包
`alembic -c memory-alembic/alembic.ini upgrade head`），然后以 uvicorn 起服务。
数据库凭据通过 `.env` 注入，不烘进镜像。

## 2. 环境变量最小集

完整清单见 `.env.example`（配置契约）。生产部署至少需要：

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `ENV` | 是 | `development` 或 `production`；production 会启用快速失败校验 |
| `LLM_API_KEY` | 是 | production 缺失即拒绝启动；不允许弱默认值 |
| `LLM_BASE_URL` / `LLM_MODEL` | 是 | OpenAI 兼容端点与模型名（provider 只做拼写校验，不改变客户端） |
| `LLM_PROVIDER` | 否 | `deepseek` / `zhipu` / `openai-compatible`，默认 `deepseek` |
| `AGENT_MODULES` | 是 | 逗号分隔的模块清单，顺序即装配顺序（默认 `chat,writer`） |
| `AGENT_MODULE_PACKAGES` | 否 | 模块查找包，逗号分隔、靠前者优先（默认 `agent_base.modules`）；独立发行包里的模块在这里登记 |
| `CHECKPOINTER_BACKEND` | 是 | `mysql`（默认）/ `memory`；`sqlite` 已移除（ADR-016），残留旧值启动失败并给出迁移指引 |
| `CHECKPOINTER_MYSQL_*` | mysql（默认）时 | host / port / user / password / database；要求 MySQL ≥ 8.0.19 |
| `MEMORY_EMBEDDING_CACHE_SIZE` | 否 | 单条查询向量的 LRU 缓存条数（默认 2048，0 = 关闭）：命中省一次远端 embedding 往返 |
| `MEMORY_ENABLED` | 否 | 默认 `true`；为 `true` 时必须装好 `agent-base-memory`，缺包即启动失败；设 `false` 则不发现、不导入 |
| `MEMORY_AUTH_SECRET` | production 且记忆开启时 | 缺失即拒绝启动；用于 `X-User-Sig` HMAC |
| `REDIS_ENABLED` / `REDIS_URL` | 否 | 治理状态共享层（ADR-012），默认开启；连不上即拒绝启动（启用即承诺）。本地裸跑没有 Redis 时设 `REDIS_ENABLED=false` 回退单进程口径 |
| `CORS_ORIGINS` | 否 | 允许的前端来源，默认 `http://localhost:3000`；禁止 `*` |
| `LOG_JSON` | 否 | 生产建议 `true`，输出结构化 JSON 日志 |

> 记忆后端跟随 `CHECKPOINTER_BACKEND`：选 `mysql` 时记忆、工具审计、
> 上传文件与计划快照都落同一个 MySQL；选 `memory` 时全部不持久化。
>
> **ADR-016 迁移说明**：sqlite 后端已移除，现有 SQLite 库（如
> `agent_base_state.db`）**不做数据迁移**——这是停止支持，不是搬数据。
> 需要保留历史对话的话，langgraph 官方 checkpoint 表在两种后端结构一致，
> 可另行编写逐行搬运脚本（BLOB 与时间列的类型映射需验证），独立任务。
>
> 同一个库里有两张版本表：`alembic_version`（基座：checkpointer、工具审计、
> 上传、线程索引、计划快照）与 `alembic_version_memory`（记忆包：六张记忆表）。
> 两者独立升级，互不阻塞。

## 3. 健康与指标

### `GET /health`

返回 `{"status": "ok" | "degraded", "components": {...}}`，HTTP 状态码恒为 200：

| 组件 | 取值 | 含义 |
| --- | --- | --- |
| `checkpointer` | `ok` / `error` / `unconfigured` | 探一次 `aget_tuple` |
| `model` | `ok` / `error` / `unconfigured` / `misconfigured` | 默认只做配置检查；`LLM_HEALTH_PROBE_MODEL=true` 才真实探活（30s 缓存） |
| `memory` | `ok` / `degraded` / `error` | 仅 `MEMORY_ENABLED=true` 时出现；缺席不算降级 |
| `redis` | `ok` / `error` | 仅 `REDIS_ENABLED=true` 时出现（ADR-012）；ping 失败算 degraded |

容器 `HEALTHCHECK` 只验证 HTTP 可应答（存活探针）。**就绪探针**应解析
响应体并判断 `status == "ok"`——数据库断连时服务仍应被摘流，而不是继续接请求。

### `GET /metrics`

Prometheus 文本格式，主要指标：

- `http_requests_total{method,route,status}` / `http_request_duration_seconds`（route 用模板，避免基数爆炸）
- `tool_calls_total{tool,outcome}`、`memory_operations_total{op,outcome}`
- `cache_hits_total{cache}` / `cache_misses_total{cache}` / `cache_errors_total{cache}`（cache 封闭集：embedding / snapshot / bm25 / tool_vectors）
- `redis_commands_total{cmd,status}` / `redis_command_duration_seconds{cmd}`（Redis 原语层埋点）
- `lock_wait_seconds{lock}` / `lock_hold_seconds{lock}` / `lock_timeouts_total{lock}`（lock 封闭集：run / tree / capture）
- `auth_nonce_replay_total` / `auth_nonce_redis_fallback_total` / `sse_mirror_dropped_total` / `rate_limit_rejected_total` / `idempotency_conflicts_total`
- `log_queue_*`（仅在 `LOG_QUEUE_ENABLED=true` 时出现，见 §4c）

指标是**进程内聚合**：多 worker 时需在采集侧按 instance 聚合，不能假设单点数值。

## 4. 单进程口径表（REDIS_ENABLED=false 时）

| 能力 | 作用域 | 进程重启 | 多 worker / 多副本 |
| --- | --- | --- | --- |
| nonce 防重放 | 每个 `HmacHeaderAuth` 实例，LRU 4096 | 丢失 | 多 worker 需网关侧防重放或自定义 `AuthBackend` |
| `/metrics` | 进程内计数器 | 归零 | 采集侧按实例聚合 |
| 检索候选 | 每用户最多 2000 条候选 | — | 检索在进程内完成；更大规模需下推索引（H2） |
| BM25 索引缓存 | 进程内 LRU，按内容指纹失效 | 丢失（自动重建） | 各进程各自缓存，一致性由内容指纹保证 |
| 记忆捕获锁 | 进程内 `asyncio.Lock` 注册表 | 丢失 | 同用户并发捕获可能重复 ADD（锐评 #10 的竞态窗口回归） |
| 注入快照缓存 | 进程内 LRU | 丢失 | 各进程各自冻结，同线程注入段跨 worker 不一致 |
| 夜间捕获批 | 进程内调度器 | — | 多实例同时跑全量批，重复消耗 LLM |
| SSE 连接 | 绑定到单个 worker | 断开 | 需要粘性会话或单 worker |
| 工具超时 | 每进程线程池 | — | 各自计时，互不影响 |

结论：未启用 Redis 时，**同一个数据库可以挂多个进程，但"治理状态"不跨
进程共享**——生产保持 `--workers 1`。

## 4b. Redis 共享层（ADR-012，默认开启）

`REDIS_ENABLED=true`（默认）时，下表状态的口径升级为跨 worker 共享：

| 能力 | Redis 承载 | 语义 |
| --- | --- | --- |
| nonce 防重放 | `nonce:{user_id}:{nonce}`（`SET NX EX 2×窗口`） | 跨 worker 重放被拒；Redis 故障回退进程内 LRU |
| 同线程运行互斥 | `lock:run:{thread_id}`（`SET NX PX` + token + Lua 安全释放 + TTL/3 续租） | 多 worker 下同线程并发 invoke 第二个得 409；Redis 故障拒绝请求（503），不静默降级 |
| 记忆捕获锁 | `lock:capture:{user_id}`（`SET NX PX` + token + Lua 安全释放） | 同用户捕获跨进程串行；等待超时跳过本轮（下一轮补上），不死等 |
| 注入快照缓存 | `snap:{thread_id}/{user_id}/{agent_id}`（TTL 限界，±10% 抖动） | 冻结注入段跨 worker 逐字节一致；命中/未命中/错误进指标 |
| embedding 查询缓存 | `emb:{model}:{sha256}`（TTL 3600s ±10% 抖动；重建锁 `lock:emb:{sha256}`） | 多 worker 共享命中；Redis 故障回退本地 LRU；防击穿 |
| 限流（默认关闭） | `rl:{route_template}:{user_id}`（Lua 令牌桶） | 按认证主体 + 路由模板限流；超限 429 + `Retry-After`；Redis 故障按 `RATE_LIMIT_FAIL_OPEN` 回退进程内或放行 |
| 幂等键（默认关闭） | `idem:{user_id}:{key}`（`SET NX EX` 占位 + owner token 条件写回/释放） | 按认证主体隔离；重复键 409；5xx/429/异常释放占位；Redis 故障 fail-open 且不写回 |
| 夜间捕获批 | `lock:nightly_capture` 全局锁 | 多实例只跑一份，其余让位（`reason=locked`） |
| SSE 事件镜像 | Pub/Sub 频道 `sse:{thread_id}` | invoke/resume 的事件 best-effort 双写；只读观察端点 `GET /v1/agents/{module}/threads/{id}/events` 跨实例订阅（at-most-once，主链路不受影响） |

启用即承诺：连接失败即拒绝启动（不静默降级成"假共享"）。键统一拼
`REDIS_KEY_PREFIX`（默认 `agent_base:`），多应用可共享同一实例。
`/health` 出现 `components["redis"]`。共享层就位后 `--workers N`
开箱可用（对话状态本就在共享 checkpointer 里，缺的只是治理状态——
现在补齐了）。

部署要点：

1. **nonce 防重放**已内置 Redis 方案；`AuthBackend` 契约自 0.4 起为
   async（自定义后端需 `async def authenticate`）。
2. **metrics 聚合**维持 Prometheus 按 `instance` 抓取的既定方案，不塞进应用。
3. **SSE**：多 worker 下 invoke/resume 本就是请求内闭环（状态在共享
   checkpointer 里，落在哪个 worker 就在那个 worker 流），镜像与观察端点
   解决的是"跨实例旁路观察/前端重挂"，不是主链路扇出。
4. **maxmemory-policy 用 `noeviction`**（compose 已配置）：`volatile-lru`
   会淘汰带 TTL 的锁/nonce，导致互斥失效或重放窗口被绕过；内存不足时
   宁可写入报错并告警，也不要静默丢治理状态。缓存与治理状态如需隔离，
   拆到不同实例/DB。
5. **ACL（生产建议）**：为应用创建受限用户，只允许 `~agent_base:*` 键前缀
   与所需命令（`get/set/del/expire/eval/evalsha/script|load/scan/publish/subscribe/ping`），
   禁用 `flushall/keys/config` 等管理命令；示例：
   `ACL SETUSER agent_app on >密码 ~agent_base:* +@read +@write +@pubsub +eval +evalsha +script|load +ping -@dangerous`。
   `redis-py` 的 `register_script` 会先发 `EVALSHA`，脚本未缓存时再发
   `SCRIPT LOAD`；缺少这两个命令会导致限流/锁续租在 PING 正常时仍失败。
6. **巡检**：定期执行 `redis-cli --bigkeys` 与 `redis-cli --hotkeys`
   （需 `maxmemory-policy` 非 `noeviction` 时 hotkeys 才可用，可临时在从库
   或维护窗口执行）；关注大 key（>1 MB）与热 key（QPS 显著高于均值）。
7. **限流 / 幂等**（默认关闭，开启即纳入测试矩阵）：
   - `RATE_LIMIT_ENABLED=true`、`RATE_LIMIT_REQUESTS_PER_MINUTE`（默认 60）、
     `RATE_LIMIT_BURST`（默认 10）、`RATE_LIMIT_FAIL_OPEN`（默认 true）、
     `RATE_LIMIT_PROTECTED_PREFIXES`（默认 `/v1/agents/`）。
   - `IDEMPOTENCY_ENABLED=true`、`IDEMPOTENCY_TTL_SECONDS`（默认 300）、
     `IDEMPOTENCY_PROTECTED_PREFIXES`（默认 `/v1/agents/`）；客户端在
     写请求上带 `Idempotency-Key` 头。
   - 分级降级口径见 `docs/adr/012-redis-shared-state.md` 决策 8。

## 4c. 日志外送队列（ADR-015，可选，默认关闭）

服务可以把每条日志记录（带 `request_id`）异步外送到 RabbitMQ，由一个独立的
消费程序取出、确认、写 JSONL。**默认关闭**：`LOG_QUEUE_ENABLED` 未设置或为
`false` 时不导入客户端库、不起线程、不挂处理器，行为与没有这个功能时完全
一致。控制台日志不受影响，仍是同步写入。

| 环节 | 组件 | 说明 |
| --- | --- | --- |
| 外送 | `extensions/logqueue.py` | root logger 上的处理器 `agent_base.logqueue`：补 `request_id` → 序列化成一行 JSON → 入进程内有界队列；后台线程 `log-queue` 凑批、发布、等确认 |
| 队列 | RabbitMQ 4.x | 持久化 direct 交换机 `agent-base.logs` —routing key `app`→ 持久化队列 `agent-base.logs.app` |
| 消费 | `agent-base-log-consumer` | 独立进程：取一批 → 追加写 `logs/agent-base-YYYYMMDD.jsonl` → 整批确认 |

启用步骤：

1. 起 RabbitMQ（本机，端口只绑 127.0.0.1）：

   ```bash
   docker run -d --name agent-base-logqueue -p 127.0.0.1:5672:5672 -p 127.0.0.1:15672:15672 \
     -e RABBITMQ_DEFAULT_USER=agentbase -e RABBITMQ_DEFAULT_PASS=agentbase \
     -v agent-base-logqueue-data:/var/lib/rabbitmq rabbitmq:4-management
   ```

   管理界面 http://localhost:15672。`agentbase` / `agentbase` 只是本地开发的
   占位凭据；账号环境变量只在数据卷首次初始化时生效。这条命令不带重启策略：
   Docker 重启之后容器是停止状态，执行 `docker start agent-base-logqueue`。
2. 装 extra：`pip install -e ".[logqueue]"`（运行时镜像已内置）。未装而开启
   会在启动时失败并给出这条安装提示。
3. `.env` 设 `LOG_QUEUE_ENABLED=true`，重启服务。
4. 另开终端运行消费程序：`agent-base-log-consumer`。参数：`--out`（输出目录，
   默认 `./logs`）、`--batch-size`（默认 100，同时作为 prefetch）、
   `--once N`（处理满 N 条后退出）、`--quiet`（不逐条打印）。它读服务同一个
   `.env` 里的 `LOG_QUEUE_*`。

运维要点：

1. **连不上不阻塞启动**（与 Redis 的"启用即承诺"刻意相反——日志是旁路
   数据）：broker 不可达时服务照常启动、请求照常成功；`/health` 里
   `log_queue` 为 `error`、整体 `degraded`、HTTP 仍 200；控制台每 30 秒最多
   一条重连告警。broker 恢复后自动重连并补发。
2. **消费程序可随时停**：停掉期间日志在队列里积压（管理界面 Queues 页的
   Ready 数上升），重启后继续消化、文件补齐。RabbitMQ 重启期间消费程序
   不退出——按 1、2、4… 秒（封顶 30 秒）退避重连，恢复后自动续上；要它
   有界运行（出错即退出）用 `--once N`。
3. **送达语义**：服务到进程内队列这一段是至多一次——队列满（持续过载）时
   计数丢弃，进程被强杀时内存里的丢失；之后两段是至少一次——断线后整批
   重发，JSONL 里可能出现重复行。`/metrics` 的 `log_queue_dropped_total`
   与 `log_queue_pending` 可观测。
4. **生产环境**：`ENV=production` 下启用时不得沿用占位密码（启动失败）——
   用 `LOG_QUEUE_PASSWORD` 覆盖，或改 `LOG_QUEUE_URL`。含密码的 URL 不进
   任何日志、报错或文档。
5. **compose**：`docker compose up` 会一并起 `logqueue` 服务（RabbitMQ），
   app 通过容器内地址覆盖 `LOG_QUEUE_URL`；app 对它只依赖"已启动"，不等
   健康检查——队列没起来不挡服务启动。

## 4d. 对话保留期清理（perf B2，默认关闭）

状态库只增不减：langgraph 每个超级步写一份全量 checkpoint，体积随对话轮数
线性增长（规划期实测本机开发库 112 MB、270 个 checkpoint）。调度任务
`thread_retention` 按 `thread_index.updated_at`（invoke 每轮刷新）找出超过
`RETENTION_MAX_IDLE_DAYS` 天未活跃的线程，删除其全部数据——与
`DELETE /v1/agents/{module}/threads/{id}` 同一个收口（对话状态、消息树、
附件、计划快照、线程级记忆摘要与分块；**跨会话记忆保留**，出处仍在
`source_thread_id`）。

这是删数据的功能，**默认关闭、默认 dry_run**：

| 开关 | 默认 | 含义 |
| --- | --- | --- |
| `RETENTION_ENABLED` | `false` | 总闸。声明了任务也不执行，除非显式打开 |
| `RETENTION_DRY_RUN` | `true` | 只读演练：逐条打日志（线程 id 与闲置天数），不删任何东西 |
| `RETENTION_MAX_IDLE_DAYS` | `90` | 闲置多少天算过期 |
| `RETENTION_BATCH_SIZE` | `50` | 单次运行的线程数上限（最久未活跃的先处理） |

启用步骤：

1. `RETENTION_ENABLED=true`，保持 `RETENTION_DRY_RUN=true`；在调度器里声明
   任务：`SCHEDULER_ENABLED=true`，`SCHEDULER_JOBS_JSON` 含
   `{"name":"retention","type":"thread_retention","schedule":{"daily_at":"03:30"},"params":{}}`。
2. 看日志里的 `thread_retention: [dry-run] 将删除线程 …`，确认清单无误。
3. 设 `RETENTION_DRY_RUN=false`。任务参数 `{"dry_run": true}` 可对单次运行
   强制只读演练（参数不能反向关掉配置里的 dry_run）。

运行语义：多实例部署经 Redis 全局锁 `lock:thread_retention` 去重（抢不到即
让位，持锁期间心跳续租）；单条失败不中断批次，失败的线程保留索引行、下轮
重试；正有在途写的线程（树锁争用）本轮跳过；枚举之后又活跃的线程被复核
放过。`thread_index.updated_at` 不是该表索引的首列，候选枚举走全表扫描
——线程索引每线程一行，量级小，可接受。**已有数据不会被自动清理**，直到
这两道闸被显式打开。

checkpoint 表（langgraph 状态库）随线程删除一并清理：`purge_thread_data`
已包含 checkpoint 清理（WP2 条目 18），无需另写清理任务；生产启用步骤同上，
先保持 `RETENTION_DRY_RUN=true` 观察日志，再关闭演练。

## 4e. 审计/版本表保留期清理（WP2 条目 19，默认关闭）

工具调用审计（`tool_call_records`）与记忆操作/版本史（`memory_ops`、
`memory_versions`）只增不减。调度任务 `audit_retention` 按 `created_at`
删除超过 `RETENTION_AUDIT_DAYS` 天的记录：

| 开关 | 默认 | 含义 |
| --- | --- | --- |
| `RETENTION_AUDIT_ENABLED` | `false` | 总闸；关闭时任务只打 warning 不执行 |
| `RETENTION_AUDIT_DAYS` | `90` | 保留天数（必须 ≥ 1） |
| `RETENTION_DRY_RUN` | `true` | 与线程保留期共用：只打日志确认范围，不删数据 |

启用步骤：`RETENTION_AUDIT_ENABLED=true` 并保持 `RETENTION_DRY_RUN=true`，
在 `SCHEDULER_JOBS_JSON` 声明
`{"name":"audit_retention","type":"audit_retention","schedule":{"daily_at":"03:45"},"params":{}}`；
确认日志 `audit_retention: [dry-run] 将删除早于 … 天前的审计记录` 后，再设
`RETENTION_DRY_RUN=false`。多实例经 Redis 全局锁 `lock:audit_retention` 去重
（抢不到即让位，持锁期间心跳续租）；工具审计与记忆审计各自独立失败，不互相
阻塞。任务参数 `{"dry_run": true}` 可对单次运行强制只读演练。

## 4f. 慢查询与备份恢复（WP2 条目 20/25）

**慢查询**：`docker-compose.yml` 的 `mysql` 服务已开启
`--slow_query_log=1 --long_query_time=0.2`，日志写入容器内
`/var/lib/mysql/slow.log`。排查步骤：

```bash
docker compose exec mysql cat /var/lib/mysql/slow.log
docker compose exec mysql mysql -uroot -p -e "SHOW GLOBAL STATUS LIKE 'Slow_queries'"
```

对慢查询用 `EXPLAIN` 复核执行计划，结论记录到 `docs/plans/`；本机 MySQL 5.7
或非 compose 部署可在 `my.cnf` 加同样的 `slow_query_log` / `long_query_time`
参数。

**备份**：每日全量逻辑备份（RPO 24h；需要更低 RPO 时开启 binlog 并保留
binlog 归档，RPO 可到 ~1 min）：

```bash
# 方式一：脚本（密码走临时 defaults 文件，gzip 校验，默认保留 7 天）
MYSQL_HOST=127.0.0.1 MYSQL_USER=root MYSQL_PASSWORD=*** MYSQL_DATABASE=agent_base \
  scripts/backup_mysql.sh

# 方式二：手工（--single-transaction 对 InnoDB 一致性快照，不锁表）
mysqldump --single-transaction --quick --routines --triggers --events \
  --set-gtid-purged=OFF -h 127.0.0.1 -u root -p agent_base | gzip -9 > agent_base-$(date +%F).sql.gz

# 容器内
docker compose exec mysql sh -c 'mysqldump --single-transaction --routines --triggers --events \
  --set-gtid-purged=OFF -uroot -p"$MYSQL_ROOT_PASSWORD" "$MYSQL_DATABASE"' | gzip -9 > agent_base-$(date +%F).sql.gz
```

**恢复**（恢复到空库验证，演练清单）：

```bash
mysql -h 127.0.0.1 -u root -p -e "CREATE DATABASE agent_base_restore CHARACTER SET utf8mb4"
gunzip -c agent_base-YYYY-MM-DD.sql.gz | mysql -h 127.0.0.1 -u root -p agent_base_restore
# 校验：两条迁移链版本 + 关键表行数
mysql -h 127.0.0.1 -u root -p agent_base_restore -e \
  "SELECT * FROM alembic_version; SELECT * FROM alembic_version_memory; \
   SELECT COUNT(*) FROM thread_index; SELECT COUNT(*) FROM uploaded_files;"
```

演练清单：① 备份文件 `gzip -t` 通过且大小非零；② 空库恢复成功；③ 两条
迁移链版本与源库一致；④ 启动应用指向恢复库，`/health` 为 `ok`、能读到一个
历史线程；⑤ 记录 RTO（恢复耗时）与备份文件保留策略。升级前必须先做一次
备份（见「升级」）。

## 4g. 异步任务队列与 worker（ADR-017，WP3，默认关闭）

RabbitMQ 在日志外送之外新增**任务队列 + 领域事件总线**定位。默认关闭
（`TASK_QUEUE_ENABLED=false`）：不导入 pika、不连 broker，capture / ingest /
scheduler / retention 全部保留进程内 `spawn_background` 回退。开启后按
`TASK_QUEUE_TASK_TYPES`（默认四类全开）选择走队列的任务类型，未列出的类型
仍走进程内。

| 环节 | 组件 | 说明 |
| --- | --- | --- |
| 发布 | `extensions/taskqueue.py` | `TaskQueuePublisher`：持久化消息 + publisher confirm；payload 经 `sanitize_task_payload` 脱敏/截断，上限 16 KB |
| 拓扑 | RabbitMQ 4.x | `agent-base.tasks`（direct）→ `tasks.memory_capture` / `tasks.ingest` / `tasks.scheduler` / `tasks.retention`；`agent-base.dlx` → `dlq.<task_type>`；`retry.<task_type>.<delay>s`（TTL + DLX 回主交换机）；`agent-base.events`（topic） |
| 消费 | `agent-base-worker` | 独立进程：取消息 → `task_idempotency` 占位 → 执行（超时）→ ack / 重试 / 死信 |

启用步骤：

1. 起 RabbitMQ（compose 的 `logqueue` 服务，或本机 `docker run` 见 §4c）。
2. 装 extra：`pip install -e ".[logqueue]"`（worker 与日志外送共用 pika）。
3. `.env` 设 `TASK_QUEUE_ENABLED=true`（可选 `TASK_QUEUE_TASK_TYPES` 灰度）。
4. 启动 worker：`agent-base-worker`（参数：`--once N` 有界运行、`--queues`
   逗号分隔队列名或 task type）。compose 下：
   ```bash
   docker compose --profile worker up -d --build
   ```
   `worker` 服务默认不随 `docker compose up` 启动（任务队列默认关闭，worker
   在 `TASK_QUEUE_ENABLED=false` 时会直接退出）；profile 启用后 worker 强制
   `TASK_QUEUE_ENABLED=true`，并等待 MySQL / Redis / RabbitMQ 健康。
5. 验证：`/health` 出现 `components["rabbitmq"]`；`/metrics` 出现
   `rabbitmq_queue_ready{queue=...}` / `rabbitmq_queue_consumers{queue=...}`；
   管理界面 http://localhost:15672 查看队列与 DLQ。

运行语义：

- **至少一次 + 幂等**：发布端等 publisher confirm；消费端成功 ack，失败按
  `TASK_QUEUE_RETRY_DELAYS_SECONDS`（默认 30/120/600 秒）投递到 TTL 重试
  队列，超过 `TASK_QUEUE_MAX_ATTEMPTS`（默认 3）用 `nack(requeue=False)` 经
  DLX 进 `dlq.<task_type>`。消费前用 `message_id` 在 `task_idempotency` 表
  占位，已完成直接 ack，失败释放占位。
- **超时**：单任务 `TASK_QUEUE_TASK_TIMEOUT_SECONDS`（默认 300 秒），超时按
  失败处理（重试/死信）。
- **优雅停机**：SIGINT/SIGTERM 置停止事件，当前消息处理完后退出；未 ack
  消息由 broker 重投。断线按指数退避重连（上限
  `TASK_QUEUE_RECONNECT_MAX_SECONDS`，默认 30 秒）。
- **调度器**：触发仍在 API 进程内（ADR-007 修订）；`Scheduler._execute` 在
  队列支持时把 `thread_retention` / `audit_retention` 发 `retention` 队列，
  其他任务发 `scheduler` 队列；worker 侧仍用 Redis 全局锁
  `lock:scheduler:<job>` 去重；入队失败回退进程内执行。
- **发布失败回退**：capture / ingest / scheduler / retention 入队失败时回退
  进程内 `spawn_background`，不阻塞请求；`/health` 的 `rabbitmq` 报 `error`。
- **消息只带引用**：payload 只放 `user_id` / `agent_id` / `thread_id` /
  `turn_node_id` / `file_id` 等；worker 回查 checkpointer / filestore / MySQL
  重建输入。敏感键（password/secret/token/api_key 等）在发布前剥离。

**积压告警（条目 65）**：建议阈值——主队列 `Ready > 1000` 持续 5 分钟，或
`dlq.*` 出现任意消息（>0）立即告警；`rabbitmq_queue_consumers{queue}` 为 0
且 Ready 持续增长说明 worker 掉线。排查顺序：

```bash
# 管理 API（默认 guest 仅本机；生产用独立只读账号）
curl -u agentbase:agentbase http://localhost:15672/api/queues/%2F | jq '.[] | {name, messages_ready, messages_unacknowledged, consumers}'
# 容器内 CLI
docker compose exec logqueue rabbitmqctl list_queues name messages_ready messages_unacknowledged consumers
# 查看死信（管理界面 Queues → dlq.* → Get messages；或重放前先导出）
```

`/metrics` 的 `rabbitmq_queue_ready` / `rabbitmq_queue_consumers` 可直接接
Prometheus 告警规则（`rabbitmq_queue_ready{queue=~"tasks\\..*"} > 1000` 持续
5m；`rabbitmq_queue_ready{queue=~"dlq\\..*"} > 0`）。DLQ 重放 API（条目 68）
本轮未实现，重放需人工经管理界面/CLI 将消息重新发布到 `agent-base.tasks`
对应 routing key，并先确认幂等表状态。

**多环境 vhost/用户隔离（条目 71）**：dev / staging / prod 各自使用独立
vhost 与用户，避免队列/交换机同名串环境。示例：

```bash
rabbitmqctl add_vhost agent-base-prod
rabbitmqctl add_user agent_base_prod '***'
rabbitmqctl set_permissions -p agent-base-prod agent_base_prod ".*" ".*" ".*"
# 应用侧：TASK_QUEUE_VHOST=agent-base-prod（或 URL 内嵌 /agent-base-prod）
#        LOG_QUEUE_VHOST=agent-base-prod
```

生产环境启用任务队列/日志外送时不得沿用占位密码（`ENV=production` 下启动
失败）；`TASK_QUEUE_PASSWORD` / `LOG_QUEUE_PASSWORD` 优先于 URL 内嵌密码。

**日志消费程序（条目 58/73）**：`agent-base-log-consumer` 写盘失败按
`delivery_tag` 计数，连续失败达到 `--max-write-failures`（默认 5）后 ack
丢弃并告警，避免磁盘满时无限 requeue；`LOG_QUEUE_RETENTION_DAYS>0` 时启动
及每日清理早于保留天数的 `agent-base-YYYYMMDD.jsonl`（默认 0 = 关闭）。

**集群/HA（条目 76）**：当前 compose 为单节点 RabbitMQ，节点故障期间任务
发布失败会回退进程内执行（API 侧），但 worker 消费暂停、重试队列消息滞留；
恢复后自动续上。生产高可用后续方案：RabbitMQ 3 节点集群 + quorum queue
（任务队列改为 `x-queue-type=quorum`，DLX/TTL 参数需复核）+ 负载均衡/独立
vhost；本轮不实现，部署时需接受单节点风险并监控 `/health` 的 `rabbitmq`。

## 5. 数据库迁移（MySQL）

表结构由 Alembic 版本化管理，**两条独立的链**：

| 链 | 拥有者 | 版本表 | 覆盖的表 |
| --- | --- | --- | --- |
| 基座链 | `agent-base` | `alembic_version` | checkpointer、工具审计、上传文件、线程索引、计划快照 |
| 记忆链 | `agent-base-memory` | `alembic_version_memory` | 六张记忆表（文档、块、向量、会话等） |

两者用同一个库、同一组连接参数，但各自记录版本，可以分别升级与回滚。

```bash
# 基座链（仓库根）
python -m alembic upgrade head
python -m alembic stamp head      # 已由 langgraph setup() 建过表：只对齐版本

# 记忆链（仓库根；需要先 pip install -e packages/agent-base-memory）
python -m alembic -c packages/agent-base-memory/alembic.ini upgrade head
```

连接参数优先级：`AGENT_BASE_DB_*` 环境变量 > `.env` 的 `CHECKPOINTER_MYSQL_*`。
两条链都读这套优先级，例如：

```bash
AGENT_BASE_DB_HOST=mysql AGENT_BASE_DB_NAME=agent_base \
AGENT_BASE_DB_USER=agent AGENT_BASE_DB_PASSWORD=*** \
python -m alembic upgrade head
```

记忆链首迁移是幂等的（`CREATE TABLE IF NOT EXISTS`，索引内联在建表语句里），
所以 **0.2.0 的老库直接跑记忆链即可**，不需要 `stamp`：表已经在，迁移只是
把版本写进 `alembic_version_memory`。基座链里的 `0004/0005/0007` 保留
revision 编号但已是空壳，老库 `upgrade head` 不会报 "Can't locate revision"。

容器内两条链的顺序由 compose 启动命令固定：

```bash
python -m alembic upgrade head
python -m alembic -c memory-alembic/alembic.ini upgrade head
exec python -m uvicorn agent_base.entrypoints.server:app --host 0.0.0.0 --port 8000
```

镜像把记忆包的迁移资产放在 `/app/memory-alembic/`（`alembic.ini` + `alembic/`），
基座的在 `/app/alembic.ini` 与 `/app/alembic/`。

要求 MySQL ≥ 8.0.19（官方 saver）。5.7 会走基座内置兼容 saver，但**不在
支持矩阵内**，新部署不要使用。迁移是显式步骤：应用启动**不会**自动改表，
容器镜像在 compose 的启动命令里先跑两条链。

### 回滚

```bash
python -m alembic -c packages/agent-base-memory/alembic.ini downgrade base
```

会删掉六张记忆表、保留基座表；应用仍可启动（`/v1/memory` 会因表缺失报错，
需同时设 `MEMORY_ENABLED=false` 或恢复表）。应用回滚到 0.2.x 不需要改表结构：
0.2 的基座迁移是空壳，老版本只读写基座表。

## 6. 安全

### 身份头

所有用户作用域端点（记忆 / 文件 / 会话线程）经统一依赖解析身份：

- `X-User-Id`：缺省 `default`，只允许 `[A-Za-z0-9._-]{1,64}`，非法值 400；
- `X-User-Sig`：配置 `MEMORY_AUTH_SECRET` 后必填，
  `HMAC-SHA256(user_id + "\n" + X-User-Timestamp + "\n" + X-User-Nonce, secret)`（hex）；
- `X-User-Timestamp`：unix 秒，须落在 `now ± MEMORY_AUTH_REPLAY_WINDOW_SECONDS`
  （默认 300s）内，否则 401；
- `X-User-Nonce`：可选；在同一窗口内重复出现即 401（重放拒绝），缓存按进程持有。

签名生成：

```bash
python scripts/memory_user_sig.py --user-id alice --secret <密钥>
```

production 且 `MEMORY_ENABLED=true` 时未配 `MEMORY_AUTH_SECRET` 会**拒绝启动**；
`CORS_ORIGINS="*"` 在任何环境都被拒绝。浏览器不持有密钥——公网多用户部署应在
网关层实现真实身份体系，并通过 `create_app(auth_backend=...)` 注入，
无需修改路由。

### 其它边界

- 上传文件按 magic bytes 校验图片、文档解析有输入/输出上限；
- 工具执行有超时与全量审计；`python_repl` 默认关闭（exec 级能力）；
- 日志中的 key/secret 不进明文；`/metrics` 不暴露身份；
- nonce 缓存是单进程口径，多 worker 必须由网关兜底（见口径表）。

## 7. 容器用法

### 构建与运行

```bash
docker build -t agent-base:latest .
docker run --rm -p 8000:8000 --env-file .env agent-base:latest
```

镜像特征：`python:3.12-slim` 多阶段构建、非 root（uid/gid 10001）、
`EXPOSE 8000`、`HEALTHCHECK` 访问 `/health`、启动命令为
`uvicorn agent_base.entrypoints.server:app`。镜像内同时安装 `agent-base` 与
`agent-base-memory`，并带两套迁移资产（`/app/alembic`、`/app/memory-alembic`）。
镜像不含 `.env`、测试与缓存。

### Compose

```bash
cp .env.example .env
docker compose config --quiet     # 校验语法与变量插值
docker compose up --build
```

- `mysql` 服务：`mysql:8.0`、utf8mb4、健康检查、命名卷 `mysql_data`；已开启
  慢查询日志（`long_query_time=0.2`，见 4f）；
- `app` 服务：`depends_on` 等 MySQL 健康后启动，先迁移再起服务；
- `app_data` 卷保留临时文件；
- 停止：`docker compose down`（加 `-v` 会删除数据卷，慎用）。

### 升级

1. 备份数据库/卷；
2. 拉新镜像并 `docker compose up -d --build`（启动命令先跑迁移）；
3. 验证 `/health` 的 `status == "ok"` 与 `/metrics` 可抓取；
4. 回滚 = 回退镜像 + 数据库备份（迁移不自动降级）。

## 8. 相关文档

- `docs/adr/001-langgraph-as-runtime.md`：运行时选型与 CVE 地板；
- `docs/adr/002-module-contract.md`：显式清单与 fail-fast；
- `docs/module-guide.md`：新增模块；
- `docs/design-review.md`：已知边界（H2–H6）与质量门。
