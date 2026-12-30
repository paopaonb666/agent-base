# Changelog

本文件格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Changed（冻结对照实现）

- 冻结为对照实现；修正 `__version__` 与 `pyproject.toml` 不一致（0.3.0 → 0.5.0）。

miner 数据挖掘管线（ADR-014）：五阶段图（规划→发现→抽取→合并→报告），
实体级结构化抽取、检查点断点续跑、CSV/JSON/Markdown 产物导出——长任务
数据挖掘不再走 chat 的单轮 ReAct 循环（实测 46 次搜索后产出仍是"对话
文本"的架构级失败，见 ADR-014 背景）。

### Added（中间件 WP0：配置节、测试替身与默认关闭纪律）

- 新增三个配置节（默认关闭 / 不覆盖既有默认，全部带 pydantic 校验器与
  `.env.example` 契约键）：
  - `MYSQL_POOL_*`（`MysqlPoolSettings`）：统一池上限 `MYSQL_POOL_SIZE`
    （默认 0 = 各组件沿用既有默认）、`MYSQL_POOL_MIN`、取连接/建连超时与
    组件级覆盖（core / toollog / memory / filestore）。
  - `RATE_LIMIT_*`（`RateLimitSettings`）：`RATE_LIMIT_ENABLED=false` 默认
    关闭；每分钟令牌数、突发桶容量、`fail_open` 口径、受保护路径前缀。
  - `IDEMPOTENCY_*`（`IdempotencySettings`）：`IDEMPOTENCY_ENABLED=false`
    默认关闭；TTL 与受保护路径前缀。
  - `RETENTION_AUDIT_ENABLED` / `RETENTION_AUDIT_DAYS`（`RetentionSettings`）：
    审计/版本表保留期，默认关闭（WP2 条目 19 使用）。
  - `TASK_QUEUE_*`（`TaskQueueSettings`）：`TASK_QUEUE_ENABLED=false` 默认
    关闭；RabbitMQ 连接串 / vhost、tasks/events/dlx 交换机与四个任务队列、
    任务类型白名单、重试退避（默认 30/120/600 秒）、最大尝试次数、预取数、
    单任务超时与重连退避；production 下启用时拒绝占位密码（与 `LOG_QUEUE`
    同口径）。
  - `LOG_QUEUE_VHOST`：日志外送队列支持覆盖 URL 内嵌的 vhost。
- 测试替身扩展（`tests/fakes.py`）：`FakeMySQLPool`（aiomysql Pool 同形，
  记录 SQL / 结果队列 / 失败注入 / 池指标）、`FakeTaskQueue`（记录发布任务、
  失败注入）、`FakeRedis`（`FakeRedisService` 别名）。
- 默认关闭纪律与交付前评审门写入 `CONTRIBUTING.md`，并在 ADR-012 / ADR-015
  补充注记；新增回归锁 `tests/test_config_middleware.py` 与
  `tests/test_middleware_fakes.py`。

### Added（中间件 WP1：Redis 协调层）

- **限流（条目 29/93）**：新增 `entrypoints/server/middleware.py` 的
  `RateLimitMiddleware`（纯 ASGI，默认关闭）：按 `user_id` + 归一化路径做
  Redis Lua 令牌桶，超限 429 + `Retry-After`；Redis 缺席/故障按
  `RATE_LIMIT_FAIL_OPEN` 回退进程内或放行。
- **幂等键（条目 30/132）**：`IdempotencyMiddleware`（默认关闭）：受保护
  写请求带 `Idempotency-Key` 时 `SET NX EX` 占位，重复键 409（处理中/已完成），
  完成后写结果指针，5xx/异常释放占位；Redis 故障 fail-open。
- **缓存下沉（条目 31/39/40/111）**：`CachedEmbedding` 增加 Redis 二级缓存
  （`emb:{model}:{sha256}`，TTL 3600s ±10% 抖动，重建锁防击穿）；快照缓存
  加 TTL 抖动与命中/未命中/错误计数；Redis 故障回退本地 LRU。
- **键命名规范（条目 38）**：`core/redis_keys.py` 扩展 capture/scheduler/
  embedding_lock 键；`auth.py`、`tree.py`、`orchestrator.py` 改用集中定义。
- **指标（条目 35/36/45/47/48）**：新增 `CACHE_METRICS`、`REDIS_METRICS`、
  `LOCK_METRICS`、`SERVER_METRICS` 并接入 `/metrics`；`RedisService` 原语层
  统一记录命令延迟/失败；run/tree/capture 锁记录等待/持有/超时；nonce 重放、
  SSE 镜像丢弃、限流拒绝、幂等冲突计数。
- **Redis 能力**：`RedisService` 新增 `rate_limit_allow`（Lua 令牌桶）与
  `pipeline()`；`tests/fakes.py` 的 `FakeRedisService` 同步补齐。
- **文档**：ADR-012 补决策 8（分级降级口径与指标）；`docs/deployment.md`
  补限流/幂等配置、`noeviction`、ACL 与 bigkeys/hotkeys 巡检；compose Redis
  增加 `--maxmemory-policy noeviction`。
- 新增测试 `tests/test_rate_limit.py`、`tests/test_idempotency.py`、
  `tests/test_redis_keys.py`、`tests/test_middleware_metrics.py`、
  `tests/test_embedding_redis_cache.py`。

### Changed（中间件 P0：run lock 分布式化与 MySQL 连接池统一）

- **run lock 分布式化 + 续租（条目 27/28）**：`acquire_run_lock` 在 Redis
  在场时改用 `lock:run:{thread_id}` 非阻塞 `SET NX PX` + token + Lua 安全
  释放，后台任务按 TTL/3 续租（锁易主或释放时停止）；Redis 缺席或故障回退
  进程内锁，单进程语义不变。新增 `core/redis_keys.py` 统一键命名。
- **统一 MySQL 连接池工厂（条目 1/3/21）**：新增
  `core/storage/mysql_pool.py`（`create_pool` / `close_pool` /
  `resolve_pool_size` / `resolve_shared_pool_size`），显式 `utf8mb4`、
  `SET time_zone = '+00:00'`、`connect_timeout` 与 `pool_recycle`；池大小
  按组件覆盖 > `MYSQL_POOL_SIZE` > 既有默认解析。`create_runtime` 在 mysql
  后端下建共享池注入 core store / filestore / toollog / memory 插件
  （`AgentRuntime.mysql_pool`，失败回退各组件自建池）。
- **filestore 池化（条目 2）**：`MysqlUploadedFileStore` 从每次操作
  `aiomysql.connect` 改为从连接池取连接并归还；本机 bench（MySQL 5.7.44 /
  `--schema runtime`）POST /files p50 7.37 → 4.43 ms、GET raw 3.27 → 0.73 ms、
  DELETE file 11.22 → 6.56 ms；invoke 同机 A/B 无稳定回归。
- 新增回归测试 `tests/test_run_lock.py`、`tests/test_mysql_pool.py`，更新
  `tests/test_filestore.py` 与 `tests/test_miner_continue_endpoint.py`；bench
  结果 `experiments/api_bench/results-p0-after{,2,3}.{json,md}`。

### Changed（中间件 WP2：MySQL 数据层）

- **连接池指标与瞬时错误重试（条目 4/22）**：`mysql_pool.py` 新增池登记表与
  `render_pool_metrics()`（`mysql_pool_size/freesize/used/maxsize/waiters{pool=...}`，
  接入 `/metrics`）；`run_with_mysql_retry` 对 1213/1205/2006/2013 做 3 次指数
  退避（读全重试、写仅重试死锁/锁等待），core 与 memory 的 MySQL 后端接入。
- **claim 合并与历史分页（条目 9/11/81）**：`claim_or_get_thread_index` 一次
  往返完成认领并返回 `(row, created)`；`list_nodes` 支持 `after_seq`/`limit`，
  `GET /threads/{tid}` 支持分页查询参数并返回 `next_cursor`（旧调用方行为不变）。
- **批量写（条目 12/13/14/110）**：`put_chunks`、`upsert_memories`、`record_ops`
  改多行 REPLACE/INSERT（每批 ≤200）；`backfill_embeddings` 按批写回；
  `capture_turn` 每轮收集操作后一次落库。
- **filestore 列裁剪（条目 16/85）**：`_SELECT_META`/`_SELECT_TEXT`/`_SELECT_FULL`
  拆分，`get_many(mode=...)` 默认 META，附件注入用 FULL、预览用 TEXT、
  `list_for_user` 用 META；`routes/files.py` 与 `routes/agents.py` 透传。
- **outbox 与任务幂等表（条目 23/24/140）**：新增迁移
  `0012_middleware_tables`（`outbox_events`、`task_idempotency`）与
  `ddl.py` 运行时 DDL；`CoreStore` 新增 outbox / task_idempotency 方法
  （MySQL 与内存后端），为 WP3 事件总线与消费幂等做准备。
- **审计/版本表保留期（条目 19）**：`scheduler.run_audit_retention` 任务
  （`RETENTION_AUDIT_ENABLED=false` 默认关闭、`RETENTION_DRY_RUN=true` 演练、
  Redis 锁 `lock:audit_retention`），清理 `tool_call_records` / `memory_ops` /
  `memory_versions`；`toollog` 新增 `delete_older_than`。
- **请求链路（条目 78/86/90）**：记忆三段上下文并行组装（保持注入顺序与
  各自降级）；请求体上限按端点（默认 10MB、上传 50MB、invoke/continue/resume
  1MB）；`LLM_MAX_CONCURRENCY`（默认 2）接入 `ResilientLLM`（与
  `LLM_FAST_CONCURRENCY` 取较小值）。
- **运维（条目 20/25）**：compose MySQL 开启慢查询日志（`long_query_time=0.2`）；
  `docs/deployment.md` 补慢查询、备份恢复演练与审计保留期；新增
  `scripts/backup_mysql.sh`。
- 新增测试 `tests/test_middleware_wp2.py`；bench 结果
  `experiments/api_bench/results-wp2-after.{json,md}`。

### Changed（中间件 WP3：RabbitMQ 任务队列与事件总线）

- **定位升级（条目 49/50/69/70）**：新增 ADR-017，RabbitMQ 从"仅日志外送"
  升级为任务 + 领域事件总线（修订 ADR-007：触发仍在进程内，执行可队列化；
  ADR-015 日志外送保留）；新增 `extensions/amqp.py` 公共连接/拓扑原语与
  `extensions/taskqueue.py`（`TaskQueuePublisher` / `RabbitMqTaskSource` /
  `TaskQueuePublisher` 指标与健康）；拓扑含 `agent-base.tasks`（direct）、
  `agent-base.events`（topic）、`agent-base.dlx`、四个任务队列、`dlq.*` 与
  `retry.<task_type>.<delay>s`（TTL + DLX 回主交换机）。
- **任务队列化（条目 51–54/66/72/130）**：`TASK_QUEUE_ENABLED=false` 默认
  关闭；开启后 capture（`sse.py`）、ingest 与孤儿清理（`routes/files.py`）、
  scheduler/retention（`extensions/scheduler.py`）按 `TASK_QUEUE_TASK_TYPES`
  发任务消息，payload 只带引用并经 `sanitize_task_payload` 脱敏/截断（上限
  16 KB）；入队失败回退进程内 `spawn_background`。
- **worker 进程（条目 59–63/124）**：新增 `agent-base-worker`
  （`entrypoints/worker.py`）：`TASK_HANDLERS` 注册表、`--once`/`--queues`、
  `task_idempotency` 消费幂等、单任务超时、TTL 重试/死信、断线重连、优雅
  停机；`pyproject.toml` 增加脚本入口，`docker-compose.yml` 增加 `worker`
  服务（`profiles: ["worker"]`）与 app/worker 的 `TASK_QUEUE_URL` 容器地址。
- **消息属性与日志外送（条目 57/58/73/74）**：任务/事件消息统一
  `delivery_mode=2` / `content_type=application/json` / `message_id` /
  `timestamp` / `headers`；日志外送补 `timestamp` 与 `headers`
  （`request_id`/`trace_id`）；`JsonlSink` 支持 `LOG_QUEUE_RETENTION_DAYS`
  保留清理；`LogConsumer` 写盘失败达到 `--max-write-failures`（默认 5）后
  ack 丢弃并告警；`/metrics` 增加 `log_queue_ready{queue}`。
- **可观测（条目 64/74）**：`/health` 增加 `components["rabbitmq"]`（1 秒
  超时 ping）；`/metrics` 增加 `rabbitmq_queue_ready{queue}` /
  `rabbitmq_queue_consumers{queue}`（任务队列 + DLQ）。
- **记忆管线（条目 95/96/101）**：`capture_turn` 的画像合并与滚动摘要并行
  执行（失败隔离、审计顺序恢复）；`consolidate_batch` 批量 embed 一次并复用
  向量（`MemoryService.embed_queries` / `search_many` / `search` 新增
  `query_embedding` 与 `embed_query` 参数）；审计批量写已在 WP2 落地。
- **文档与运维（条目 65/71/76/123）**：`docs/deployment.md` 新增 §4g（任务
  队列/worker/积压告警/vhost 隔离/集群 HA/日志保留）；ADR-007/015 补修订
  注记；`.env.example` 补 `LOG_QUEUE_RETENTION_DAYS`。
- 新增测试 `tests/test_taskqueue.py`、`tests/test_worker.py`，扩展
  `tests/test_logconsumer.py` 与 `tests/test_memory_pipeline.py`；bench 结果
  `experiments/api_bench/results-wp3-after.{json,md}`。
- 延后条目（已在本地审计文档说明）：67（优先级队列）、68（DLQ 重放 API）、
  102（画像合并进 consolidate LLM）、103（episodic 过期归档定时任务）、
  104（记忆去重定期任务）、108（摘要阈值调参，需真实对话数据）。

### Changed（中间件 WP4：可观测性、安全与运维收口）

- **健康与指标（条目 105/112/113/115/119）**：`/health` 在 MySQL 后端下新增
  `components["mysql"]`（共享池 `SELECT 1`，1s 超时，池缺席回退 checkpointer）；
  `/metrics` 支持 `METRICS_TOKEN` Bearer 鉴权（未配置保持开放）；`MemoryMetrics`
  增加封闭 `MEMORY_OPS` 集合；慢请求（非 SSE）超过
  `SLOW_REQUEST_THRESHOLD_SECONDS` 打 WARNING 日志；`MemoryService.health_probe`
  结果缓存 5s。
- **请求链路（条目 91/92/94/118）**：CORS 收紧为方法/请求头白名单；新增纯 ASGI
  gzip 响应压缩（文本/JSON ≥1024 字节，SSE 明确透传）；W3C `traceparent`
  解析并写入响应 `X-Trace-ID`、日志 `trace_id/thread_id/user_id` 字段、SSE
  capture 与任务/事件消息 headers；worker 处理任务时恢复 request/trace 上下文。
- **审计与运维 API（条目 116/117）**：`GET /threads/{tid}/tool-calls` 与
  `GET /v1/memory/audit` 支持 `offset`/`since`/`until` 分页与时间窗并返回
  `next_offset`（tool-calls 另返回 `total`）；新增只读 `GET /v1/ops/status`
  （队列深度、outbox 积压、缓存/锁指标，需身份鉴权）；`CoreStore` 新增
  `count_pending_outbox_events`。
- **缓存与安全（条目 106/126/127/129/134）**：记忆/知识库检索工具增加 30s
  进程内结果缓存（写操作失效）；`MEMORY_AUTH_SECRET` 支持逗号分隔多密钥轮换；
  新增 `scripts/audit_sql_injection.py` AST 审计锁；上传路由新增可注入扫描
  钩子（异常拒绝 400 且不落库）；production 启动检查拒绝 MySQL 占位密码
  `agent`。
- **文档与 bench（条目 122/123/125/128/131/139/143/144）**：`docs/deployment.md`
  补 §4h（指标口径/容量基线/故障模式/最小权限账号/密钥轮换/SQL 审计/工具沙箱/
  上传扫描/敏感配置/降级演练/依赖健康/bench 场景/文档索引）；bench 增加
  `--redis` 开关；新增 `results-wp4-after{,2}.md` 与 `results-wp4-redis.md`。
- 新增测试 `tests/test_middleware_wp4.py`，扩展 `tests/test_scripts.py`；
  本地静态检查 ruff/mypy 通过，冒烟脚本覆盖健康/鉴权/压缩/trace/分页/缓存/
  密钥轮换/上传钩子/故障注入。

### Changed（中间件 D1/D4：内嵌任务 worker 与 Python 3.11/aio-pika）

- **D1=A 单机单进程内嵌任务 worker**：新增配置
  `TASK_QUEUE_EMBEDDED_WORKER`（默认 `true`）。`TASK_QUEUE_ENABLED=true` 时
  API 进程在 lifespan 内启动内嵌任务消费者，关停时先停 worker 再关闭运行时；
  独立 `agent-base-worker` 与 compose `worker` profile 保留为可选扩容形态。
  **迁移提示**：若仍运行独立 worker，请显式设
  `TASK_QUEUE_EMBEDDED_WORKER=false`，避免 API 内嵌 worker 与独立 worker
  重复消费（幂等表会兜底，但会浪费吞吐）；`TASK_QUEUE_ENABLED=false` 默认
  关闭口径不变，不导入 aio-pika、不连 broker。
- **D4=A Python 3.11 + aio-pika**：`requires-python` 下限由 3.10 升至 3.11
  （`agent-base-memory` 同步），ruff/mypy 目标版本与 CI `test-core` 矩阵
  （3.11/3.13）同步；`[logqueue]` extra 由 `pika` 替换为 `aio-pika>=9.4`。
  任务队列/worker 改为原生异步 aio-pika；日志外送/日志消费保留同步外观，
  由 `AioPikaRunner` 在专属事件循环线程驱动 aio-pika。**迁移提示**：部署
  环境需 Python ≥ 3.11 并重新安装 `.[logqueue]`（不再需要 pika）；
  `LOG_QUEUE_*` / `TASK_QUEUE_*` 配置键与默认关闭口径保持不变。
- **取消清理**：AMQP 建连/拓扑声明阶段被取消时关闭半开信道与连接；
  `AioPikaRunner` 超时后等待取消清理完成，`close()` 先取消并等待在途任务
  再停事件循环，避免探活超时反复泄漏连接。
- 更新 `tests/fakes.py` 与日志外送/消费、任务队列、worker 测试；同步
  ADR-007/015/017、`docs/deployment.md`、`README.md` / `README.en.md`、
  `CONTRIBUTING.md`、`.env.example` 与 `docker-compose.yml`。

### Changed（perf：嵌入查询缓存）

- 记忆包 `CachedEmbedding`（0.2.1）：查询侧的单条 embedding 调用（召回 /
  工具路由 / few-shot / 画像）经有界 LRU + TTL（1 小时）缓存，键为
  `(model, sha256(text))`；并发同键去重；失败（None）不入缓存；批量摄取
  不进缓存。新增配置 `MEMORY_EMBEDDING_CACHE_SIZE`（默认 2048，0 = 关闭）。
  本机实测单条 embedding 往返 p50 108.8 ms（10 次真实调用，预热后）——
  命中路径省掉的就是这一次往返。

### Added（对话保留期清理，默认关闭）

- 调度任务类型 `thread_retention` + 配置节 `RETENTION_*`：按
  `thread_index.updated_at` 找出超过 `RETENTION_MAX_IDLE_DAYS`（默认 90）天
  未活跃的线程，删除其全部数据（复用 `core.threads.purge_thread_data`——
  与 DELETE 端点同一个收口；跨会话记忆保留）。此前状态库只增不减。
- **删数据的功能默认关闭、默认 dry_run**：`RETENTION_ENABLED=false`、
  `RETENTION_DRY_RUN=true`（只逐条打日志）。启用步骤与运行语义见
  `docs/deployment.md` §4d；任务参数只能把运行推向只读演练。
- 运行语义：`RETENTION_BATCH_SIZE`（默认 50）封顶单次处理量、最久未活跃
  的先处理；Redis 全局锁多实例去重（抢不到即让位）；单条失败不中断批次
  （失败线程保留索引行、下轮重试）；树锁争用的线程本轮跳过；枚举后再度
  活跃的线程被复核放过。
- 存储协议新增 `ThreadIndexRepo.list_idle_threads(older_than, limit)`
  （MySQL 实现；memory 后端恒为空）。

### Changed（Breaking：移除 SQLite 存储后端，ADR-016）

- **默认 `CHECKPOINTER_BACKEND` 由 `sqlite` 改为 `mysql`**；后端集合收敛
  为 `mysql` / `memory`。五个持久化组件（对话 checkpointer、基座表
  thread_index/plan_snapshots/message_nodes/tree_pointers、附件存储、
  工具审计、记忆六表）的 SQLite 实现整体删除；依赖
  `langgraph-checkpoint-sqlite` 与 `aiosqlite` 移除。
- `.env` 残留 `CHECKPOINTER_BACKEND=sqlite` 会启动失败，报错带迁移指引
  （设 `mysql` 并配置 `CHECKPOINTER_MYSQL_*`，见 `docs/deployment.md`）。
  配置键 `CHECKPOINTER_SQLITE_PATH` 删除。
- **既有 SQLite 库（如 `agent_base_state.db`）不做数据迁移**——这是停止
  支持，不是搬数据；文件不自动删除，需要保留历史对话的话见
  `docs/deployment.md` 的迁移说明（逐行搬运脚本属独立任务）。
- 本地跑全量测试现在需要 MySQL 在跑：大量持久化语义测试改标
  `@pytest.mark.integration` 连真库（缺库自动跳过，覆盖率门会失守），
  见 `CONTRIBUTING.md`。运行时 MySQL DDL 新增回归锁
  `tests/test_storage_mysql_ddl.py`（空库自举 + 三仓储全量往返）。
- 顺带修复五处只在真 MySQL 上暴露的预存缺陷：运行时 DDL
  `TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP` 精度不匹配（1067）与保留字
  `cursor` 未加引号（1064）——两者让 `_ensure_tables` 在任何 MySQL
  部署的首个查询必炸、invoke 恒 500；MySQL UPDATE 默认回报"改动行数"
  导致同值再 PATCH 误判 404（连接池补 `CLIENT.FOUND_ROWS`）；记忆包 SQL 的
  `NOT LIKE 'profile:%'` 字面 `%` 在 aiomysql pyformat 下未转义；基座/记忆包
  MySQL `_from_sql_ts` 对 pre-1970 的 `OSError` 未兜底（R4-6 复发）。
- 性能基线切换：`experiments/api_bench/` 改连 MySQL（随机后缀临时库 +
  两条 alembic 链建表，与部署同构），基线结果
  `results-mysql-base.md`（28 端点）；SQLite 时代的历史结果仅作参考。

### Added

- 日志外送队列（ADR-015，默认关闭，需 `pip install -e ".[logqueue]"`）：
  `LOG_QUEUE_ENABLED=true` 时服务把每条日志记录（带 `request_id`）异步送进
  RabbitMQ 4.x——root logger 上的外送处理器只做"补 ID → 序列化成一行 JSON →
  入有界队列"，后台线程凑批、发布、等确认、失败退避重连。连不上 RabbitMQ
  不阻塞启动：`/health` 新增 `components["log_queue"]`（`error` → 整体
  `degraded`，HTTP 仍 200），`/metrics` 新增 `log_queue_*` 四项计数。控制台
  日志不变（仍同步写入）。配置节 `LOG_QUEUE_*`；`ENV=production` 下启用时
  沿用占位密码会拒绝启动。
- 命令 `agent-base-log-consumer`（`src/agent_base/entrypoints/logconsumer.py`）：
  独立的日志消费程序——从队列取一批、追加写
  `logs/agent-base-YYYYMMDD.jsonl`、成功后整批确认；写盘失败整批重投。
  RabbitMQ 不可达时按 1、2、4… 秒（封顶 30 秒）退避重连、不退出；
  `--once N` 是有界运行，出错即退出。参数 `--out` / `--batch-size` /
  `--once N` / `--quiet`。
- `JsonFormatter.payload()`：一行 JSON 的字段构造从 `format` 里抽出来，
  供外送格式化器复用（`format` 行为不变）。
- docker-compose 新增可选服务 `logqueue`（`rabbitmq:4-management`，管理界面
  15672）；CI 的 Ubuntu test job 挂 `rabbitmq:4-management` 服务容器，让
  integration 标记的日志外送测试在 CI 上真正执行。
- `miner` 模块（`src/agent_base/modules/miner/`）：`AGENT_MODULES` 加入
  `miner` 即启用。抽取扇出为节点内有界并发（`MINER_EXTRACT_CONCURRENCY`，
  默认 4），外层图恒定 5 个节点步，recursion_limit 不随候选数膨胀；
  候选数硬上限 `MINER_MAX_CANDIDATES`（默认 40）。
- 仓库首个 `with_structured_output` 用户：SeedPlan / CandidateList /
  RecordDraft 三个结构化契约（字段英文标识符 + 中文描述，表头在渲染层
  映射）；抽取纪律"只依据正文、宁缺勿造"写入提示词。
- 正文抓取两级来源：MCP fetch server（`MCP_SERVERS_JSON` 的
  mcp-server-fetch，池内工具名 `web_fetch`）→ 失败降级为搜索摘要回查
  （web_search 以"姓名 单位"回查），降级原因披露进记录 notes 与 errors。
- `POST /v1/agents/{module}/threads/{thread_id}/continue`：断点续跑
  端点——`astream(None)` 从最后 checkpoint 重放未完成节点，extract 幂等
  跳过已 done 候选（零重复消耗）；与审批 resume（要求 pending interrupt）
  分工明确：continue 要求已有落盘状态，未知线程 404。
- scheduler job type `miner_batch`：目标清单离线批跑（线程 id = 目标
  哈希，重跑=续跑；Redis 全局锁多实例去重；单目标失败不中断批次）。
- 产物三件套写 `MINER_ARTIFACT_DIR`（默认 `./artifacts/miner`）：CSV
  （utf-8-sig）/ JSON / Markdown；进度走 PlanEvent 契约（阶段行 + 每
  候选一行）与 `plan_snapshots` 旁路持久化，前端零改动渲染进度。
- merge 保守语义：NFKC 归一（姓名, 单位）去重；差异化字段一律
  `[冲突]` 披露并整体降级为组内最低置信度，绝不静默取舍。

### Added（长任务融入主入口，ADR-014 决策 9）

- chat 主入口自动分流：UI 默认的 `mode=auto` 下，消息命中挖掘意图
  （规则判定，`core/task_routing.py` + 可配置正则 `TASK_ROUTING_PATTERNS`）
  即路由 miner 管线——**用户无需切换模块**，thread 命名空间 / 记忆 / 树
  回写全部维持请求模块不变（决策 5）。优先级：挖掘意图 > 长消息启发
  planner > 普通对话；miner 缺席或 `TASK_ROUTING_ENABLED=false` 静默
  降级；`mode=chat` 显式绕过；regenerate 回溯原 human 文本判定路由。

### Added（token 效率观测，目录 #89）

- **LLM token 用量纯观测计数器**（只记不限，无任何门）：`LlmMetrics`
  单例进 `/metrics`（`llm_tokens_total{profile,direction}` 与
  `llm_calls_total{profile}`，封闭枚举防基数爆炸）；数据源收口在
  `build_llm` 一处挂载的 `LlmUsageMeter`（`BaseCallbackHandler`）——
  astream / ainvoke / bind_tools / with_structured_output 全形态覆盖，
  miner 结构化调用与记忆后台管线同受观测；fast 档非流式工具轮回退
  路径补齐 `usage_metadata` 透传（此前快档工具轮在观测面消失）。
  provider 未回报用量时只计次数、绝不倒推估算；提取失败降级为按
  无用量计次，观测绝不打断调用路径。成本治理（预算门/熔断）下线后
  的观测面重建，服务于 token 效率优化目录（docs/plans/
  2026-11-20-token-efficiency-catalog.md）各条目的收益量化验收。

### Changed（token 效率：缓存对齐，目录 #17/#54/#18/#19）

- **few-shot 段贴尾注入（#17）**：插在最后一条 human 之前（与 recall
  同侧），不再插在 frozen 与全部历史之前——few-shot 内容随查询逐轮
  变化，旧位置每轮在输入头部断开供应商前缀缓存的最长公共前缀（与
  frozen 头部设计初衷相反）；贴尾只牺牲自身之后的缓存。审查 P2-7 的
  提示词首位权重约束不破坏（模块提示词仍在最前，few-shot 反而在全部
  历史之后）。
- **EXECUTE_SYSTEM 拆「恒定纪律前缀 + 变量段贴尾」（#54）**：首条
  SystemMessage 跨子任务逐字节稳定；goal/done/current 三个逐子任务变
  化的插值移到尾部 HumanMessage（`EXECUTE_TASK_TEMPLATE`）——变量
  前置曾让"其后的 frozen + 全历史"逐子任务全量重发无缓存。
- **修剪边界轮对齐 + 滞回（#18）**：爆预算后的贪心切点**向前**推进到
  下一条真实 human（用户轮起点）——kept 体变成"整轮拼接"，轮内新增
  消息装进剩余预算时切点逐字节不动（天然滞回），只在整轮装不下时前
  移一次；对齐丢弃比贪心多（宁少勿超），但不得越过本轮贴尾注入区
  （F1：注入块必须随本轮保留）。checkpointer 追加语义不变——只影响
  模型输入侧的修剪起点。
- **会话摘要挪出 frozen（#19）**：`compose_context` 的冻结段只留画像
  + 记忆块（快照键不再含命中的摘要节点）；摘要走新增 `summary_context`
  的独立贴尾块（新前缀`【长期记忆·会话摘要】`，`build_model_input` 按
  非冻结注入段去重、与召回/附件同侧保留）。旧设计每 ~12 条消息摘要
  推进一次新节点 → frozen 快照键变化 → 全部历史缓存周期性整体重建；
  现在 frozen 字节跨摘要推进恒定，头部缓存不再被后台摘要节奏打断。
  注入顺序 [frozen, summary, recall, attachment, human]。

### Changed（token 效率：miner 读料经济，目录 #62/#63/#57/#64/#65）

- **同 URL 抓取共享（#62）**：extract 节点调用内建 URL→asyncio task
  共享表（URL 归一：去 fragment/尾斜杠，query 保留）——名单页场景
  N 个候选共用同一公示页时，同一页面只抓一次（此前逐候选重抓 N 次、
  作为 N 份独立 prompt 内容发送 N 次）；task 异常对所有等待者重放，
  各自走自己的降级搜索；节点 finally 清理在途共享 task 不泄漏。
- **extract 锚定窗口（#63）**：正文超过 8k 触发阈值时按姓名/单位命中
  点取 ±3k 窗口（多处命中取并集、省略标记衔接、总量受 8k 约束）——
  抽取只需姓名周边局部字段，20k 全文直送是 miner 单项最大输入浪费；
  锚定 miss 回退现状头部截断（保底：宁全文不丢实体），短文原样直过。
- **discover 聚合前预缩（#57，兼 #35）**：URL 归一去重、snippet 截
  200 字符、标题 `_NON_PERSON_HINTS` 粗滤、剥每路重复头部与
  `(来源: engine)` 尾缀——全部前置到 LLM 之前（旧实现 6 查询 × 10 条
  原始渲染截 60k 直送，非人物线索与重复 URL 占据大量输入）；解析
  容错：整路解析不出条目时原样保留（格式演进不丢内容）。
- **RecordDraft.source_url 出 schema（#64）**：模型抄写 URL 是纯输出
  token 开销——extract 侧本就以抓取链接无条件覆盖；schema 删字段，
  提示词无对应指令可删（代码已强制同一约束）。
- **RecordDraft 空值瘦身（#65）**：Optional 字段默认 None +
  `model_dump(exclude_none=True)`，提示词明示"缺失字段省略对应字段
  （不要输出空串）"——输出端不再逐字段写 `"unit": ""`；下游
  merge/report/persist 全部 `record.get(key) or ""` 容错（已逐一核对）。

### Changed（token 效率：planner 重发经济，目录 #3/#31/#32/#4）

- **execute 输入重构（#3+#31，含 #54 后续）**：`_subtask_input` 改为
  [恒定纪律前缀, 原始 human 消息对象（多模态不丢）, 变量贴尾]——旧子
  任务的完整 transcript 不再进模型输入，只以 done 摘要呈现（REPLAN
  同款增量写法）；checkpointer 全量历史仍是 recall 语义载体不动。工具
  轮循环内 `produced` 单独过 `build_model_input`（预算修剪 + #32 折
  叠）——此前 produced 无预算叠加，8 轮工具循环里早轮大输出逐轮全文
  重发。
- **旧 ToolMessage 折叠（#32，core 层）**：`build_model_input` 把超出
  最近 2 个工具轮的 ToolMessage 内容替换为占位副本
  （`[工具结果已省略，共 N 字符]`，tool_call_id/name 保留配对完整，
  原对象不动）；按轮计不拆散同轮多工具结果。chat 与 planner 的工具
  重会话都经此受益。
- **synthesize 瘦身（#4+#55）**：只发 [恒定段, 子任务清单摘要 + 原始
  goal]——synthesize 无工具、无工具往返，执行历史（含全部工具全文，
  ≤12k token）对综合是纯浪费；恒定段前置、变量段贴尾（缓存对齐同规）。

### Changed（token 效率：记忆后台增量化，目录 #74/#76/#77）

- **consolidate 批量化（#74）**：≤5 条候选合并为单次 LLM 调用（每条候
  选仍各自做相似检索取冲突上下文，裁决合并为一次）——prompt 骨架从
  ≤5 份并成 1 份；输出按候选序号 JSON 数组解析（单对象旧格式在单候选
  场景容错接受）；解析失败回退逐候选路径（`_parse_json_block` 抛错也
  走回退，绝不让候选因批量格式问题丢失）。审计合并为一次 consolidate
  记录。
- **summary 增量切片（#76）**：`update_summary` 按 prior 的
  `covered_message_count` 把转写切到**新增段**——只摘要增量 + prior，
  不再每轮全量重算（covered 差值写回，修掉线程口径 covered 计数恒回
  抄旧值的旁支问题）；orchestrator 向管线传全量消息供切片。
- **summary 增量门槛（#77）**：新增 `MEMORY_SUMMARY_MIN_NEW_MESSAGES`
  （默认 4）——距上次摘要的未覆盖消息数不足时跳过更新（零 LLM 调
  用）。这是避免重复计算的门槛，**不是**对话轮次上限：对话长度本身
  不受任何限制。

### Changed（token 效率：装配与提示词压缩，目录 #6/#7/#8/#9/#11/#13/#15/#30/#34/#39/#51/#66/#78/#83/#84）

- **writer 显式禁用工具循环（#51）**：`build_writer_graph` 传
  `tools=[]`——写作请求每轮不再背全部共享池工具的 docstring 与
  schema（MCP 接入后更重；基座契约本就支持空列表禁用）。
- **SeedPlan.focus 删除（#6）**：scope 提示词不再要求产出 focus，
  schema 删字段——全链路无读者，每次运行白产一句输出。
- **discover 提示词去重（#7）**：同候选去重与 http/https 链接校验由
  代码前置强制（`_shrink_search_snippets` + `_normalize_candidates`），
  提示词删两行逐轮重发的无效纪律。
- **echo 样板工具出默认池（#13）**：`CHAT_ECHO_TOOL=true` 显式开启
  （演示/回归用）——生产默认池不再随所有模块所有轮绑定 76+208 字符
  的与任务无关的工具。
- **附件头部瘦身（#15）**：`[附件文件：名（格式，N 页，M 字符）]` →
  `[附件文件：名（格式）]`——页数/字符数对模型价值极低。
- **format_web_context 截断与 engine 去除（#30+#34）**：单条摘要截
  240 字符、整体 4000 字符兜底（此前 snippet 长度完全由引擎决定、
  模型可要 20 条，单次工具结果理论无界）；`(来源: engine)` 标签去除。
- **miner schema 描述压缩（#8+#66）**：RecordDraft/CandidateDraft/
  SeedPlan 的 Field description 压成 2-4 字短标签，纪律只留提示词
  （structured_output 会把提示词与 schema 描述同时发送，40 候选 ×
  每次去重 ~500 字符）。
- **EXTRACT_SYSTEM 纪律压缩（#9）**：5 条 bullet 压成 3 行内联
  （语义不损失），40 候选 × ~220 字符/run 的重复重发减半。
- **web_search docstring 压缩（#11+#39）**：419 字符的 query 规范
  示例压缩为一句（细则单通道保留在 few-shot 种子库，消灭双份教学）。
- **画像紧凑序列化（#78）**：`json.dumps(profile, indent=1)` →
  `separators=(",", ":")`——每轮省 ~10-15% 画像体积。
- **EXTRACTION_PROMPT 压缩与工具行配额（#83+#84）**：374 字符抽取
  提示词压到 ~230；转写工具行截 300→120 字符（工具密集轮次不再挤占
  转写预算挤掉真实对话）。

### Changed（token 效率：估算校准与 planner/server 清理，目录 #20/#21/#47/#50/#58/#60/#61/#69/#70/#94/#101/#102）

- **token 估算校准（#20+#21）**：`token_of` 计入 AIMessage 的
  `tool_calls`（工具名+args JSON 此前零计数，工具重会话被低估
  20-40% → 超修剪目标甚至超窗 400 整包重发）；tool 消息的 ASCII 系数
  0.25→0.3（JSON/代码 ~3 字符/token，`estimate_tokens` 增加可选系数
  参数，向后兼容）。
- **多模态查询修正（#94）**：`_last_user_text` 用 `content_text` 拼
  text 段——直接 str 化会把 base64 图像 repr 混进路由选样与 few-shot
  嵌入查询。
- **check 空输出原地重试（#47）**：空输出/过短摘要先 revert 回
  pending 原地重试一次（attempts 已计数）——模型一次空产出不再直接
  触发整轮 replan（新计划 + 重执行剩余全量）；重试仍空才判 failed
  （评审修正 3 的"不得静默放行"保持）。
- **plan goal 截断（#50）**：规划只需意图——超长 goal 截 2000 字符
  （上限 100k 字符的消息全文直进 PLAN_PROMPT 是纯浪费）。
- **discover 每查询 10→6 条（#58）**：候选上限 40，6×10=60 原始结果
  冗余；预缩去重后不损失候选面。
- **extract 降级内容剥格式（#60）**：搜索摘要回查内容经
  `_shrink_search_snippets` 剥头部/URL 行——此前 format_web_context
  渲染整段当"正文"送抽取。
- **降级路径常量前置 + schema 精简（#61+#69+#70）**：`make_structured_invoke`
  的降级头（指令 + 去 title 的紧凑 schema）在工厂层构建一次并进程内
  缓存——40 个并发候选调用共享同一段前缀（此前可变正文在前、1156 字
  符常量 schema 在尾，逐调用重建）。
- **祖先链只算一次（#101）**：invoke 路径的 `build_path` O(n) 计算
  物化与摘要候选共用（复制粘贴两遍是维护陷阱）。
- **compose_context 死参数删除（#102）**：`query` 参数实现体从不引用
  ——删参数并明确"frozen 与查询无关"契约（防后来者误加查询相关内容
  破坏冻结语义）。

### Removed

- **成本治理模块整体下线**（原 T4：LLM 用量计量 + 日/月预算熔断）：与
  长任务执行结构性冲突——miner 这类长任务（ADR-014）运行中途撞上日预算
  会被 invoke / continue 建流前的预算门 429 打断，故计量与熔断一并移除，
  长任务护栏回归 `AGENT_RECURSION_LIMIT` / `MINER_MAX_CANDIDATES` /
  `TOOL_TIMEOUT_SECONDS`。涉及：`extensions/costmeter.py`、`CostSettings`
  与 `Settings.cost`、`build_llm` 的用量采集回调、server lifespan 的账本 /
  预算门 / flush 循环装配、invoke 与 continue 路由的 429 块、`/health` 的
  `cost` 组件、`/metrics` 的 `llm_tokens_total` / `llm_cost_cny_total`、
  `scripts/quality_report.py` 的成本分析节（数据源三份收为两份）、
  `examples/budget_gate_demo.py`；`RedisService` 的 `incr_by_float` /
  `incr_by_float_with_ttl` / `expire` 三个原语唯一调用方是成本计数器，
  随之成为死代码一并移除。
- 残留的 `COST_*` 环境变量由 pydantic-settings 对未知键的默认忽略吸收，
  不新增 fail-fast（既有 `.env` 不必清理即可继续用）。
- MySQL 基座链新增 `0011_drop_cost_usage`：删除遗留的 `cost_usage` 孤儿表
  （该表历史上由运行时幂等 DDL 自举、从未进过迁移链；sqlite 后端无
  alembic，孤儿表随库文件留存，无害）；Redis 残键 `cost:day:*` /
  `cost:month:*` 自带 TTL，自动过期。
- 文档同步：ADR-012 修剪成本计数相关段落（Redis 共享层其余用途——nonce /
  分布式锁 / 注入快照 / SSE 镜像 / 夜间批锁——全部保留），ADR-001/006/007/008
  修剪定位句与数据面清单。

### Changed

- **miner 候选级断点续跑（ADR-014 修订）**：extract 节点逐候选完成即
  `emit_plan` + 落 `plan_snapshots` 旁路表（record 嵌入候选任务行，带
  `candidate_id` 血缘键；SSE 契约不变，`emit_plan` 按契约剥离非契约
  字段）。节点中止（断流/取消/工具抛 BaseException）时收割已完成的
  future 结果落表后再上抛；`/continue` 重放时按旁路快照收割跳过已
  完成候选——此前 extract 的状态只在节点返回时提交，节点中途断流会
  整批重付（≤40 次 fetch+LLM）。
- **miner 薄记录补源**（`MINER_THIN_EXTRACT_RETRY`，默认开）：首源只
  抽出骨架行（非空实质字段 ≤1）时定向补搜一次并字段级择优合并——
  真实产物中"姓名+年度"骨架行的主因是首源为栏目页而管线没有补源回路。
- **miner 垃圾正文防护**：池的空结果指引/韧性黑名单短路文案是正常
  字符串返回，按特征识别为无正文（转入摘要降级或判失败），不再产出
  基于提示文本的假记录。
- **miner 空产出不再出货**：records 为空时不写产物文件、不标
  `finished`（batch 的 already_done 跳过不误吞失败目标），返回明确的
  失败摘要（含首要原因）而不是"挖掘完成：0 条"的空三件套。
- **miner scope 重置数据面通道**：同线程第二次挖掘（重发/重新生成/
  新目标）从干净状态起跑，records 不再与上一轮合流进同一份产物。
- **同线程运行互斥**：invoke / continue / resume 认领进程内运行锁，
  同线程并发流得 409（锁由 `_event_stream` 在流终结时释放，断连/
  异常路径都覆盖；多 worker 部署需分布式版，预留 Redis 扩展点）。
- **`/plan` 端点摘除 planner 门**：`plan_snapshots` 快照读取不再要求
  planner 模块在位——miner-only 部署的挖掘进度查询此前恒 503；无
  快照且 planner 缺席才 503。
- **挖掘路由默认正则收紧**：否定守卫（不要/无需…一票否决）+ 宾语
  收敛为实体名单类名词（裸"清单/列表/人物"移除）+ 字段枚举分支要求
  三字段共现。旧默认对日常对话实测 4/9 误伤（"整理文档要点列清单"、
  "不要挖掘名单"等），误入 miner 白付整批搜索成本；回归矩阵见
  `test_task_routing_invoke`。
- **fast 档工具轮移出事件循环**：`_ToolSafeStreamChatOpenAI._astream`
  的非流式回退（同步 `_generate`，秒级起步）改为 `asyncio.to_thread`——
  此前会冻结整个事件循环，单 worker 下所有并发请求停摆到调用结束。
- **搜索相关性评分支持无空格中文查询**：query 无空白分隔且含 CJK 时
  切字符 bigram 匹配——中文种子查询（挖掘管线无分词纪律约束）此前
  排序恒退化成原序。
- planner execute 的子任务目标恒取最后一条 human 消息（此前取
  `messages[-1]`，第一个子任务执行完后 goal 变成上一轮的工具输出）。

### Fixed

- **附件块被 frozen 遮挡丢弃（目录 #14，token + 正确性双修）**：附件
  SystemMessage 不再提前 append 到消息序列头部，改为在记忆块之后、
  human 之前插入——生产注入顺序从 [attachment, frozen, recall, human]
  变为 [frozen, recall, attachment, human]。旧顺序下 build_model_input
  的贴尾回溯在 frozen 处停止，附件块被当历史注入副本整体剔除（模型
  根本看不到附件，≤50k 字符/文件的解析与注入成本全白花）；新顺序下
  回溯收集 [attachment, recall] 连续段后停在 frozen，附件块保留、
  frozen 照常提升到输入头部。回归锁：引擎级（修复后的生产顺序 +
  历史冻结副本剔除）与 server 级（附件块紧贴 human 且在 frozen 之后，
  旧顺序直接失败）双覆盖。
- 审批门未知动作 fail-closed：decision.action 不属于 approve/reject/
  modify 时按拒绝处理返回 ToolMessage——此前的 if/elif 链对未知值
  不命中任何分支，直接按原参数执行（fail-open，与审批门的存在目的
  相反；脏 resume 值/直驱 Command/未来契约漂移均受此保护）。
- `miner_batch` 批跑锁续租：持锁期间按 TTL/3 心跳续租
  （compare-and-expire，与夜间批同款）——多目标批时长必然超过 300s
  默认 TTL，无续租会让锁过期、另一实例重复跑全量批。
- `core/context.py` `build_model_input` 修剪边界：预算切点落在工具
  调用序列内时，旧实现向前 pop 会在"只剩一条孤儿 ToolMessage"的角落
  （`len(kept)>1` 守卫恰在此刻放行）产出上游 400 拒绝的输入；改为向后
  扩界，把配对的 AIMessage(tool_calls) 整轮纳入（回归测试
  `test_build_model_input_boundary_inside_last_tool_run_extends_back`）。

## [0.5.0] - 2026-11-17

会话消息树（ADR-013）：在长对话的任意消息节点分出岔路，每个子节点消息
完整保留、可维护。分岔 / 编辑重发 / 重新生成统一为"在任意节点下追加子
节点"一个原语；活跃分支指针持久化，刷新/重启不回第一分支。

### Added

- 树存储三表：`message_nodes`（append-only + 软删除）、`tree_pointers`
  （会话级活跃叶子指针）、`node_summaries`（分支感知摘要，记忆包 0002
  迁移）；alembic `0010_message_tree` 主库迁移。树数据在 SQL，树写锁走
  ADR-012 的 `RedisService`（`lock:tree:{thread_id}`，缺席退化进程内锁）。
- 树路由 `/v1/agents/{module}/threads/{thread_id}/tree`（读）、
  `/nodes/{node_id}` PATCH（重命名/星标）与 DELETE（子树软删）、
  `/nodes/{node_id}/restore`（恢复）、`/jump`（切换活跃分支）、
  `/export`（Markdown/JSON 导出）；全部属主校验（404 掩蔽）。
- invoke 树钩子：请求体新增 `parent_node_id`（分岔挂载点）与
  `regenerate`（不追加 human 节点，在既有 human 下重跑产生 AI 兄弟）；
  轮次完成后按消息 id 判重回写锚点，锚点漂移/树被并发改动时自弃、
  下轮物化自愈；`/threads/{id}` 历史端点首访自动迁移为树。
- `materialize_branch`：jump/分岔后按 parent 链重写 checkpointer 活跃
  路径——checkpointer 保持"活跃路径的执行缓存"定位，历史永不改写。
- SSE 树事件：分支切换/节点追加经契约事件透传。
- 开发验收工具 `scripts/dev/e2e_tree_check.py`（主阶段 + 重启持久化
  阶段）与 `scripts/dev/mock_llm.py`（OpenAI 兼容 mock，零 key 全链路）。
- 回归锁：`test_message_tree.py`（18 用例）、`test_tree_persistence.py`。

## [0.4.0] - 2026-11-02

Redis 承载治理状态外置（ADR-012）：多 worker 部署从"不建议"变为
"开箱可用"。`REDIS_ENABLED=false` 时全部回退进程内实现，单进程行为与
0.3 一致。对话与记忆的持久化后端不变（sqlite/mysql）。

### Added

- Redis 共享状态服务：主依赖 `redis>=5.0`（asyncio 客户端）；
  `RedisSettings` 配置节（`REDIS_*`，默认开启、启用即承诺——连不上拒绝
  启动）与 `extensions/redissvc.py::RedisService`（键前缀隔离、命令超时、
  分布式锁 SET NX PX + token + Lua 安全释放、Pub/Sub 原语）。
- 预算门跨 worker：`RedisCostCounters`（日/月键 `INCRBYFLOAT` + TTL，
  flush 周期累加、失败有界积压重试）+ `CostGovernor.acheck()/astatus()`
  （共享值判定；Redis 读失败回退进程内值——只会少记不误熔断）。
  SQL 明细账本不变。
- nonce 防重放外置：`SET nonce:{user_id}:{nonce} NX EX 2×窗口`，
  跨 worker 重放被拒；Redis 故障回退进程内 LRU。
- 记忆域共享状态（memory 包 0.2.0）：`CaptureLocks` / `SnapshotCache`
  协议 + Redis 实现（捕获锁等待超时跳过本轮；快照键
  `snap:{thread}/{user}/{agent}`，TTL 限界，purge 按前缀清理）；
  entry point 契约扩展为 `build(*, settings, llm, fast_llm, redis=None)`
  ——`inspect.signature` 判断后透传，0.1 老插件不破坏。
- 夜间捕获批全局去重锁：多实例只跑一份，其余让位（`reason=locked`）。
- SSE 事件镜像：invoke/resume 的契约事件 best-effort 双写 Pub/Sub 频道
  `sse:{thread_id}`；新增只读观察端点
  `GET /v1/agents/{module}/threads/{id}/events`（属主校验，at-most-once，
  未启用 Redis 时 503）；订阅侧解码 `events.decode_event`。
- `/health` 新增 `components["redis"]`（未启用即缺席；ping 失败 degraded）。
- 部署：docker-compose 增 `redis:7.4`（AOF + healthcheck + 命名卷），
  app 覆盖 `REDIS_URL`；CI test job 挂 redis 服务容器；
  `tests/fakes.py::FakeRedisService` 手写替身 + `tests/test_redis_service.py`
  （核心集 Fake 语义 + integration 真连语义）。
- 文档：`docs/adr/012-redis-shared-state.md`；`docs/deployment.md` §4
  重构为"单进程口径表（REDIS_ENABLED=false）+ §4b Redis 共享层"。

### Changed

- **破坏性**：`AuthBackend.authenticate` 协议由 sync 改 async（0.4 唯一
  破坏性契约变更；自定义后端实现需改 `async def`，调用方 `await`）。
- `deps.get_current_user` 与 invoke 路由改 async 调用；`HmacHeaderAuth`
  新增 `bind_redis`（lifespan 装配后注入共享 Redis）。
- invoke 的预算门与 `/health` 的 cost 组件改调 `acheck()/astatus()`；
  进程内同步 `check()/status()` 保留。
- 版本：agent-base 0.4.0；agent-base-memory 0.2.0（依赖
  `agent-base>=0.4,<0.5`）；核心测试套件经 conftest 默认
  `REDIS_ENABLED=false`，覆盖率门（≥85%）零 Redis 依赖。

## [0.3.0] - 2026-10-22

记忆子系统拆为独立发行包。基座只保留契约与装配点；不改任何业务语义
（检索排序、形成管线、API 路径与 JSON 形状都不变），但导入路径与
依赖方式是破坏性变更。

### Added

- 独立包 `agent-base-memory`（源码 `packages/agent-base-memory/`，
  导入名 `agent_base_memory`，版本 0.1.0，依赖 `agent-base>=0.3,<0.4`）：
  记忆存储（sqlite / MySQL）、向量与 BM25 检索、形成管线、知识库工具，
  以及 `/v1/memory` 路由（`agent_base_memory.api:routers`）。
- 装配契约：`agent_base.memory` entry point 组，`service`
  （`plugin:build`，返回服务 + 工具）与 `routes`（`api:routers`）
  两个入口；基座由 `core/memory_plugin.py` 发现并装配，源码不 import 记忆包。
- 基座存储层 `agent_base.core.storage`：线程索引与计划快照的
  sqlite / MySQL / memory 三后端及 `CoreStore` 端口，随基座版本管理。
- 新端口：`MemoryServicePort`（服务装配类型）与 `ChatInvokerPort`
  （快档模型只要求 `ainvoke`，不再要求 `BaseChatModel`）。
- 模块包：`AGENT_MODULE_PACKAGES` 配置让模块来自独立发行包；
  registry 按前缀顺序查找，同名 first-wins。
- 可选依赖：`pip install "agent-base[memory]"`。
- CI：`memory-package` 作业构建记忆包 wheel 并断言两个 entry point；
  `tests/test_memory_plugin.py` 用静态 import 扫描与缺包启动用例守住边界。
- 文档：`docs/adr/003-split-memory-package.md` 与
  `docs/memory-package-split.md`（目标布局、迁移兼容、验收结果、已知限制）。

### Changed

- `MEMORY_ENABLED=true`（默认）现在是承诺：没装记忆包即启动失败，
  错误信息给出安装命令；显式设 `false` 时零发现、零导入，`/v1/memory` 返回 404。
- 版本 0.3.0；mypy 的 `files`、ruff 的路径与 pytest 覆盖率口径都覆盖两个包。
- 容器与 compose：启动命令依次跑基座链与记忆链；镜像携带
  `/app/alembic` 与 `/app/memory-alembic` 两套迁移资产。
- `AgentRuntime.thread_index` / `plan_store` 的类型改为 `CoreStore`。
- `.env.example`、README、部署/模块/设计文档同步双包布局。

### Removed

- `src/agent_base/memory/` 整棵子树与 `agent_base.memory.*` 导入路径
  （机械改名为 `agent_base_memory.*`）；`entrypoints/routes/memory.py` 迁入记忆包。
- 基座 `alembic/versions/0004/0005/0007` 的建表逻辑改为空壳（revision 链保留，
  老库仍可 `upgrade head`）。

### Fixed

- MySQL 集成（`test_memory_store.py::test_mysql_store_semantics`）：PyMySQL 1.2.1 起
  删除了 `escape_bytes_prefixed`（PyMySQL#1274），1.2.3 又把它换成字符串占位符，
  而 aiomysql 0.3.2 在模块导入处 import 该名字——1.2.1/1.2.2 报 ImportError，
  1.2.3 让任何 BLOB 参数（记忆向量）抛 `TypeError: 'str' object is not callable`。
  现钉 `pymysql>=1.1,<1.2.1`。
- `memory_versions.seq` 缺独立索引，MySQL 8 建表报
  `1075: there can be only one auto column and it must be defined as a key`；
  建表与迁移各补 `KEY idx_versions_seq (seq)`。

### 升级 0.2 → 0.3

```bash
pip install -e ".[memory]"        # 或 pip install -e packages/agent-base-memory
python -m alembic upgrade head                                  # 基座链（不变）
python -m alembic -c packages/agent-base-memory/alembic.ini upgrade head
```

记忆链首迁移幂等（`CREATE TABLE IF NOT EXISTS`），0.2.0 的老库无需 `stamp`，
表已在、版本写入 `alembic_version_memory`。容器内路径换成 `memory-alembic/alembic.ini`。

回滚：记忆链 `downgrade base` 会删除六张记忆表并保留基座表；或卸载记忆包并设
`MEMORY_ENABLED=false`。应用回滚到 0.2.x 不需要改表结构。
## [0.2.0] - 2026-10-22

首个可公开 fork/star 的 P0 版本。仅工程、文档与打包改动，运行行为不变。

### Added

- **许可证**：`LICENSE`（Apache-2.0 官方全文）与 `NOTICE`（版权、项目 URL 与声明）。
- **公开文档**：`docs/adr/001-langgraph-as-runtime.md`（运行时选型、候选对比、
  CVE 版本地板）、`docs/adr/002-module-contract.md`（显式清单 + fail-fast 契约）、
  `docs/module-guide.md`（五步接入 + 检查清单）、`docs/deployment.md`
  （三种部署形态、环境变量、健康/指标、单进程口径、迁移、安全、容器）、
  `docs/design-review.md`（已知边界 H2–H6 与质量门）。
- **社区文件**：`CONTRIBUTING.md`、`SECURITY.md` 与本变更记录。
- **容器**：多阶段 `Dockerfile`（python:3.12-slim、非 root uid 10001、
  `HEALTHCHECK /health`、复制 alembic 资产）、`docker-compose.yml`
  （app + MySQL 8.0、utf8mb4、健康检查、命名卷、启动前迁移）与 `.dockerignore`。
- **打包**：`[migrate]` extra（Alembic / SQLAlchemy / PyMySQL，部署迁移用）。
- **CI**：新增 docker 构建 job；pip 缓存；MySQL 服务容器升级到 8.0。

### Changed

- `pyproject.toml`：版本 0.2.0；补齐 `license`、`authors`、`keywords`、
  `classifiers`（含 Apache-2.0 与 `Typing :: Typed`）与 `[project.urls]`。
- `docs/` 正式入库：`.gitignore` 删除 `docs/` 忽略行与"docs 不得入库"策略注释；
  内部计划文档继续由 `docs/plans/` 规则排除。
- README：新增 CI / License / Python 徽章与 `docker compose` 快速开始；
  范围红线改为 ADR 链接；项目结构树补全容器、许可证与社区文件；
  设计决策节改为仓库内链接；新增「许可证」「贡献」两节；
  修复配置表在「附件格式」引用块处断裂（三行回到表格）；
  MySQL 版本说明 5.7 → 8.0。
- CI：`test` job 的 MySQL 服务容器从 5.7 升到 8.0（与
  `langgraph-checkpoint-mysql` 的 `>=8.0.19` 要求对齐），乱码注释改为英文，
  `setup-python` 启用 pip 缓存。

### Fixed

- `modules/planner/graph.py`：`graph.add_node(name, make(ctx))` 改为
  `graph.add_node(name, cast(Any, make(ctx)))` 并删除 `# type: ignore`，
  消除 mypy 在上游 langgraph 版本间的 `arg-type` / `unused-ignore` 抖动。

## [0.1.0] - 2026-09-20

初始骨架：LangGraph 运行时 + 显式模块注册 + 嵌套配置 + CLI/HTTP 入口，
记忆、成本治理与 SSE 事件契约的首个可用版本。

### Added

- 核心装配层（config / contracts / registry / llm / bootstrap / graphs）与
  `chat` / `writer` / `hello` 样板模块。
- 长期记忆（混合检索、形成管线、版本审计、文档知识库）与 `MemoryPort` 契约。
- 成本计量、日/月预算熔断、`/metrics` 与 `/health`。
- 共享工具池（超时、审计、重名快速失败）、MCP 工具来源。
- FastAPI + SSE 服务入口、supervisor 多 Agent 模板、planner 任务模式。
