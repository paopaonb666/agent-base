# ADR-017：RabbitMQ 任务队列与领域事件总线（默认关闭）

- 状态：已采纳（未发布，WP3）
- 日期：2026-12-26
- 相关：ADR-007 进程内调度器（修订：触发仍在进程内，执行可队列化）、
  ADR-015 日志外送队列（保留，共用 RabbitMQ 与 `extensions/amqp.py`）、
  ADR-012 Redis 共享状态（锁/幂等/限流）、`extensions/taskqueue.py`、
  `entrypoints/worker.py`、`core/storage/sql_base.py`（outbox / task_idempotency）
- 配置节：`TASK_QUEUE_*`（`core/config.py` 的 `TaskQueueSettings`，默认
  `TASK_QUEUE_ENABLED=false`）

## 背景

ADR-007 把定时/事件触发收进进程内调度器，并明确否决了"消息队列作为任务
系统"——当时基座是单进程定位，引入 broker + worker 的部署成本大于收益。
随着多实例部署、记忆捕获/文档摄取/保留期清理等后台任务增多，进程内
`spawn_background` 的局限暴露出来：

- 进程重启或崩溃会丢失在途任务，没有重试与死信；
- 多个 API 实例各自执行后台任务，缺少统一的消费端幂等与并发控制；
- 任务与请求生命周期耦合，长任务（摄取、夜间批）会与请求争抢事件循环；
- 领域事件（线程创建、记忆更新、文件摄取）没有统一的发布通道。

同时，ADR-015 已经引入 RabbitMQ 作为日志外送通道，并验证了默认关闭、
连不上不阻塞启动的口径。WP3 在此基础上把 RabbitMQ 的定位从"仅日志外送"
升级为**任务 + 领域事件总线**，但保留默认关闭与进程内回退。D4=A 起客户端
统一为 aio-pika（Python ≥ 3.11）。

## 决策

1. **定位（D2=A）**：RabbitMQ 承载两类消息——
   - **任务队列**：`memory_capture` / `ingest` / `scheduler` / `retention`
     四类后台任务，默认由 API 进程内嵌 worker 消费（D1=A），也可显式
     关闭内嵌 worker 后由独立 `agent-base-worker` 进程消费；
   - **领域事件总线**：`thread.created` / `memory.updated` / `file.ingested`
     等事件经 outbox 发布到 topic 交换机，先只发不消费，后续接审计/通知。
   日志外送（ADR-015）继续保留，使用独立交换机/队列，不与任务混用。
2. **部署形态（D1=A）**：默认单机单进程。`TASK_QUEUE_ENABLED=true` 且
   `TASK_QUEUE_EMBEDDED_WORKER=true`（默认）时，API 进程在 lifespan 内
   启动内嵌任务消费者；需要独立扩容 worker 时显式设
   `TASK_QUEUE_EMBEDDED_WORKER=false` 并运行 `agent-base-worker`。两者共用
   同一份 `Settings` 与 MySQL/Redis。未启用队列时，API 保留
   `spawn_background` 回退。
3. **可靠性口径（D3=A / D5=A）**：任务消息**至少一次**投递 + 消费端幂等。
   - 发布端：持久化消息（`delivery_mode=2`）+ publisher confirm；发布失败
     抛 `TaskQueueError`，调用方回退进程内执行或记录错误；
   - 消费端：成功处理后 ack；失败按退避重投；超过最大尝试次数进死信队列；
   - 幂等：消费前用 `message_id` 在 `task_idempotency` 表占位，已完成直接
     ack，失败释放占位允许重投；并发重复消费时后到者 requeue。
4. **客户端选型（D4=A）**：Python 下限升到 3.11，RabbitMQ 客户端统一为
   `aio-pika`（`[logqueue]` extra）。任务队列/worker 走原生异步；日志外送/
   日志消费保留同步外观，由 `AioPikaRunner` 在专属事件循环线程驱动
   aio-pika。客户端细节封装在 `extensions/amqp.py`、`extensions/taskqueue.py`
   与 `extensions/logqueue.py`，不影响上层接口。
5. **拓扑（全部持久化、幂等声明）**：
   - `agent-base.tasks`（direct）：routing key = task type，绑定四个任务队列
     `tasks.memory_capture` / `tasks.ingest` / `tasks.scheduler` /
     `tasks.retention`；队列参数
     `x-dead-letter-exchange=agent-base.dlx`、
     `x-dead-letter-routing-key=dlq.<task_type>`；
   - `agent-base.dlx`（direct）：每个任务队列对应 `dlq.<task_type>`；
   - `retry.<task_type>.<delay>s`：`x-message-ttl=<delay*1000>` +
     `x-dead-letter-exchange=agent-base.tasks` +
     `x-dead-letter-routing-key=<task_type>`，默认 30s / 120s / 600s 三档；
   - `agent-base.events`（topic）：领域事件，routing key = event type；
   - 日志外送仍为 `agent-base.logs`（direct）→ `agent-base.logs.app`。
6. **消息属性规范**：任务/事件消息统一
   `BasicProperties(delivery_mode=2, content_type="application/json",
   app_id="agent-base", message_id=<uuid>, timestamp=<unix 秒>,
   headers={"task_type": ..., "attempt": N, "message_id": ..., "request_id": ...,
   "trace_id": ...})`。日志外送消息补 `timestamp` 与 `headers`
   （`request_id` / `trace_id`，从日志 JSON 提取）。
7. **消息只带引用与脱敏（条目 66/130）**：任务 payload 只放
   `user_id` / `agent_id` / `thread_id` / `turn_node_id` / `file_id` 等引用，
   worker 回查 checkpointer / filestore / MySQL 重建输入；发布前经
   `sanitize_task_payload` 丢弃敏感键（password/secret/token/api_key/
   authorization/cookie 等）、截断长字符串，单条 payload 上限 16 KB，超限拒绝。
8. **任务类型白名单与灰度（条目 72）**：`TASK_QUEUE_ENABLED=false` 默认关闭；
   开启后 `TASK_QUEUE_TASK_TYPES` 决定哪些任务类型走队列（默认四类全开），
   未列出的类型保留进程内回退。发布失败（broker 不可达、confirm 超时/被拒）
   时调用方回退进程内执行，不阻塞请求。
9. **worker（条目 59–63）**：
   - 默认内嵌在 API 进程（`TASK_QUEUE_EMBEDDED_WORKER=true`）；独立命令
     `agent-base-worker` 保留为可选扩容形态，支持 `--once N`（有界运行）与
     `--queues`（逗号分隔队列名或 task type）；
   - `TASK_HANDLERS` 注册表按 task_type 分派；未知类型直接 nack 不重投进 DLQ；
   - 每个任务 `asyncio.wait_for(task_timeout_seconds)`；超时按失败处理；
   - 失败按 `retry_delays_seconds` 投递到 TTL 重试队列（`attempt+1`），超过
     `max_attempts` 用 `nack(requeue=False)` 经 DLX 进死信队列；
   - 消费前 `task_idempotency` 占位；成功后写结果摘要；失败释放占位；
   - SIGINT/SIGTERM 置停止事件，当前消息处理完后退出，未 ack 消息由 broker
     重投；断线按指数退避重连（上限 `TASK_QUEUE_RECONNECT_MAX_SECONDS`）；
   - scheduler 任务在 worker 侧仍用 Redis 全局锁 `lock:scheduler:<job>` 去重。
10. **调度器修订（ADR-007）**：调度触发仍在 API 进程内（`Scheduler` 的
    定时循环不变），但 `_execute` 在任务队列支持对应类型时改为发布任务：
    `thread_retention` / `audit_retention` 发 `retention` 队列，其他任务发
    `scheduler` 队列；入队失败回退进程内执行。这样保留"触发在进程内"的
    单进程口径，同时把执行移出 API 事件循环。
11. **可观测（条目 64/74）**：
    - `/health` 在任务队列启用时增加 `components["rabbitmq"]`（1 秒超时
      `ping()`：连接可达 + 队列可 passive declare）；失败为 `error`，整体
      `degraded`，HTTP 仍 200（与日志外送同口径）；
    - `/metrics` 追加 `rabbitmq_queue_ready{queue}` /
      `rabbitmq_queue_consumers{queue}`（任务队列 + DLQ）与
      `log_queue_ready{queue}`（日志队列，连接健康时）；
    - 积压告警阈值与排查步骤见 `docs/deployment.md` §4g。
12. **多环境隔离（条目 71）**：`TASK_QUEUE_VHOST` / `LOG_QUEUE_VHOST` 可覆盖
    URL 内嵌 vhost；部署文档给出 dev/staging/prod 独立 vhost + 用户权限示例。
13. **集群/HA（条目 76）**：当前 compose 为单节点 RabbitMQ；文档记录单节点
    风险与未来 quorum queue / 集群方案，不在本轮实现。
14. **新表迁移（条目 140）**：`outbox_events` 与 `task_idempotency` 放主迁移链
    `alembic/versions/0012_middleware_tables.py`，运行时 DDL 同步；记忆表不新增。

## 被否方案

- **Celery / Dramatiq**：引入新依赖与独立调度模型，且与现有 aio-pika/
  ADR-015 重复；当前四类任务用轻量注册表 + aio-pika 足够。
- **继续用 pika 线程桥接**：D4=A 已把 Python 下限升到 3.11，统一到
  aio-pika 可去掉 pika 依赖与双客户端维护成本。
- **Redis Streams 作为任务队列**：ADR-012 明确 Redis 只做治理状态外置，
  任务/事件与日志共用 RabbitMQ 更符合定位；Redis 故障不应丢任务。
- **进程内队列 + 多副本**：无法跨进程重试/死信，重启丢任务；不满足 WP3 目标。
- **任务消息携带正文**：broker 落盘敏感数据、消息体积不可控；改为只带引用。
- **默认开启**：会改变现有单进程部署形态；保持默认关闭 + 显式启用。

## 后果

正面：

- 后台任务从 API 事件循环解耦，可独立扩容 worker、失败重试、死信可查；
- 任务与领域事件有统一拓扑、消息属性与脱敏规范；
- 默认关闭时零行为变化（不导入 aio-pika、不连 broker、全部进程内回退）；
- 发布失败回退进程内执行，broker 故障不阻塞请求；
- 队列深度与健康状态可观测，积压有文档化告警口径。

代价（明示）：

- 至少一次语义要求消费端幂等；`task_idempotency` 表会随任务量增长，需按
  保留期清理（可复用 WP2 审计保留期任务扩展）；
- 重试队列依赖 RabbitMQ TTL + DLX，消息在重试队列中不可见为"待处理"，
  排查时需同时看主队列、重试队列与 DLQ；
- 内嵌 worker 与 API 同生命周期；独立 worker 与 API 版本需同步升级
  （消息格式/拓扑变更不向后兼容时需停机窗口）；
- 单节点 RabbitMQ 是单点；生产高可用需后续集群/quorum queue 方案；
- `TaskWorker` 的 pending 占位采用"释放后重试占位"，极端并发重复消费时
  可能短暂重复执行，最终由幂等表与业务幂等兜底。
