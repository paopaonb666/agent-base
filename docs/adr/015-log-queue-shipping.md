# ADR-015：日志经 RabbitMQ 异步外送（默认关闭的旁路通道）

- 状态：已采纳（未发布）
- 日期：2026-12-21
- 注记：实现见 `src/agent_base/extensions/logqueue.py`（出站）与
  `src/agent_base/entrypoints/logconsumer.py`（消费程序）；部署与运维见
  `docs/deployment.md` §4c。pika 是可选 extra（`[logqueue]`），不进主依赖。
- 注记（2026-12-26，中间件 WP0）：异步任务队列（`TASK_QUEUE_*`，WP3）沿用
  本 ADR 的默认关闭 + 连不上不阻塞启动口径——`TASK_QUEUE_ENABLED=false` 时
  不导入 pika、不连 RabbitMQ，任务全部保留进程内回退；日志外送定位不变。
- 注记（2026-12-26，中间件 WP3 / ADR-017）：RabbitMQ 定位升级为"任务 +
  领域事件总线"，日志外送保留为独立交换机/队列（`agent-base.logs`），与
  任务拓扑（`agent-base.tasks` / `agent-base.events` / `agent-base.dlx`）
  互不混用；连接参数/关闭/声明原语抽到 `extensions/amqp.py` 共用。日志
  消息补 `timestamp` 与 `headers`（`request_id` / `trace_id`）；消费程序
  增加写盘失败上限（默认 5 次后 ack 丢弃并告警）与 `LOG_QUEUE_RETENTION_DAYS`
  保留清理；`/metrics` 增加 `log_queue_ready{queue}`。
- 相关：ADR-007 进程内调度器（否决过"消息队列作为任务系统"——本 ADR 不改变
  该结论）、ADR-012 Redis 共享状态（本 ADR 的"连不上不阻塞启动"与它的
  "启用即承诺"刻意相反）、`extensions/observability.py`（`request_id` 与
  `JsonFormatter`，外送复用其字段）

## 背景

两个问题：

- **问题 A**：每条日志都在产生它的线程里同步写到控制台
  （`observability.py` 的 `StreamHandler`）。高并发下控制台的写入会拖住
  事件循环。
- **问题 B**：日志只落在控制台，不能集中检索，也不能按自己的节奏消化。

目标：服务把每条日志记录（已带 `request_id`）异步送进本机 RabbitMQ；一个
独立的消费程序从队列取日志、确认、写 `logs/agent-base-YYYYMMDD.jsonl` 并在
终端打印。消费程序停掉时日志在队列里积压，重启后继续消化。

硬约束：**默认关闭时与没有这个功能时完全一致**——`LOG_QUEUE_ENABLED`
未设置或为 `false` 时不导入客户端库、不起线程、不挂处理器。

## 决策

1. **定位：只做日志外送，单向、尽力而为、默认关闭、不是任务系统**。
   ADR-007 的进程内调度器不变——队列里只有日志记录，没有任何消费者会
   执行任务，也不承载业务状态。
2. **RabbitMQ 4.x + pika**：镜像 `rabbitmq:4-management`（自带查看消息的
   网页界面），客户端 pika 1.5.2 走 `[logqueue]` 可选 extra。用的是
   `pika.Connection`（`adapters/thread_safe_connection.py`）——自带后台
   IOLoop 线程维持心跳；`BlockingConnection` 在 pika 1.5 的 README 里已标为
   deprecated（2.0 移除）。
3. **上下文断点在入队处**：队列是 ContextVar 的边界，日志入队后就脱离了
   请求的 `request_id`。所以补 ID 与序列化必须在"调用 logger 的那个线程或
   任务"里完成——外送处理器 `LogQueueHandler`（挂在 root logger，名
   `agent_base.logqueue`）的 `emit` 只做三件事：`RequestIdFilter` 补
   `request_id`、序列化成一行 JSON、`put_nowait` 进有界队列。不碰网络和
   磁盘，任何异常都不外抛。
4. **单线程发布 + 凑批 + publisher confirm**：后台守护线程 `log-queue`
   是全服务唯一连接 RabbitMQ 的线程。它按条数（`batch_size`）或等待时长
   （`flush_interval_seconds`）凑批，发布后等每条确认；失败不丢这批数据，
   退避重连（1、2、4… 秒，封顶 `reconnect_max_seconds`）后先发它。空闲期
   周期性确认连接仍然打开（pika 的 IOLoop 自己维持心跳）。
5. **连不上不阻塞启动**（与 ADR-012 的"启用即承诺"相反）：日志是旁路
   数据，不应让它决定服务能否提供服务。启用后连不上 RabbitMQ 时服务照常
   启动，后台线程自动重连，控制台限频告警（每 30 秒最多一条），
   `/health` 里 `log_queue` 为 `error`、整体 `degraded`、HTTP 仍 200。
   **配置类错误仍然启动失败**：未知后端、URL 非法、数值越界、已启用但没装
   pika、生产环境使用占位密码。
6. **消息格式与拓扑**：消息体是一行 JSON——`JsonFormatter` 的字段
   （`ts` / `level` / `logger` / `request_id` / `message`，有异常时加
   `exc_info`）加两个来源字段 `host` / `pid`；`message` 与 `exc_info` 超过
   65536 字符时截断并追加 `…[truncated]`。属性 `delivery_mode=2`、
   `content_type=application/json`、`app_id=agent-base`、`message_id` 为
   `uuid4().hex`。拓扑是持久化的 direct 交换机 `agent-base.logs`
   ——routing key `app`——▶ 持久化队列 `agent-base.logs.app`；发布端与消费端
   声明同一套，谁先启动都能自举。
7. **独立消费程序**：仓库内置命令 `agent-base-log-consumer`。它取一批 →
   追加写 `logs/agent-base-YYYYMMDD.jsonl`（UTF-8，按本地日期）→ 成功后
   确认整批；写盘失败才整批 nack 重投（内容不是合法 JSON 也照常写入并确认
   ——内容问题重投多少次都是错的）。broker 不可达时按 1、2、4… 秒退避
   重连、不退出（`--once N` 是有界运行，出错即退出）。连接参数读与服务
   共用的 `.env`。
8. **控制台日志一行不改**：仍是同步写入。控制台是进程崩溃时最后的排查
   通道。
9. **可观测**：`/health` 的 `components["log_queue"]`（未启用即缺席）；
   `/metrics` 追加四行无 label 计数 `log_queue_published_total`、
   `log_queue_dropped_total`、`log_queue_publish_failures_total`、
   `log_queue_pending`。
10. **凭据不外泄**：`LOG_QUEUE_URL` 与 `LOG_QUEUE_PASSWORD` 是 `SecretStr`
    （`repr` / `model_dump` 打码）；本模块自己的报错与告警只写主机和端口、
    异常类型名，绝不回显 URL 或异常文本。

## 被否方案

- **Kafka**：本地过重——单个开发机为了看日志要起 ZooKeeper/KRaft 与
  broker，运维成本与"本机 RabbitMQ + 一条命令"不在一个量级。
- **NATS**：可行替代，但没有查看消息的网页界面——"确认日志确实到了队列"
  这一步要靠 CLI，排查体验明显差于 RabbitMQ 的管理界面。
- **复用 Redis Streams**：与 SSE 事件镜像争用同一个实例；ADR-012 明确
  Redis 只做治理状态外置、不是队列，把日志流塞进去会让两种负载互相拖累。
- **aio-pika**：要求 Python ≥ 3.11，项目下限是 3.10。
- **把控制台也改成异步**：进程崩溃时丢最后几行——控制台是崩溃后最后的
  排查通道，必须保持同步。
- **队列满时落盘缓冲**：复杂度高（磁盘配额、文件轮转、启动恢复），与
  "尽力而为的旁路"定位不符；队列满就计数丢弃并让指标可见。
- **`pika.BlockingConnection`**：pika 1.5 的 README 标为 deprecated
  （2.0 移除），且需要在业务线程与 IOLoop 之间自己管线程。

## 后果

正面：

- 默认关闭时零开销、零行为变化（不导入 pika、不起线程、不挂处理器）；
  现有测试与部署不需要任何改动。
- 高并发下业务线程只多一次"格式化 + 入队"，网络 I/O 全部在后台线程。
- 日志有了可检索的落点（JSONL）与可观察的缓冲（管理界面的 Ready 数），
  消费程序可以随时停、随时续。
- broker 不可达不影响服务；恢复后积压的日志自动补发。

代价（明示）：

- **送达语义**：服务到进程内队列这一段是**至多一次**——队列满（持续过载）
  或进程被强杀（SIGKILL、OOM）时还在内存里的日志会丢，关停时最多排空
  `drain_timeout_seconds`，超时部分丢弃。之后的链路是**至少一次**：一批
  里部分送达后断线会整批重发，所以 JSONL 里可能出现重复行（按
  `message_id` 或整行去重即可）——重复远比丢失便宜。
- 启用后多一个可选运维组件（RabbitMQ）；连不上时 `/health` 整体
  `degraded`—— readiness 若要求 `status == ok`，需要在队列就位后再放量。
- broker 不可达期间，pika 自身每次连接尝试会往 root logger 打几行 ERROR
  （不受本模块的限频约束）；这些记录同样进外送队列，恢复后一并送达。
- 进程内有界队列（默认 10000 条）只是削峰缓冲，不是可靠性保证；长时间
  过载要在采集侧扩容或调大 `queue_size`。
