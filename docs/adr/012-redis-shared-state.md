# ADR-012：Redis 承载治理状态外置（多 worker 共享层）

- 状态：已采纳（0.4.x）
- 日期：2026-11-02
- 注记：成本计数器（原决策 4）已随成本治理模块整体下线而移除（见
  CHANGELOG Unreleased 的 Removed 节），本 ADR 其余内容不变。
- 注记（2026-12-26，性能优化 B4）：决策 6 的 SSE 镜像发布不再在事件路径上
  内联等待 `PUBLISH`——每流一个有界镜像队列 + 单消费者协程按事件发出顺序
  逐条发布（队列满丢弃并计数、发布异常只记 warning，主流不被 Redis 往返
  阻塞）；Pub/Sub at-most-once / best-effort 语义不变。
- 注记（2026-12-26，中间件 WP0）：新增的 Redis 协调能力（限流 `RATE_LIMIT_*`）
  遵守默认关闭纪律——`RATE_LIMIT_ENABLED=false` 时不挂中间件、不产生 Redis
  往返；开启即纳入测试矩阵与部署文档（见 `CONTRIBUTING.md`）。
- 相关：ADR-007 进程内调度器（否决过消息队列——本 ADR 回应其边界）、
  `docs/deployment.md` §4（单进程口径表与部署要点，本 ADR 兑现其中
  nonce 防重放与 SSE 镜像两项）、ADR-004 记忆精排（memory 包依赖收敛的
  先例）、`extensions/redissvc.py`（服务封装）

## 背景

`docs/deployment.md` §4 的结论：**同一个数据库可以挂多个进程，但"治理状态"
不跨进程共享**。具体四处进程内状态在多 worker 部署下语义破损：

| 状态 | 位置 | 多 worker 下的破损 |
| --- | --- | --- |
| nonce 防重放 | `entrypoints/server/auth.py` 进程内 LRU | 重放打到另一个 worker 即漏过（docstring 自己承认） |
| 记忆捕获锁 | memory 包 `CaptureLockRegistry` | 同用户并发捕获跨进程互不可见，重复 ADD 竞态回归 |
| 注入快照缓存 | memory 包 `ContextSnapshotCache` | 各进程各自冻结，同线程注入段跨 worker 不一致 |
| 夜间捕获批 | `extensions/scheduler.py` | 多实例同时 force 跑全量批，重复消耗 LLM |

在实现外置之前，生产建议是 `--workers 1`——单进程教义是**能力上限**而不是
设计目标。SSE 多 worker 广播（P2 第 4 项）也在同一清单上。

## 决策

1. **定位：Redis 只做"治理状态外置 + Pub/Sub 镜像"，不是任务系统**。
   ADR-007 否决的是 Celery/消息队列（部署形态升级为 broker+worker，与基座
   定位冲突）；本 ADR 不引入任何 worker/消费组/重排队列——Redis 是**状态
   的共享地**，不是执行器。对话与记忆的持久化后端仍是 mysql/memory
   （`KNOWN_CHECKPOINTER_BACKENDS` 不变，`test_config.py` 对 `redis`
   后端的拒绝立场不变）。
2. **主依赖 + 默认开启 + 启用即承诺**：`redis>=5.0` 进主依赖
   （`pyproject.toml`，自带 asyncio 客户端与类型标注）；`REDIS_ENABLED`
   默认 `true`，连接/握手失败即启动失败（`RedisService.create` 抛
   `RedisServiceError`）——治理状态"假共享"（以为共享了实际各算各的）比
   不可用更危险，不静默降级。单机无 Redis 的部署显式设
   `REDIS_ENABLED=false`，全部能力回退进程内实现（0.3 行为）。核心测试
   套件经 `tests/conftest.py` 默认关闭，零 Redis 依赖。
3. **配置节与封装**（`core/config.py` `RedisSettings` + `extensions/redissvc.py`
   `RedisService`）：`REDIS_URL`（redis/rediss/unix）/`REDIS_PASSWORD`/
   超时/池上限/**键前缀**（`REDIS_KEY_PREFIX`，默认 `agent_base:`——多应用
   共享实例的命名空间隔离）。全部键与频道自动拼前缀；消费方只依赖
   `RedisService` 原语面（get/set_ex/set_nx/delete_prefix/publish/
   pubsub_messages/acquire_lock/release_lock），不触碰 redis 客户端
   ——测试用手写 fake（`tests/fakes.py::FakeRedisService`），memory 包也不
   import redis。分布式锁：`SET NX PX` + 持有者 token + Lua compare-and-del
   释放（不误删他人的锁），TTL 兜底持有者崩溃。
4. **nonce 防重放**：`AuthBackend.authenticate` 协议改 **async**（0.4 唯一
   破坏性契约变更，自家 0.x 契约，机械迁移）；`HmacHeaderAuth` 在 Redis
   在场时以 `SET nonce:{user_id}:{nonce} NX EX 2×窗口` 判重（deployment.md
   §4 预言的形态），键含 user_id——签名本身绑定 user_id，按用户分键不影响
   防重放语义，还避免跨用户误伤。Redis 故障回退进程内 LRU。
5. **记忆域共享**（memory 包 0.2，entry point 契约扩展为
   `build(*, settings, llm, fast_llm, redis=None)`，`build_memory_plugin`
   经 `inspect.signature` 判断后透传——0.1 老插件不破坏）：
   - `CaptureLocks` 协议 + `RedisCaptureLocks`：抢锁等待超时产出
     `acquired=False`，编排层**跳过本轮**——捕获每轮读线程全量消息，跳过的
     一轮由下一轮补上；重复 ADD 竞态与死等二选一，选前者；
   - `SnapshotCache` 协议 + `RedisSnapshotCache`：键
     `snap:{thread_id}/{user_id}/{agent_id}`（线程在前，`purge_thread` 按前缀
     清理），TTL 限界；get/put 故障降级为未命中/放弃写回——缓存层绝不破坏
     注入路径；
   - 夜间批全局锁 `lock:nightly_capture`：不等待，抢不到即让位
     （`reason=locked`）。
6. **SSE 事件镜像**：`_produce` 每个契约事件进本地队列（主链路、唯一事实
   源）后 best-effort `PUBLISH sse:{thread_id}`；新增只读观察端点
   `GET /v1/agents/{module}/threads/{id}/events`（属主校验同线程历史端点），
   未启用 Redis 时 503。**Pub/Sub 是 at-most-once**：订阅建立前与 Redis 抖动
   期间的事件不补发——镜像缺席不影响正确性，主对话流仍是请求内闭环，
   不拿镜像赌主链路。
7. **可观测与部署**：`/health` 新增 `components["redis"]`（未启用即缺席，
   与 memory 组件同口径；ping 失败 → degraded）；docker-compose 增 `redis:7.4`
   服务（healthcheck + AOF + 命名卷），app 容器覆盖 `REDIS_URL`；CI 的
   `test` job 挂 redis 服务容器，integration 标记的真连测试仿 MySQL 模式
   （importorskip + 探活跳过 + 每次运行唯一键前缀）。

8. **WP1 补全（限流 / 幂等 / 缓存下沉 / 分级降级 / 指标）**：
   - **键命名规范**：`core/redis_keys.py` 集中定义全部逻辑键（nonce /
     run_lock / tree_lock / capture_lock / scheduler_lock / snapshot /
     sse_channel / embedding / embedding_lock / rate_limit / idempotency），
     调用方不再散落硬编码前缀；`RedisService` 仍统一拼接 `REDIS_KEY_PREFIX`。
   - **同线程运行互斥**：`lock:run:{thread_id}`（`SET NX PX` + token + Lua
     安全释放 + TTL/3 续租）；Redis 缺席或故障回退进程内锁。
   - **限流**（`RATE_LIMIT_*`，默认关闭）：按 `user_id` + 归一化路径做令牌桶
     （Redis Lua 原子；Redis 缺席/故障按 `RATE_LIMIT_FAIL_OPEN` 回退进程内或
     放行）；超限 429 + `Retry-After`。
   - **幂等键**（`IDEMPOTENCY_*`，默认关闭）：受保护路径的写请求带
     `Idempotency-Key` 时 `SET NX EX` 占位；重复键返回 409（处理中/已完成），
     完成后写结果指针，5xx/异常释放占位允许重试；Redis 故障 fail-open。
   - **缓存下沉**：`CachedEmbedding` 增加 Redis 二级缓存（`emb:{model}:{sha256}`，
     TTL 3600s ±10% 抖动，回源重建锁 `lock:emb:{sha256}` 防击穿）；快照缓存
     同样加 TTL 抖动与命中/未命中/错误计数；Redis 故障回退本地 LRU。
   - **分级降级口径**（故障注入测试覆盖）：

     | 操作 | Redis 故障时 | 方向 |
     | --- | --- | --- |
     | nonce 防重放 | 回退进程内 LRU | fail-open（最多少拦一次跨 worker 重放） |
     | 注入快照 / embedding 缓存 | 按未命中处理、放弃写回 | fail-open（下轮重建） |
     | run lock / tree lock / capture lock | 回退进程内锁（单进程仍串行） | 明确回退 |
     | 限流 | `RATE_LIMIT_FAIL_OPEN=true` 放行/进程内；`false` 拒绝 | 可配置 |
     | 幂等键 | 放行请求（不占位） | fail-open |
     | SSE 镜像 | 丢弃并计数（at-most-once） | fail-open |

   - **指标**：`cache_hits_total{cache}` / `cache_misses_total{cache}` /
     `cache_errors_total{cache}`、`redis_commands_total{cmd,status}` /
     `redis_command_duration_seconds{cmd}`、`lock_wait_seconds{lock}` /
     `lock_hold_seconds{lock}` / `lock_timeouts_total{lock}`、
     `auth_nonce_replay_total` / `auth_nonce_redis_fallback_total` /
     `sse_mirror_dropped_total` / `rate_limit_rejected_total` /
     `idempotency_conflicts_total`；label 全部为封闭枚举。
   - **运维**：Redis `maxmemory-policy` 用 `noeviction`（`volatile-lru` 会淘汰
     带 TTL 的锁/nonce）；生产建议 ACL 限制键前缀与命令；定期
     `redis-cli --bigkeys --hotkeys` 巡检（见 `docs/deployment.md` §4b）。

## 被否方案

- **Celery / 消息队列 / 任务系统**：ADR-007 已否决（部署形态升级与基座定位
  冲突）；本 ADR 的 Redis 用法不含任何 worker/队列语义。
- **Redis 作 checkpointer / 记忆存储后端**：对话与记忆数据有强一致与查询
  需求，SQL 后端不可替代；`KNOWN_CHECKPOINTER_BACKENDS` 维持三后端不变。
- **连不上静默降级（启用了却回退进程内）**：多 worker 部署会以为防重放
  是共享的而实际各算各的——"假共享"比不可用更危险。正确姿势是
  fail-fast，让运维看到。
- **SSE 主链路走 Redis 队列（Stream/List）**：把主链路的正确性押在 Redis
  可用性与 at-least-once 语义上；本地队列 + 镜像双写让镜像纯增益、零回归。
- **Valkey / KeyDB**：协议兼容但生态（客户端验证、运维工具、文档）劣于
  Redis 官方线；不引入第二选择。

## 后果

正面：

- `--workers N` 从"不建议"变为"开箱可用"：nonce 重放跨 worker 被拒、
  同用户记忆捕获跨进程串行、注入快照跨进程一致、夜间批多实例只跑一份；
- 单进程路径完整保留（`REDIS_ENABLED=false` 行为与 0.3 逐字节一致），核心
  测试套件与 85% 覆盖率门零 Redis 依赖；
- 观察端点给了多实例部署下"从任一实例看正在发生的对话"的能力（前端重挂、
  运维旁路观察）；
- 键前缀隔离让共享实例/多应用共存成为一等公民。

代价（明示）：

- 新增一个必选运维组件：默认开启意味着裸机部署要么起 Redis 要么显式关闭
  （README/env 注释已明示；docker compose 已内置）；
- `AuthBackend.authenticate` 协议变 async——自定义后端实现需要机械迁移
  （`async def` + 调用方 `await`）；
- SSE 镜像是 at-most-once：Redis 抖动期间的事件对观察者丢失（主链路不受
  影响）；观察端点长连接数受 Redis 订阅连接池上限约束；
- 每个事件多一次 `PUBLISH` 往返（socket_timeout 兜底，慢 Redis 不拖垮主链路
  ——发布 best-effort，失败仅告警）。
