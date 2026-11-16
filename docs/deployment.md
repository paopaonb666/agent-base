# 部署指南

本文覆盖 agent-base 的三种部署形态、环境变量最小集、健康与指标口径、
数据库迁移、身份安全，以及容器用法。**多 worker 共享层**（Redis，ADR-012）
自 0.4 起默认开启：成本预算计数、nonce 防重放、记忆捕获锁与注入快照跨
进程共享；未启用 Redis 时全部回退进程内实现（单进程口径，见下文口径表）。

## 1. 三种部署形态

| 形态 | 入口 | 适用场景 | 状态存储 | 身份 |
| --- | --- | --- | --- | --- |
| CLI 单机 | `python -m agent_base` | 本机自用、脚本化、快速验证 | `memory` 或 `sqlite` | 无（单用户） |
| HTTP 单进程 | `uvicorn agent_base.entrypoints.server:app` | 配合 agent-base-ui / 自建前端，单机多用户 | `sqlite`（默认）或 `mysql`；Redis（治理状态，默认开） | `HmacHeaderAuth`（`X-User-Id` + `X-User-Sig`） |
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

默认 `CHECKPOINTER_BACKEND=sqlite`（`./agent_base_state.db`），开箱即用；
需要多实例共享状态时切 `mysql`。TLS 由前置反向代理终止，应用不内置证书管理。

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
| `CHECKPOINTER_BACKEND` | 是 | `sqlite`（默认）/ `memory` / `mysql` |
| `CHECKPOINTER_SQLITE_PATH` | sqlite 时 | 落盘路径；容器内建议放命名卷（如 `/app/data/agent_base_state.db`） |
| `CHECKPOINTER_MYSQL_*` | mysql 时 | host / port / user / password / database；要求 MySQL ≥ 8.0.19 |
| `MEMORY_ENABLED` | 否 | 默认 `true`；为 `true` 时必须装好 `agent-base-memory`，缺包即启动失败；设 `false` 则不发现、不导入 |
| `MEMORY_AUTH_SECRET` | production 且记忆开启时 | 缺失即拒绝启动；用于 `X-User-Sig` HMAC |
| `REDIS_ENABLED` / `REDIS_URL` | 否 | 治理状态共享层（ADR-012），默认开启；连不上即拒绝启动（启用即承诺）。本地裸跑没有 Redis 时设 `REDIS_ENABLED=false` 回退单进程口径 |
| `CORS_ORIGINS` | 否 | 允许的前端来源，默认 `http://localhost:3000`；禁止 `*` |
| `COST_ENABLED` / `COST_DAILY_CNY` / `COST_MONTHLY_CNY` | 否 | 成本计量与预算熔断，默认关闭 |
| `LOG_JSON` | 否 | 生产建议 `true`，输出结构化 JSON 日志 |

> 记忆后端跟随 `CHECKPOINTER_BACKEND`：选 `mysql` 时记忆、工具审计、
> 上传文件、计划快照与成本账本都落同一个 MySQL；选 `sqlite` 时共用同一
> sqlite 文件；选 `memory` 时全部不持久化。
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
| `cost` | `ok` / `warn` / `blocked` | 仅 `COST_ENABLED=true` 时出现；warn/blocked 都算 degraded |

容器 `HEALTHCHECK` 只验证 HTTP 可应答（存活探针）。**就绪探针**应解析
响应体并判断 `status == "ok"`——数据库断连时服务仍应被摘流，而不是继续接请求。

### `GET /metrics`

Prometheus 文本格式，主要指标：

- `http_requests_total{method,route,status}` / `http_request_duration_seconds`（route 用模板，避免基数爆炸）
- `tool_calls_total{tool,outcome}`、`memory_operations_total{op,outcome}`
- `llm_tokens_total{model,profile,kind}`、`llm_cost_cny_total`

指标是**进程内聚合**：多 worker 时需在采集侧按 instance 聚合，不能假设单点数值。

## 4. 单进程口径表（REDIS_ENABLED=false 时）

| 能力 | 作用域 | 进程重启 | 多 worker / 多副本 |
| --- | --- | --- | --- |
| 成本计量与账本 | 每个进程一份 meter + 账本 | sqlite/mysql 从 `cost_usage` 恢复；`memory` 后端清零（只会少记，不会误熔断） | 各进程独立累计，预算门各自判定；需采集侧汇总 |
| 预算熔断 | 进程内聚合值 | 账本恢复后重建 | 不跨 worker 共享，可能短暂超支 |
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
| 预算门累计 | `cost:day:{日期}` / `cost:month:{年月}` 计数器（`INCRBYFLOAT` + TTL） | 门检查读**全部 worker 总和**；累计延迟 ≤ 一个 flush 周期（5s）；Redis 读失败回退进程内值（只会少记不误熔断） |
| nonce 防重放 | `nonce:{user_id}:{nonce}`（`SET NX EX 2×窗口`） | 跨 worker 重放被拒；Redis 故障回退进程内 LRU |
| 记忆捕获锁 | `lock:capture:{user_id}`（`SET NX PX` + token + Lua 安全释放） | 同用户捕获跨进程串行；等待超时跳过本轮（下一轮补上），不死等 |
| 注入快照缓存 | `snap:{thread_id}/{user_id}/{agent_id}`（TTL 限界） | 冻结注入段跨 worker 逐字节一致 |
| 夜间捕获批 | `lock:nightly_capture` 全局锁 | 多实例只跑一份，其余让位（`reason=locked`） |
| SSE 事件镜像 | Pub/Sub 频道 `sse:{thread_id}` | invoke/resume 的事件 best-effort 双写；只读观察端点 `GET /v1/agents/{module}/threads/{id}/events` 跨实例订阅（at-most-once，主链路不受影响） |

启用即承诺：连接失败即拒绝启动（不静默降级成"假共享"）。键统一拼
`REDIS_KEY_PREFIX`（默认 `agent_base:`），多应用可共享同一实例。
`/health` 出现 `components["redis"]`。共享层就位后 `--workers N`
开箱可用（对话状态本就在共享 checkpointer 里，缺的只是治理状态——
现在补齐了）。

部署要点：

1. **成本预算**已接 Redis 计数器（上表第 1 行）；`CostMeter` 调用点与
   SQL 明细账本（`cost_usage`）不变——计数器只承载预算门的共享判定值。
2. **nonce 防重放**已内置 Redis 方案；`AuthBackend` 契约自 0.4 起为
   async（自定义后端需 `async def authenticate`）。
3. **metrics 聚合**维持 Prometheus 按 `instance` 抓取的既定方案，不塞进应用。
4. **SSE**：多 worker 下 invoke/resume 本就是请求内闭环（状态在共享
   checkpointer 里，落在哪个 worker 就在那个 worker 流），镜像与观察端点
   解决的是"跨实例旁路观察/前端重挂"，不是主链路扇出。

## 5. 数据库迁移（MySQL）

表结构由 Alembic 版本化管理，**两条独立的链**：

| 链 | 拥有者 | 版本表 | 覆盖的表 |
| --- | --- | --- | --- |
| 基座链 | `agent-base` | `alembic_version` | checkpointer、工具审计、上传文件、线程索引、计划快照、成本账本 |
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

### 数据库最小权限（MySQL）

工具审计与成本账本是**只追加**表：两侧实现（Python 与 Java 重构版）对它们
只发 `INSERT` 与 `SELECT`，从不 `UPDATE`/`DELETE`——表名与 DDL 逐条一致
（`tool_call_records`，见 `src/agent_base/extensions/toollog.py` 与
`java/.../extensions/toollog/ToolCallLoggers.java` 的 MySQL DDL；
`cost_usage`，见 `extensions/costmeter.py` 与
`java/.../extensions/costmeter/CostLedgers.java`）。这类"事后不可篡改"的
语义适合下沉到 DB 层强制：给应用账号收紧这两张表的写权限，即使应用被攻破
或出现 bug，审计与账本记录也无法被改写或抹除。

```sql
-- <库>/<账号> 按实际部署替换（docker-compose 默认 agent_base/agent）。
-- 只收这两张 append-only 表：checkpointer、记忆等表需要正常 UPDATE/DELETE，
-- 不要对整个库执行。
REVOKE UPDATE, DELETE ON agent_base.tool_call_records FROM 'agent'@'%';
REVOKE UPDATE, DELETE ON agent_base.cost_usage          FROM 'agent'@'%';
```

应用账号保留 `INSERT`/`SELECT`：审计查询端点（`GET …/tool-calls`）与预算
熔断的 `SUM()` 读路径不受影响；`BufferedCostLedger` 的失败重放也是纯
`INSERT`。迁移/建表（alembic 两条链）需要 DDL 权限，应由部署方账号执行，
与日常运行的应用账号分离。

> 曾考虑的 hash-chain 式审计链（旧 #86）被裁决拒绝：其威胁模型在单机/内网
> 自用部署下不成立，而 DB 层 `REVOKE` 以低得多的复杂度给出更强的保证
>（防改写靠数据库权限，不靠应用代码自觉）。

### 其它边界

- 上传文件按 magic bytes 校验图片、文档解析有输入/输出上限；
- 工具执行有超时与全量审计；`python_repl` 默认关闭（exec 级能力）；
- 日志中的 key/secret 不进明文；`/metrics` 不暴露身份；
- nonce 缓存是单进程口径，多 worker 必须由网关兜底（见口径表）。

## 7. 容器用法

### 构建与运行

```bash
docker build -t agent-base:latest .
docker run --rm -p 8000:8000 --env-file .env \
  -e CHECKPOINTER_SQLITE_PATH=/app/data/agent_base_state.db \
  -v agent_base_data:/app/data \
  agent-base:latest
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

- `mysql` 服务：`mysql:8.0`、utf8mb4、健康检查、命名卷 `mysql_data`；
- `app` 服务：`depends_on` 等 MySQL 健康后启动，先迁移再起服务；
- `app_data` 卷保留 sqlite 回退路径与临时文件；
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
