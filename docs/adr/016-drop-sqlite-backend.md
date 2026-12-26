# ADR-016：移除 SQLite 存储后端，MySQL 成为唯一持久化后端

- 状态：已采纳（0.5.x）
- 日期：2026-12-26
- 注记：无
- 相关：ADR-001（LangGraph 运行时——sqlite 后端是当时的默认）、
  ADR-012（Redis 只承载治理状态，不承载持久化）、
  `docs/deployment.md`（部署矩阵与迁移说明）、`experiments/api_bench/`
  （性能基线随本 ADR 切换为 MySQL 场景）

## 背景

仓库的五个持久化组件（checkpointer、core store、filestore、toollog、
记忆存储）在 0.3–0.5 间各自长出了完整的三套后端（memory / sqlite /
mysql）。三套并存的成本在后期显著：

- **维护面**：每张表、每条查询、每个迁移都要在两种 SQL 方言上保持等价；
  `sql_base.py` 的占位符与 `INSERT OR` 翻译层只为兼容 sqlite 而存在。
- **质量盲区**：CI 的 MySQL 服务容器只覆盖 integration 标记的测试，
  而 sqlite 是本地默认——大量"跨后端一致"的断言实际只在 sqlite 上执行。
  2026-12-25 的 MySQL 基线测量（`experiments/api_bench/results-mysql-base.md`）
  当场抓出两处只在 MySQL 上暴露的预存缺陷（运行时 DDL 的
  `TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP` 精度不匹配、保留字
  `cursor` 未加引号），以及 `NOT LIKE 'profile:%'` 在 aiomysql 下的
  字面 `%` 转义问题——三处都是"从未被真 MySQL 执行过"的代码路径。
  执行阶段又定位两处同类缺陷：MySQL UPDATE 默认回报改动行数（同值再写
  被当成不存在，补 `CLIENT.FOUND_ROWS`）、MySQL 后端 `_from_sql_ts` 缺
  pre-1970 的 `OSError` 兜底（账本 R4-6 在 sqlite 路径修复过、MySQL 路径复发）。
- **定位**：MySQL 8.0 已是容器部署的既然后端（compose 与 CI 均为
  mysql:8.0）；sqlite 场景（零依赖单机持久化）与 memory 后端定位重叠，
  且本机开发库已迁往 MySQL。

## 决策

1. **彻底删除 sqlite 后端**：代码、依赖（`langgraph-checkpoint-sqlite`、
   `aiosqlite`）、测试用例全删。不做"保留作可选后端"——那会维持双方言
   的全部维护成本，而这是本决策要消除的。
2. **默认后端 `CHECKPOINTER_BACKEND=mysql`**；`memory` 保留（测试与
   零依赖部署形态，重启即丢语义明确）。`.env` 残留
   `CHECKPOINTER_BACKEND=sqlite` 时启动失败，报错带迁移指引。
3. **现有 SQLite 库不做数据迁移**：这是"停止支持 SQLite"，不是"把数据
   搬过去"。langgraph 官方 checkpoint 表在两种后端结构一致，理论上可写
   逐行搬运脚本，但 BLOB 与时间列的类型映射需要验证——作为独立任务，
   不在本决策范围内（`docs/deployment.md` 有说明）。
4. **运行时 MySQL DDL 提升为受测路径**：`tests/test_storage_mysql_ddl.py`
   的静态锁（DDL 精度/保留字）与集成锁（真库自举 + 三仓储全量往返）
   兜住"运行时自举与 alembic 迁移漂移"的风险——此前两套建表路径没有
   任何等价性验证。

## 被否方案

- **保留 sqlite 作可选后端**：维护成本不降；每次 DDL 变更仍要验证两种
  方言。收益只剩"单机零依赖持久化"，而该场景由 memory 后端（语义：
  进程内）覆盖测试，真实单机持久化用户走 MySQL（本机安装或容器均可）。
- **只切默认、暂不删代码**：死代码会继续腐烂（如 `NOT LIKE` 的
  方言差异直到 MySQL 基线才暴露）；"能删"的窗口随每个新特性关闭。

## 后果

- **Breaking**：`CHECKPOINTER_BACKEND=sqlite` 与
  `CHECKPOINTER_SQLITE_PATH` 不再合法；两个依赖移除；既有 SQLite 数据
  文件（如 `agent_base_state.db`）成为孤儿文件（不自动删除，需手工清理）。
- 测试矩阵：持久化语义测试标 `@pytest.mark.integration` 连真 MySQL
  （缺库自动跳过）；本地跑全量门需要 MySQL 在跑（写进 CONTRIBUTING），
  覆盖率门 `--cov-fail-under=85` 在跳过大量测试时会失守。
- 性能基线切换：`experiments/api_bench` 的结果文件以
  `<!-- mysql=8.0.46 schema=alembic -->` 元数据标注场景，SQLite 时代的
  历史数字（`results-base.md`、`results-optimized*.md`）仅作参考，
  不可与 MySQL 数字直接比较。
