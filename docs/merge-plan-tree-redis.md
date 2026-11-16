# 合并规划:feat/redis-shared-state + feat/conversation-tree → feat/java-rewrite

- 状态:执行中(规划即本文档,规划后直接开发)
- 日期:2026-11-17
- 执行者:闲时任务(自动),最小风险路径授权

## 1. 事实调查结论

### 1.1 分支拓扑(关键前提)

两个功能分支是**叠层关系**,不是并列关系:

```
38b3364 (merge-base,三支共同祖先)
   ├─ feat/java-rewrite:244 commits(Java 重写主体 + Python 侧等价修复)
   ├─ feat/redis-shared-state:a941cef(1 commit,0.4.0,ADR-012 + 0.4 批次 ADR-004~011)
   └─ feat/conversation-tree:0850527(a941cef 之上再叠 3 commits:34c56a9 → d0a9616 → 0850527,0.5.0,ADR-013)
```

`feat/redis-shared-state` 是 `feat/conversation-tree` 的直接祖先——**先合并 redis,
再合并 tree 时 git 自动只重放 tree 独有的 3 个提交**,冲突面最小。这一拓扑关系
决定了合并顺序没有第二种选择(先 tree 会把 redis 的全部改动裹进一次合并,冲突
混在一起无法分步归因)。

### 1.2 改动范围

| 分支 | 相对基线 | 内容 |
| --- | --- | --- |
| feat/redis-shared-state | 82 文件,+12911/−281 | 0.4.0 批次:ADR-012 Redis 治理状态外置(redissvc/成本计数器/nonce/捕获锁/快照缓存/夜间批锁/SSE 镜像),ADR-004~011(记忆精排、工具审批门、验证回路、进程内调度器、工具弹性、工具向量路由、fewshot 评估)+ 对应 tests/scripts |
| feat/conversation-tree(独有) | 相对 redis 分支再 +29 文件 | 0.5.0 ADR-013:storage/tree.py(message_nodes/tree_pointers/node_summaries)、alembic 0010 + memory 包 0002、routes/tree.py、invoke 树钩子(parent_node_id/regenerate/回写锚点)、scripts/dev/e2e_tree_check.py、tests |
| feat/java-rewrite | 324 文件,+61295/−74 | java/ 全部重写 + Python 侧等价修复(19 个 Python 文件:两段式刷盘、invoke 原子认领、BUCKETS 扩展、config 扫描器规避等) |

### 1.3 重叠文件(双方都改过,合并冲突候选,共 21 个)

```
.env.example  .github/workflows/ci.yml  .gitignore  CHANGELOG.md  README.md
docker-compose.yml  docs/deployment.md  pyproject.toml
src/agent_base/core/config.py
src/agent_base/core/storage/{memory_backend,protocol,sql_base}.py
src/agent_base/entrypoints/server/__init__.py
src/agent_base/entrypoints/server/routes/agents.py
src/agent_base/extensions/{costmeter,metrics}.py
tests/test_{config,costmeter,memory,memory_embeddings,memory_store,search}.py
```

## 2. 合并顺序与理由

1. **先 merge feat/redis-shared-state** —— 它是 tree 的祖先;单独成一个 merge commit,
   冲突归因清晰(全部是 0.4.0 批次与基线修复的冲突)。
2. **再 merge feat/conversation-tree** —— 此时 redis 部分已是己方历史,git 只重放
   tree 独有的 3 个提交,冲突面收窄到 tree 真正的新增(树存储/路由/钩子)。

理由:拓扑唯一可行方向(§1.1);两步提交便于逐 ADR 审阅与回滚;与版本节奏
(0.4.0 → 0.5.0)一致。

## 3. 预期冲突点与处理策略

### 3.1 互补型(双方各加各的,取并集)

| 文件 | 基线侧改动 | 功能侧改动 | 策略 |
| --- | --- | --- | --- |
| config.py | 一行:扫描器规避(键值同形字面量拆拼) | + RedisSettings 节 | 双方全保留 |
| storage/protocol.py、sql_base.py、memory_backend.py | + claim_thread_index 原子认领协议与实现(86d987f) | + 树节点协议方法与 SQL 实现(ADR-013) | 协议方法并集,两套实现共存 |
| metrics.py | BUCKETS 扩展(#265)+ flush 失败计数 | redis 侧 metrics 增项 | 并集,渲染口径以基线 BUCKETS 为准 |
| .env.example / docker-compose / README / CHANGELOG / docs/deployment.md / .gitignore / pyproject.toml | 各自新增块 | 各自新增块 | 逐块并集;pyproject 版本取 0.5.0(最高),redis>=5.0 主依赖照收 |
| tests/test_*.py(6 个) | 各自扩展用例 | 各自扩展用例 | 并集;同名用例语义不同时改名单独保留 |

### 3.2 同目的不同实现型(语义冲突,择优 + 接线)

| 文件 | 冲突本质 | 策略 |
| --- | --- | --- |
| routes/agents.py | **invoke 属主校验两边都做了**:基线 86d987f 用原子认领(claim_thread_index,预检+认领双保险);tree 分支 0850527 也加了"存在即校验" | **取基线的原子认领**(更晚、更强:并发改属主由权威行兜底),tree 的树钩子(parent 解析/回写锚点/capture hook 扩参)叠加其上;tree 自带的简易预检删除 |
| costmeter.py + server/__init__.py | **刷盘循环两边都重写过**:基线 726d4ae 两段式刷盘(快照→写库→成功才移除,失败保队重试);redis 分支加 RedisCostCounters(INCRBYFLOAT 共享累计) | **两者叠加**:两段式刷盘机制管 SQL 账本写路径(丢账修复不能回退),Redis 计数器路径按 ADR-012 装配注入;flush 失败计数照留 |
| server/__init__.py lifespan | 基线加 _flush_cost_ledger_once;redis 加 RedisService.create + /health components.redis + SSE pub/sub | 并集接线,两处装配都进 lifespan |
| ci.yml | 双方各自加 job | 并集;Java 作业照留,redis 服务容器(若功能侧 CI 有)按需保留 |

### 3.3 集成面(会话树 × redis 共享状态)

ADR-013 明确:**树数据在 SQL,树写锁在 Redis**(`lock:tree:{thread_id}`,RedisService
分布式锁,缺席退化进程内锁)。即 tree 分支在代码上已依赖 redis 分支的
`extensions/redissvc.py`——合并后该依赖自然闭合,无需额外改造;合并后需验证的
是退化路径(Redis 缺席时进程内锁)在测试套件中仍绿(conftest 默认 REDIS_ENABLED=false)。

### 3.4 Java 侧集成债(记录,不在本次实施)

Java 重写(0.3.0)尚无 redis/tree 的 Java 对应物;合并后 Python 侧(0.5.0)领先
Java 侧两个特性批次。按最小风险路径,本次**不改 java/ 任何文件**(合并后
`git diff 40cef0b HEAD -- java/` 必须为空,作为回归门);Java 侧对等移植列为后续
工作(依赖:Jedis/Lettuce 治理状态 + message_nodes 三表 + 树路由,工作量独立估算)。

## 4. 工作区未提交修改的处理

feat/java-rewrite 工作区有 8 个 Java 文件的未提交修改(GUI 验收三轮 R3-D1/D2/D5:
pending_approval marker 补来源图名、默认工具名单纳入 web_search 等)。

处理:**先验证后提交,不丢弃**。以 JDK 21 跑 `mvn -s mvn-settings.xml test`,
绿则作为独立 commit 提交(信息如实标注来源与内容);合并必须从干净树开始。

## 5. 测试与回归策略

| 层 | 命令 | 通过标准 |
| --- | --- | --- |
| Java 全量 | `cd java && JAVA_HOME=<jdk-21> mvn -s mvn-settings.xml test` | BUILD SUCCESS,用例数与基线一致(merge 不碰 java/) |
| Python 全量 | `.venv/Scripts/python.exe -m pytest tests/ -q`(conftest 默认关 Redis) | 全绿;新增 test_message_tree/test_tree_persistence/test_tool_*/test_verification 等随合并进入 |
| Java 未被触碰 | `git diff <merge前> <merge后> -- java/` | 必须为空 |
| 冲突解决后定点 | test_config/test_costmeter/test_memory*/test_search(重叠文件对应) | 全绿(两套改动并集的回归锁) |

alembic 0010/0002 迁移无法在本机对真实 MySQL 执行,由测试套件的 sqlite 路径
覆盖表结构;如实记录该边界。

## 6. 提交计划

1. WIP 提交:工作区 GUI 验收三轮修复(§4)
2. docs: 本规划文档
3. merge commit:feat/redis-shared-state(冲突解决见 §3)
4. merge commit:feat/conversation-tree(冲突解决见 §3)
5. 收尾:CHANGELOG/版本对齐(若冲突解决产生额外集成改动,单独 commit)

每步之后跑对应测试门(§5),红不出手。
