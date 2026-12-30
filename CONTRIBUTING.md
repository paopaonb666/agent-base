# 贡献指南

> **本仓库已冻结为对照实现**：不再新增功能，仅接受安全修复与阻断性缺陷修复；功能 PR 不接受。
> 规范源见 `paopaonb666/agent-base-java`，口径见 [`docs/frozen-policy.md`](docs/frozen-policy.md)。

感谢你愿意改进 agent-base。本仓库的定位是"编排之上的治理基座"：契约、安全与
可观测性优先于功能数量。提交前请确认改动符合定位，并跑通下面四道门。

## 环境

- Python ≥ 3.11（开发与 CI 主版本为 3.12）
- 可选：Docker（仅验证容器构建时需要）
- MySQL ≥ 8.0.19（本地跑全量测试必需：大量持久化测试已标 integration，
  连不上时它们跳过、覆盖率门会失守；ADR-016 起 sqlite 后端已移除）

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,doc,search,mcp]"
cp .env.example .env                 # 跑需要 LLM 的示例时填 LLM_API_KEY
```

## 四道质量门（本地必须与 CI 一致）

```bash
ruff check src tests examples
ruff format --check src tests examples
mypy
pytest
pip-audit --skip-editable
```

- `pytest` 默认跑核心集（排除 `integration` 标记），分支覆盖率门槛 85%；
- MySQL 集成测试带 `@pytest.mark.integration`，连接参数经
  `MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD` 传入，
  连接不可用时自动 skip；
- 容器改动请额外跑 `docker compose config --quiet`（先 `cp .env.example .env`）。

## CI 流程（推送后如何拿到结果）

`.github/workflows/ci.yml` 在 push 到 `main` 与 pull_request 时触发，7 个 job：
`lint`（ruff，3.12 单版本）、`typecheck`（mypy strict，3.12 单版本）、
`test`（3.12 + MySQL/Redis/RabbitMQ 服务容器，全量含 integration）、
`test-core`（ubuntu 3.11/3.13 + windows 3.13，核心集）、`audit`（pip-audit）、
`memory-package`（构建记忆包 wheel 并校验 entry points）、`docker`（构建镜像）。
每个 job 都设了 `timeout-minutes`（10–20 分钟），卡住会失败而不是挂到默认的 6 小时；
`test-core` 矩阵 `fail-fast: false`，一次运行能看到全部平台/版本的结果。

推送后**不要等唤醒事件**：CI 结果事件只对线程拥有的 PR 生效，直接 push 到
`main` 不会唤醒线程。用 `gh` 同步拿结果（通常 1–2 分钟）：

```bash
gh run list --branch main --limit 1          # 找到本次 push 的 run id
gh run watch <run-id> --exit-status          # 阻塞到结束，失败时退出码非 0
gh run view <run-id> --log-failed            # 失败时拉失败日志
```

`gh run watch` 会阻塞等待，请配 `timeout` 或后台命令 + 显式超时，不要无限等待。

## 契约优先

- 新能力以**模块**接入：实现 `AgentModule`，不要改 `core/` 的公共契约。
  五步流程与检查清单见 [docs/module-guide.md](docs/module-guide.md)。
- 修改 `AgentModule` / `ModuleContext` / `MemoryPort` 属于破坏性变更，
  必须附 ADR（`docs/adr/`）并在 `CHANGELOG.md` 标注。
- `AGENT_MODULES` 是唯一开关；不要引入目录扫描或 entry-point 自动发现。
- 失败必须显式：新增配置项要有校验与可行动的报错，不做静默降级。

## 安全地板

- 不引入弱默认密钥；`ENV=production` 下的快速失败校验不得放宽。
- 不降低 `langgraph>=1.2.6` 等 CVE 版本地板；依赖升级必须同时通过
  `pip-audit --skip-editable`。
- 用户作用域端点必须经 `AuthBackend` 解析身份，不得直接信任裸头。
- 日志、指标、错误信息中不得出现 API key、密码或完整 prompt。
- 发现漏洞请不要开公开 issue，按 [SECURITY.md](SECURITY.md) 私下报告。

## 默认关闭纪律（中间件新能力）

中间件相关的新能力（限流、幂等、任务队列、缓存下沉、新调度任务等）一律遵守
"默认关闭 + 启用即承诺"：

- **默认 `enabled=false`**：关闭时不导入可选依赖、不建连接、不产生额外 Redis
  往返，行为与没有该功能时完全一致；配置节必须有校验器与"默认关闭"契约测试。
- **开启即承诺**：开启后必须进入测试矩阵（单元 + 集成）与文档——`.env.example`
  声明全部键、`docs/deployment.md` 写清故障模式与降级口径、`CHANGELOG.md`
  记录变更；连不上外部服务时的口径（fail-open / fail-fast / 不阻塞启动）必须
  在配置节 docstring 与部署文档中写明。
- **契约对齐**：`.env.example` 里未注释的键必须恰好是配置节的全部字段（不声明
  死键，也不漏字段），由测试锁定（如 `tests/test_config_middleware.py`）。
- **评审清单**：新增配置节是否默认关闭？是否有校验器与契约测试？是否更新
  `.env.example` / `docs/deployment.md` / `CHANGELOG.md`？降级口径是否明确？

## 交付前评审门

- 每条优化先写"修复前会失败"的回归测试（TDD 红→绿），再改实现；
- 交付前用 `zgateAuditDiff` / `zgateReview` 审计改动；
- PR 描述必须包含：基线（改动前数字）、目标（预期收益）、测量方法
  （命令与环境），以及四道门的实际结果。

## 文档与测试

- 行为变化必须同步更新 README 与相关 `docs/` 页面；新增配置项要进
  `.env.example`（配置契约）。
- 新模块至少覆盖：契约、registry 装配、图可运行、完整运行时四类测试。
- 测试用 fake 注入外部依赖（LLM / checkpointer / 记忆端口），不连真实服务。
- 中文文档与注释可以保留；标识符、日志键、指标名保持英文。
- 变更记录写入 `CHANGELOG.md` 的 `Unreleased` 节（发布时归档到版本号）。

## 提交流程

1. Fork 仓库并从 `main` 切分支：`feat/<topic>`、`fix/<topic>`、`docs/<topic>`；
2. 一个 commit 只做一件事，消息用英文祈使句（如
   `add docker compose deployment`），正文说明"为什么"而非"做了什么"；
3. 推送分支并开 PR，描述里写清：动机、行为影响、验证命令与结果；
4. CI 四道门 + docker 构建全绿后由维护者合并；不要求签署 CLA，
   贡献按 [Apache-2.0](LICENSE) 授权。

## 报告问题

- 功能缺陷 / 文档错误：GitHub Issues；
- 安全漏洞：GitHub Security Advisories（见 [SECURITY.md](SECURITY.md)）；
- 设计讨论：先开 Issue 说明场景与约束，达成一致后再写代码。
