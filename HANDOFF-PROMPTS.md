# 开发交接提示词：tool_routing 补强（2026-11-22 测试审计产出）

> 使用方式：三段提示词相互独立，按需整段复制给开发或 AI 编码 agent。
> 背景（供理解，非任务）：tests/test_tool_routing_properties.py 是属性测试新增文件，
> 已合入工作区（未提交）；变异审计（cosmic-ray 8.9，295 作业）产出的发现如下。
> 全部任务共用的护栏：
> 1. 只允许改任务指定的目标；实现与测试的语义分工按提示词说明执行。
> 2. 每个验收步骤必须贴出真实运行输出（测试数/失败数/退出码），不允许口头宣称。
> 3. 项目四道质量门（ruff / mypy strict / pytest 覆盖率 ≥85% / pip-audit）是底线。

---

## 提示词 1：修复 cosine_similarity 数值下溢缺陷（实现修复）

```text
角色：你在 agent-base 仓库（LangGraph 生产治理基座，Python 3.11+，main 分支）。

任务：修复 src/agent_base/core/tool_routing.py 中 cosine_similarity（约 97-106 行）的
数值鲁棒性缺陷。这是公开导出的工具函数（在 __all__ 中）。

缺陷描述（已由属性测试发现并以 xfail 建档）：
- 当分量绝对值 ≲ 2.2e-162 时，x*x 下溢为 0，norm 计算结果为 0，
  非零向量被 `if norm_a == 0.0 or norm_b == 0.0` 分支误判为零向量。
- 复现（当前实现返回 0.0，正确值应为 1.0）：
  cosine_similarity([1.2719868288978616e-192], [1.2719868288978616e-192]) == 0.0
- 文档化契约不受影响的部分必须保持：维度不齐 / 空 / 真零向量 → 0.0。
- 附加 hazard（已锁定在测试 test_cosine_huge_magnitude_returns_nan）：
  1e308 量级输入 → dot 与范数都溢出为 inf → inf/inf = nan。
  nan 会破坏 ToolRouter.select 中 sorted 的确定性。
  是否一并修为"溢出 → 0.0"由你决定；若修，必须同步更新
  test_cosine_huge_magnitude_returns_nan 的断言并在 PR 描述说明。

修复方向（数值稳定余弦的标准做法）：
  先对 a、b 各自按 max(|xi|) 重缩放，再计算 dot 与范数；
  或等效的其他防下溢/防溢出实现。保持纯函数、无新依赖、mypy strict 通过。

验收步骤（全部执行并贴输出）：
1. RED 确认：pytest tests/test_tool_routing_properties.py::test_cosine_tiny_magnitude_self_similarity
   —— 修复前它应为 xfailed；修复实现并重跑后应转 XPASS。
2. XPASS 转正式：该测试当前带 @pytest.mark.xfail(strict=True)（理由见装饰器 reason），
   修复后 XPASS 会让套件报失败——此时摘除 xfail 装饰器，保留测试本体作为永久回归测试。
3. 全量：pytest —— 期望 843+ passed，覆盖率门 ≥85% 通过。
4. ruff check src tests 与 mypy（项目配置的 strict 范围）通过。
5. git diff 仅涉及：src/agent_base/core/tool_routing.py（实现）、
   tests/test_tool_routing_properties.py（仅摘 xfail 标记；若修 nan hazard 则含该断言更新）。

护栏：禁止改 tests/test_tool_routing_properties.py 中性质测试的期望语义来迁就实现；
测试疑似有误时回契约重新推导并说明。
```

---

## 提示词 2：补三个测试缺口（纯测试侧，零实现改动）

```text
角色：你在 agent-base 仓库。变异审计发现 tests/test_tool_routing.py +
tests/test_tool_routing_properties.py 对 src/agent_base/core/tool_routing.py 的
测试存在三个可被变异杀灭验证的缺口。你的任务是补测试，不修改任何实现代码。

缺口与要求：

A. recent_tool_names 默认参数（tool_routing.py 约 L236，rounds: int = 3）
   现状：所有测试都显式传 rounds，默认值 3 从未被断言。
   要求：新增一条测试不传 rounds 调用，断言其等价于 rounds=3。

B. select 的语义性质（tool_routing.py 约 L200/L209）
   现状：现有性质只断言结果子集/保序/basic 保留，未断言"哪些 advanced 被选中"，
   导致 tier 比较（== "advanced"）与查询文本（query or " "）类变异存活。
   要求：在 tests/test_tool_routing_properties.py 新增一条语义性质：
   用固定 query 与 HashEmbedding（tests/fakes.py，确定性），独立复算各 advanced 的
   cosine_similarity 排序，断言 select 选中的 advanced 集合 == 独立计算的 top-k 集合
   （注意 HashEmbedding 的归一化实现，容差用 pytest.approx）。

C. _build_index 长度不齐降级（tool_routing.py 约 L178）
   现状：嵌入返回长度不齐的非 None 列表时的降级路径无测试
   （`vectors is None or len(vectors) != len(self._pool)` 的 != 比较变异存活）。
   要求：构造一个返回"长度不齐的非 None 列表"的 fake embedder
   （鸭子匹配 ToolEmbedder 协议：dims 属性 + async embed），断言 select 降级为全量池。

验收步骤（全部执行并贴输出）：
1. 三条新测试全部通过：pytest tests/test_tool_routing_properties.py --no-cov -q
2. 变异杀灭验证（这是本任务的 RED-GREEN 等价物——证明新测试真的咬得住）：
   - 全量会话：cosmic-ray init cr-config.toml cr-session.sqlite && cosmic-ray exec cr-config.toml cr-session.sqlite
     （cr-config.toml 已在仓库根；295 作业约 30 分钟，可后台）
   - 验收标准：此前存活的变异被新测试杀灭，具体核对：
     select L200 core/ReplaceComparisonOperator_Eq_LtE、
     select L209 附近的 core/ReplaceOrWithAnd、
     _build_index L178 的 core/ReplaceComparisonOperator_NotEq_Lt / _Gt / _IsNot、
     recent_tool_names L236 的 core/NumberReplacer
   - 说明：若个别变异仍存活且属于等价变异（如字符串驻留导致的 is 等价、
     降级链兜底等价），在结果里逐条给出 diff 与等价性论证，不算失败。
3. 全量：pytest —— 843+ passed，覆盖率门通过；ruff check 通过。

护栏：新增测试放 tests/test_tool_routing_properties.py（属性测试）或
tests/test_tool_routing.py（点查），遵循文件内既有约定（中文 docstring、类型标注、
async 测试用 asyncio.run 同步包装——Hypothesis 与 pytest-asyncio auto 模式不兼容）。
禁止为了让变异被杀而给实现加断言或日志。
```

---

## 提示词 3：工程固化（可选，依赖清单）

```text
任务：agent-base 的 pyproject.toml dev extras 增加 "hypothesis>=6.150"。

原因：tests/test_tool_routing_properties.py（属性测试）已依赖 hypothesis，
当前仅在本地 .venv 临时安装，pyproject 未声明——重建环境会 ImportError。

要求：
1. 只在 [project.optional-dependencies].dev 数组追加一行，带中文注释说明用途
   （对齐该数组既有注释风格：说明它支撑哪个测试文件、为什么需要）。
2. 验收：pytest 全量通过（843+ passed，1 xfailed 为已知缺陷档案，
   见提示词 1）；pip-audit 通过。
3. 说明（供决策参考）：变异审计工具链本次为临时安装（mutmut 拒绝原生 Windows
   ——上游 issue #397；mutatest 4.0.2 与 Python 3.12 不兼容；实际使用 cosmic-ray 8.9，
   配置 cr-config.toml 在仓库根）。若希望变异审计进 CI，另行评估 cosmic-ray 的
   会话产物（sqlite）如何入库，本提示词不包含该工作。
```

---

## 附：本次审计的完整证据链（供开发核对，非任务）

- 基线：832 passed, 1 skipped, 5 deselected，分支覆盖率 86.11%（85% 门通过），123.76s
- 属性测试补强后：843 passed, 1 xfailed，覆盖率门通过，68.93s
- 变异审计：295/295 作业完成，击杀率 64.7%（104 存活 = 41 已覆盖行真信号 + 63 未覆盖行噪声）
- 真信号定性：约 30 个等价变异（降级链兜底 / CPython 字符串驻留 / 类型标注变异 / Protocol 桩体）
- 可行动缺口：3 个（已写入提示词 2）
- 缺陷档案：cosine 下溢（提示词 1）+ nan hazard（实现内 test_cosine_huge_magnitude_returns_nan 已锁定现状）
