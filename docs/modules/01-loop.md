# 01 · Agent Loop（Harness）

> **状态：已实现** ｜ 代码：`harness/agent.py`（623 行）、`harness/runtime.py`、`harness/tools.py` ｜ 验证：`tests/test_harness.py` 31 项 + `tests/test_text_flow.py` 9 项

## 0. 速览（面试先看这一屏）

**技术路线**

```text
用户原话
  → ① 拼装上下文（context.pipeline：system + 摘要 + 最近 4 轮 + 本轮输入）
  → ② 模型决策（tool calling；离线走 RuleClient 规则替身）
  → ③ 权限预检（整批校验 kind ∈ {read, proposal}，任一越权则整批不执行）
  → ④ 执行工具（单批 ≤8，单次运行累计 ≤12）→ 结果按结构截到 320 token 后回灌
  → ⑤ 回到 ② 再决策，最多 6 轮，60 秒后不再派发调用
  → ⑥ 终态分类：done / refused / rejected / max_turns
```

**技术栈与模型**：Python 3.12 · OpenAI SDK 2.54（`chat.completions` + tool calling）· `deepseek-v4-flash`（`DEEPSEEK_MODEL` 可覆盖，temperature=0，timeout 20s，`max_retries=0`，重试由自己控）· 默认离线路径是 `RuleClient` 规则替身，**不是模型** · SQLite checkpoint

**核心要点**

1. **提案与写入分离**：模型只能 `propose_record`，`commit_record` 由宿主在用户确认后调。代价是多一次交互——这是刻意的产品选择，不是效率妥协。
2. **权限整批预检**：一批调用视为一个语义动作，任意一个越权就整批拒绝，不留「提案写了但确认没生成」的半套状态。
3. **有界错误回灌**：只有 `invalid_arguments` / `draft_mismatch` 允许回灌 1 次，内容固定为错误码 + 固定提示；权限、确认、无据、基础设施错误一律终态。
4. **无据即拒答**：没有通过校验的工具结果就返回 `ungrounded_response`，不展示模型自由发挥的知识。

**关键参数**：`MAX_TURNS=6` · 单批 ≤8 调用 · `MAX_TOOL_CALLS=12` · `RUN_DEADLINE_SECONDS=60` · `MAX_RETRIES=1` · `DRAFT_TTL=15min`

## 1. 职责边界

**负责**

- 单轮工具调用循环：模型决策 → 权限预检 → 执行 → 结果回灌 → 再决策，直到出终态
- 提案 - 确认状态机：草稿只能由 `propose_record` 产生，写入只能由宿主确认后 `commit_record` 执行
- 有界错误反馈：可重试的失败回灌给模型一次修正机会，其余直接终止
- 步数与调用量上限：防死循环、防批量越权
- 终态分类：`done` / `refused` / `rejected` / `max_turns`，每个终态有固定错误码

**不负责**

- 意图分类（属 02 路由）、检索质量（属 06 RAG）、持久化实现（属 05 记忆）
- 不生成育儿知识——没有工具证据时直接拒答，不展示模型自由发挥的话术

## 2. 实现要点

| 机制 | 实现 | 位置 |
|---|---|---|
| 轮次上限 | `MAX_TURNS = 6`，可由参数收紧不可放宽 | `agent.py:185,520` |
| 单批调用上限 | 一次决策超过 8 个工具调用即拒绝 | `agent.py:563` |
| 累计调用上限 | 每次运行最多 12 次工具派发（含校验失败及修正重试）；剩余额度装不下整批时，不执行该批 | `agent.py:46,566,586,621` |
| 挂钟上限 | 单调时钟计 60 秒，从快路由和上下文拼装之前开始；每轮开始及同步调用边界检查，不能强制中断已在执行的调用。宿主确认与撤销不走此循环 | `agent.py:444,488` |
| 权限预检 | 整批先校验 kind，任一越权则整批不执行，不留半套提案 | `agent.py:568-577` |
| 有界回灌 | `MAX_RETRIES = 1`，仅 `invalid_arguments` / `draft_mismatch` 可重试 | `agent.py:45,595` |
| 回灌脱敏 | 固定文案 `_RETRY_HINT`，不回传异常正文或参数原值 | `agent.py` |
| 无据拒答 | 没有通过校验的工具结果时返回 `ungrounded_response` / `refused` | `agent.py:559-562` |
| 草稿互斥 | 已有待确认草稿时拒绝新的 propose | `agent.py:584-585` |
| 真源恢复 | 冲突后从 checkpoint 重载，不信任内存态 | `agent.py:223` |

`retry_on_tool_error` 只对真实 LLM 客户端为 `True`；`RuleClient` 为 `False`，因为规则替身没有"修正"能力，重试无意义。判断用 `getattr(...) is True`，避免 Mock 属性真值误触发。

## 3. 选型与放弃

| 方案 | 结论 | 理由 |
|---|---|---|
| 原生 tool calling（当前） | 采用 | 协议层保证 JSON 可校验；模型不能编造工具签名 |
| ReAct 文本解析（`Thought/Action:` 字符串） | 放弃 | 解析脆弱、无法约束参数、2026 已非主流 |
| 固定 workflow（LangGraph 状态图） | 保留为旧路径 | 确定性场景更稳，但无法处理开放式问法；作为对照基线 |
| 无限轮次 + 事后截断 | 放弃 | 成本和越权风险不可控，且难以向面试官解释边界 |

## 4. 失败与兜底

| 失败模式 | 当前行为 | 可观测 |
|---|---|---|
| 模型输出非法 JSON | 回灌一次固定提示，仍失败则 `model_failed` | 是（span + code） |
| 参数不符合 schema | 回灌一次，第二次终止 | 是 |
| 草稿版本不匹配（CAS 失败） | 回灌一次，提示重读真源 | 是 |
| 请求越权工具 | 整批拒绝，`not_allowed`，不执行任何调用 | 是 |
| 达到轮次上限 | `max_turns` + `rejected`，提示缩小问题 | 是 |
| 工具总预算用尽或剩余额度不足 | `tool_budget` + `rejected`，不再派发；若最后一次调用已正常返回业务终态，则保留该终态 | `harness_turn` 固定 code |
| 模型循环达到挂钟预算 | `run_timeout` + `rejected`，保留已执行步骤，不再派发 | `harness_turn` 固定 code |
| 模型调用异常 | `model_failed` + `rejected`，不吞异常 | 是 |
| 无任何工具证据 | `ungrounded_response` + `refused` | 是 |

## 5. 指标与现状

- 全量单测 281 项通过，其中反馈闭环专项 6 项（`tests/test_harness.py::ToolFeedbackLoopTests`）
- harness 评估 40/40（合成用例，独立分母）
- 工具预算专项 2 项（`tests/test_harness.py::ToolLoopBudgetTests`）：第 12 次后不再请求模型，超额批次整批拒绝，模型或工具跨过 60 秒后停止派发。

**未验证**：真实 DeepSeek 下的循环成功率、平均轮次、token 消耗。当前默认路径是 `RuleClient` 规则替身。

## 6. 未实现

预算熔断已于本轮接入：`_run_model` 首轮用 `assemble()` 拼装（超预算直接 `context_over_budget`，不发请求），后续每轮追加前再 `enforce()` 一次。细节见 [03 上下文工程](03-context.md)。

| 缺口 | 影响 | 计划 |
|---|---|---|
| 并行工具调用 | 多独立查询串行执行，延迟叠加 | 需先解决部分失败的语义 |
| 流式输出 | 页面无法边生成边展示 | 优先级低 |

工具结果的体积已在 `context/observe.py` 收口：进上下文前按结构截到 320 token（保首尾、标量不改），超预算时把旧观测换成占位符。细节见 [03 上下文工程](03-context.md) §4.1。

## 7. 面试问答

**Q：为什么回灌只给一次？**
> 无限回灌会让"模型改不对"变成"循环到上限"，成本不可控，而且把参数错误伪装成延迟。给一次是明确的契约：你能修就修，修不了就暴露给我，我按 `invalid_arguments` 记一笔。可重试清单只有两项，权限、确认、无据、基础设施错误一律不重试——重试它们只会放大风险。

**Q：为什么越权要整批拒绝，而不是跳过那一个？**
> 因为一批调用通常是一个语义动作。跳过其中一个会留下半套状态，比如提案写了但确认没生成，后面更难收拾。整批拒绝是原子性选择。
