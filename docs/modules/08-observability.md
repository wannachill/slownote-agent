# 08 · 可观测

> **状态：部分实现** ｜ 代码：`src/observability/ledger.py`（172 行）｜ 验证：`tests/test_harness_observability.py` 7 项

## 0. 速览（面试先看这一屏）

**技术路线**

```text
一次用户轮次
  → ① entry span：harness_turn（总时长 + 终态）
  → ② model span：harness_completion（token / 延迟 / 是否失败）
  → ③ harness span：决策、schema 校验、权限闸门、错误回灌、确认 / 撤销、上下文与路由
  → ④ tool span：<tool_name>（只记工具名，不记参数与结果）
  → ⑤ 成本：PriceRates 显式单价 + price_version 估算（美元 / 百万 token）
```

**技术栈与模型**：自建 `ledger`（`capture()` 上下文管理器 + `span()`）· 字段白名单 `NAMES` / `CODES`（未注册的 span 名直接 `ValueError`）· 纯进程内，**无 OpenTelemetry、无 Langfuse / Phoenix 后端**

**核心要点**

1. **脱敏用「不写」而不是「写了再脱」**：span 里只有三类信息——工具名（白名单）、错误码（固定枚举）、层名。用户原话、宝宝 ID、数值一律不进。
2. **单价显式传入 + 带版本号**：模型价格变得快，写死常量等于埋一个会过期的谎言；每条成本记录都能追溯用了哪版单价。
3. **白名单是硬约束不是约定**：新 span 名不注册就抛错，防止观测面悄悄扩大、防止有人顺手把业务值塞进 span。
4. **P50/P95 是本机单次观测，不是 SLO**：这句话必须自己先说，否则会被当成线上指标。

**关键参数**：5 层 span · 白名单 44 个事件名（其中 harness 17 个、工具 6 个）+ 54 个错误码 · 成本按 cached / uncached / output 三档计价 · 真实 tracing 后端：无

## 1. 职责边界

**负责**

- 分层 span：`entry` / `model` / `harness` / `tool` / `graph`
- 每轮记录：状态、错误码、token 用量、延迟
- 成本估算：显式输入单价 + 版本号，不猜实时价格
- 脱敏：span 只记工具名、错误码、层名，不记用户原文与业务值

**不负责**

- 真实 tracing 后端的接入（未做）
- 指标聚合与告警（未做）

## 2. 现有 span 清单

harness 层共 17 个事件名，下面按用途分组（旧 Graph 的节点名与 6 个工具名另外白名单登记，不逐一列）：

| span | 层 | 覆盖什么 |
|---|---|---|
| `harness_turn` | entry | 一次用户轮次的总时长与终态，预算退出分别标为 `tool_budget` / `run_timeout` |
| `harness_completion` | model | 一次模型调用：token、延迟、是否失败 |
| `harness_decide` / `harness_rule` / `harness_default` | harness | 决策阶段（真实 client / 规则替身 / 旧默认路径） |
| `harness_tool_scope` / `harness_tool_scope_expand` | harness | 工具子集命中（`scope_*`）与窄视图空决策后的扩容（02） |
| `harness_context` | harness | 本轮上下文压缩等级（`full` / `compact` / `recent_only` / `minimal`，03） |
| `harness_tool_validate` | harness | schema 校验 |
| `harness_tool_gate` | harness | 权限闸门 |
| `harness_tool_feedback` | harness | 错误回灌（记可重试的 code） |
| `harness_observation` | harness | 工具结果被截断（`obs_clipped`）或遮蔽（`obs_masked`，03） |
| `harness_confirm` / `harness_undo` | harness | 宿主确认与撤销 |
| `harness_guide_fast_route` | harness | Jev 快路由 |
| `guide_advisor` / `unknown_tool` | harness | 健康顾问结果状态、越权工具名 |
| `advisor_selection` | graph | 健康顾问实际执行筛选时记录；回退标记 `advisor_fallback`，不记模型正文、参数或异常原文 |
| `<tool_name>` | tool | 单次工具执行（只记工具名与 code） |
| `<node_name>` | graph | 旧 Graph 节点 |

摘要的来路（`compact_fresh` / `compact_extended` / `compact_reused`）不是 span，是 `harness_context` 上的 **code**——同一件事用两种字段表达，是为了让「这轮摘要换没换」能在一条事件里读出来。

## 3. 成本怎么算

```python
PriceRates(cached_input, uncached_input, output, version)   # 美元 / 百万 token
usage_summary(spans, rates) -> estimated_model_cost_usd, price_version
```

单价是**显式输入**，不是代码里写死的常量。理由：模型价格变动频繁，写死等于埋一个会过期的谎言。每条成本记录都带 `price_version`，事后能追溯是用哪版单价算的。

## 4. 脱敏原则

span 里出现的信息只有三类：工具名（白名单内）、错误码（固定枚举）、层名。**不记录**：用户原话、宝宝 ID、数量数值、草稿内容。

这条不是洁癖：日志是最容易泄漏的数据面。演示项目里日志外泄看起来无所谓，但面试官问"你怎么处理日志里的用户数据"时，答"我压根不往里写"比"我做了脱敏"更硬。

## 5. 缺什么

| 缺口 | 影响 | 补齐成本 |
|---|---|---|
| 未对齐 OpenTelemetry GenAI semconv | 无法接入 Langfuse / Phoenix / Jaeger | 中（映射字段即可） |
| 无 trace 导出 | 只能在进程内查看 | 低（加一个 exporter） |
| 无指标聚合 | 答不出 P50/P95 之外的分布 | 中（需真实数据量） |
| 无告警 | 成本异常不会主动提示 | 低 |

**当前 P50/P95 是本机单次观测，不是 SLO。** 文档里必须这么写，否则会被当成线上指标。

## 6. 指标与现状

| 项 | 现状 |
|---|---|
| 分层覆盖 | 5 层齐全（entry / model / harness / tool / graph） |
| 成本口径 | 显式单价 + 版本号，支持 cached/uncached 分别计价 |
| 脱敏 | span 不含用户原文与业务值，有测试 |
| 真实后端 | **无**，未接入任何 tracing 平台 |

## 7. 面试问答

**Q：你的可观测怎么做的？**
> 自建的分层 span，五层：入口、模型、harness、工具、图节点。每层记录状态、错误码、token 和延迟，成本用显式单价加版本号算，不写死价格。脱敏上我采用"不写"而不是"写了再脱"——span 里只有工具名、错误码、层名，没有用户原话和数值。
> 缺的是标准对接：我没接 OpenTelemetry GenAI 语义约定，所以现在打不开 Langfuse 或 Phoenix。这是明确缺口，映射字段就能补，但我不会说"我做了可观测平台"。

**Q：为什么不直接接 Langfuse？**
> 因为当前没有真实模型调用，接上去也只能看到一堆 RuleClient 的假 span，等于给自己造一个好看的假界面。我先把 span 结构和脱敏做扎实，等 live 验证时再接——那时候接上去的数据才有意义。
