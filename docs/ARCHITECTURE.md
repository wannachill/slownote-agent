# 架构总览

> 一句话：本地育儿记录 Agent，窄场景产品壳 + 九个可独立验证的能力模块。不上线、不接生产库、不接真实小程序，全部数据为合成样本。
>
> 本文只讲"系统怎么分层、模块怎么协作、当前到哪一步"。每个模块的取舍见 `docs/modules/`，关键决策的来龙去脉见 `docs/adr/`。

## 1. 为什么这样分层

按"能力层"分层，不按技术名词分层。判断一个目录算不算模块，只有一条标准：**它能不能单独跑出一个可验证的数**。

- `harness/` 能：独立 CLI + 6 项反馈闭环测试 + 40 条 harness 评估。
- `rag/` 能：本地 Wiki 加载、目录导航与出处构造；控制台有目录浏览、读页预览、一致性检查。
- 只被 import 而没有独立验证路径的，叫包，不叫模块。

## 2. 分层

```
产品壳      CLI / Streamlit / 自主入口（窄场景：一人一娃）
             │
决策层      Agent Loop ─ 意图与路由 ─ 上下文工程
             │
行动层      工具与 MCP ─ 记忆分层 ─ 本地 Wiki 导航与溯源
             │
保障层      安全边界 ─ 可观测 ─ 评测与门禁
             │
平台层      路径安全 / SQLite / 模型客户端 / 配置
```

决策层决定"这一轮做什么"，行动层负责"把它做出来"，保障层回答"怎么证明它没做错"。保障层不是附属品，是面试时唯一能把"我做了"变成"我能证明"的东西。

## 3. 两条主数据流

### 写入（厚路径）

```
用户原话
  → 意图与路由（可选快路由，默认关闭）
  → Agent Loop 调 propose_record 生成草稿
  → 安全边界校验草稿（时间、数值、单位、来源）
  → 草稿落 checkpoint（pending）
  → 宿主展示预览，用户确认
  → commit_record 带 draft_version 提交
  → 审计事务写入 + 生成可撤销条目
```

模型可调用 `propose_record` 产生草稿；**看不到** `commit_record` / `undo_last` 的 schema，也不能执行这两类工具，确认与撤销由宿主裁决。

### 问答（薄路径）

```
用户问题
  → Agent Loop 先调 list_guide_pages，再调 read_guide_page
  → 按本地目录选页，并检查页面原文是否支持问题
  → grounded / no_evidence / unavailable
  → grounded 才带 citation + locator + excerpt 返回
```

读路径薄：不写库、不审稿、不生成知识页。Wiki 不再使用向量召回或 `0.68` 分数门槛；目录与页面不支持时拒答，Wiki 文件不可用时按 `unavailable` 处理，绝不混成"没有依据"。

## 4. 当前状态（诚实版）

| 层 | 模块 | 状态 | 代码 | 关键缺口 |
|---|---|---|---|---|
| 决策 | 01 Agent Loop | 已实现 | `harness/agent.py` | 预算熔断已接（`context_over_budget`）；无 planner、任务图 |
| 决策 | 02 意图与路由 | 部分 | `harness/fast_route.py` | Jev 未接真实模型、非完整意图识别 |
| 决策 | 03 上下文工程 | 已实现（CLI 与 Streamlit） | `context/` | 六层齐全并接进主循环，含按会话落盘；两个入口共用同一套预算与摘要库，页面历史另存一个对话库以便刷新接续；工具观测进上下文前按结构截断、超预算时遮蔽旧观测 |
| 行动 | 04 工具与 MCP | 已实现 | `harness/tools.py`、`src/tools/mcp_server.py` | 注册 7 个工具，模型可见 5 个；写工具由宿主控制 |
| 行动 | 05 记忆分层 | 部分 | `harness/memory.py` | 有 checkpoint，无长期召回与遗忘 |
| 行动 | 06 本地 Wiki 导航 | 已实现（演示语料） | `rag/wiki.py`、`data/guides/wiki/` | 2 页 4 节；提示约束拒答弱于已校准分数门槛 |
| 保障 | 07 安全边界 | 部分 | `src/guardrails/policy.py` | 无 prompt injection 防护 |
| 保障 | 08 可观测 | 部分 | `src/observability/ledger.py` | 自建账本，未对齐 OTel GenAI |
| 保障 | 09 评测与门禁 | 部分 | `src/evals/` | 规则断言，无 LLM-as-judge |

"已实现"的含义是：有独立入口、有测试、能在离线环境跑出结果。**不等于生产可用。**

## 5. 阅读顺序

面试前建议按这个顺序过一遍，每份 5 分钟：

0. [模块索引](modules/README.md) —— 九行矩阵 + 技术栈总表，**先看这一页再看单篇**
1. [01 Agent Loop](modules/01-loop.md) —— 主循环与审批边界，最核心
2. [06 本地 Wiki 导航](modules/06-wiki.md) —— 目录渐进披露与出处边界；旧 RAG 记录见[归档](modules/06-rag-archive.md)
3. [04 工具与 MCP](modules/04-tools.md) —— 权限分级怎么落到代码
4. [09 评测与门禁](modules/09-eval.md) —— 所有数字的来源
5. 其余按需

## 6. 口径红线

以下说法在文档和面试中都不要出现，因为它们不成立：

- 「线上准确率 40/40」—— 40 条是合成开发回归，不是留出集。
- 「已接入真实 DeepSeek」—— 默认路径是 `RuleClient` 规则替身，live 未验证。
- 「当前使用向量 RAG」—— RAG 已退役；当前是本地 Wiki 目录导航，拒答不再由绝对分数阈值保证。
- 「多 Agent 协作」—— 只有只读健康顾问子图，没有 handoff / supervisor。
- 「支持任意中文口语」—— 只覆盖合成用例与少量测试问法。
