# 项目结构与导航

> 一句话定位：本地 AI 产品经理面试作品集，用一句话记录育儿事件、查询、周报、有出处的育儿问答，并演示一个带宿主审批边界的自主 Agent Harness。不部署、不接生产库、不接真实小程序。所有业务数据均为合成样本。
>
> 本文只做"文件和入口导航"。技术口径以 [README](../README.md) 为准，验证边界以 [面试评分卡](interview-scorecard.md) 为准，实现覆盖以 [Harness 覆盖对照](harness-coverage.md) 为准。
>
> 本文按**目录**讲职责；要按**单个文件**查"它是干什么的、谁在调它、改它要跑哪个测试"，看 [文件地图](file-map.md)。

## 1. 四套入口（先分清你在跑哪一个）

| 入口 | 启动命令 | 定位 | 检索链路 | 评估归属 |
| --- | --- | --- | --- | --- |
| 旧 Graph CLI | `python -m app.cli --offline` | 旧确定性工作流，保留作安全层与对照层 | 统一 `rag/` | `src.evals.run`（旧 Graph 40 条） |
| Streamlit | `streamlit run app/streamlit_app.py` | harness 主循环 + 文字/录音输入 | `context/` 的多轮历史、预算、摘要与对话落盘 | `tests/test_streamlit_rag.py` 10 项；不计入 40 条 |
| 自主 Agent CLI | `python -m app.agent_cli --offline` | **当前主入口**：harness 工具循环、宿主确认/撤销、命名会话 | 统一 `rag/` | `src.evals.harness_run`（独立 harness 40 条） |
| RAG 实验室 | `streamlit run app/rag_lab.py` | 只读可视化控制台：检索诊断、语料切片、索引状态 | `rag/` 的 `inspect()` 与只读语料视图 | `tests/test_rag_lab.py`；不读写记录库，不计入 40 条 |

四套入口的评估分母互相独立，不能合并，也不是线上准确率。检索只有一套：四个入口共用 `rag.KnowledgeInvoker`。旧 Graph CLI 不是自主 CLI 每次写入前的必经层。RAG 实验室不是业务写入入口。

## 2. 顶层目录职责

```
slownote-agent/
├── app/               # 交互入口：CLI、Streamlit、自主 CLI、ASR
├── harness/           # 自主 Agent 运行支架（本次重点）
├── context/           # 上下文工程：估算/抽事实/分额度/压缩/拼装/落盘 + 观测遮蔽
├── rag/               # 唯一 RAG 全链路：切片/向量/粗排/精排/准入/检视
├── src/               # 旧确定性工作流与共享基础能力
├── data/              # 语料、合成种子、本地运行产物
├── docs/              # PRD、面试稿、评估报告、演示证据
├── scripts/           # 录屏前 PowerShell 自检脚本
├── tests/             # 全量离线单测
├── README.md
├── requirements.in    # 直接依赖声明
└── requirements.txt   # 解析后的锁定依赖
```

### 2.1 `app/` — 交互入口

| 文件 | 作用 |
| --- | --- |
| `agent_cli.py` | 自主 Agent 主入口。支持 `--offline`、`--trace`、`--namespace/--session/--baby`；可选实验 `--jev-synthetic`（默认关闭，与 `--offline` 互斥） |
| `cli.py` | 旧 Graph 文字 CLI，走确定性工作流 |
| `streamlit_app.py` | 浏览器页面：文字输入、录音转写、确认回显与画像；每轮调用 `harness` 的 `run(history=...)`，确认走 `confirm()`，放弃走 `取消` 命令 |
| `rag_lab.py` | RAG 控制台：四个只读页签（检索诊断 / 门槛分析 / 语料与切片 / 索引状态）；不读写业务库 |
| `asr.py` | Vosk 离线语音转写；依赖本地解压模型目录，无模型时可纯打字 |

### 2.2 `harness/` — 自主 Agent Harness

| 文件 | 作用 |
| --- | --- |
| `agent.py` | ReAct 工具循环、模型/RuleClient 边界、提案与确认状态机、写前反思 |
| `tools.py` | 工具注册表、JSON Schema 校验、read/proposal/commit/undo 权限分级 |
| `runtime.py` | 装配入口 `open_harness()`；本地 SQLite 事务、写入与撤销的宿主裁决 |
| `memory.py` | 基于 DB checkpoint 的草稿真源与命名会话恢复 |
| `audit.py` | 审计快照、可撤销记录与作用域隔离 |
| `tool_scope.py` | 工具子集路由：把本轮原话映射成模型可见的工具子集，只省 schema token，不收窄执行权 |
| `fast_route.py` | 可选 Jev 指南快路由（白名单触发的 guide/other 二分类 hint，默认关闭） |
| `__init__.py` | 对外导出 `open_harness()` 等接口 |

### 2.3 `rag/` — 唯一的 RAG 全链路

| 文件 | 作用 |
| --- | --- |
| `chunking.py` | 结构化切片（长度上限、重叠、元数据保留、章节序号） |
| `embedding.py` | hash 字面向量与可选本地 BGE-M3 后端 |
| `retrieval.py` | BM25 + 向量扫描 + RRF 粗排 |
| `rerank.py` | 精排、绝对相关性阈值与拒答 |
| `store.py` | Chroma 本地持久化、版本指纹与就绪校验；同目录锁保护构建、回读和旧集合回收 |
| `invoke.py` | `KnowledgeInvoker.index()/invoke()/inspect()/close()`；三态 `grounded / no_evidence / unavailable` |
| `types.py` | 证据与调用结果的数据结构；`Chunk.citation` 给出「文档 ID-章节序号」的可读出处 |

### 2.4 `context/` — 上下文工程

| 文件 | 作用 |
| --- | --- |
| `estimate.py` | token 上界估算（CJK 1 字 1 token，其余 4 字符 1 token），不引入分词器 |
| `facts.py` | 事实抽取：数值/时间/类别/模糊限定/否定，供保留率与摘要选句使用 |
| `budget.py` | 预算切分与 `enforce()` 出口复核；`Plan` 给出 `full/compact/recent_only/minimal` |
| `compact.py` | 抽取式压缩：最近轮保原文 + 中间段按事实密度选句；`Seed` 支持在上一份摘要上延长 |
| `pipeline.py` | 四段拼装 `[system][摘要][最近轮][当前输入]`，`fixed/current` 由模块自算 |
| `observe.py` | 工具观测的体积：进上下文前按结构截到 320 token（保首尾、标量不改），超预算时把旧观测换成占位符 |
| `store.py` | 两个库、两种语义：`CompressionStore` 存派生摘要（可丢，指纹失效才重算）、`TurnLog` 存页面会话轮次（删了就没了，默认保留最近 400 条消息） |

### 2.5 `src/` — 旧工作流与共享基础能力

| 目录 | 作用 |
| --- | --- |
| `graph/` | 旧确定性工作流（LangGraph）：节点、服务、状态、编排 |
| `guardrails/` | 意图置信度、异常值、单位与数值范围策略 |
| `tools/` | 工具契约、MCP client/server、grants、SQLite 读写 |
| `skills/` | 周报 Skill（自然日覆盖、缺记标注、对比窗口） |
| `agents/` | 主 Agent 与只读健康顾问子图 |
| `memory/` | profile 画像、checkpoint |
| `observability/` | 成本延迟账本与脱敏 trace span |
| `evals/` | 两套评估：`run.py`（旧 Graph）、`harness_run.py`（自主 harness） |
| `models/`、`runtime.py`、`paths.py` | 模型适配、共享运行时装配（四个入口都经它接入 `rag/`）、路径安全校验 |

### 2.6 `data/`

| 路径 | 说明 | 是否产物 |
| --- | --- | --- |
| `guides/` | 两份育儿指南 JSON（小型样例语料）+ 说明 | 语料，保留 |
| `mock/seed.json` | 合成种子数据 | 语料，保留 |
| `runtime/offline-*.sqlite3` | 默认本地记录/画像/checkpoint 库 | 运行产物，保留（不入库） |
| `runtime/chroma/` | RAG 默认本地索引 | 运行产物，保留 |
| `runtime/harness-{mode}-context.sqlite3/` | 按会话落盘的压缩摘要；和 records 分开，删了只回到整段重算 | 运行产物，可删 |
| `runtime/harness-{mode}-dialog.sqlite3/` | 页面会话的对话轮次（刷新后接续）；删了这段对话就没了，记录不受影响 | 运行产物，慎删 |
| `runtime/vosk-model-small-cn-0.22/` | 已解压的离线 ASR 模型（`am/final.mdl`） | 模型，保留（不入库） |
| `runtime/demo-660ebe23641e/` | 冻结版演示证据与自检日志，被文档引用 | 证据，保留 |
| `runtime/eval/` | 旧 Graph 评估报告与 trace | 证据，保留 |
| `runtime/harness-eval-final.json` | 被 README/文档引用的 harness 评估报告 | 证据，保留 |
| `runtime/harness-eval-*.json`（其余）、`jev-test-*`、`harness-eval-<随机>`、`demo-*`（其余） | 历史临时产物，文档零引用 | 可按需清理 |

`data/runtime/` 整体已被 `.gitignore` 忽略，删除不影响版本库；语料、模型和被文档引用的证据不要误删。

## 3. 文档索引

### 3.1 架构与模块（先看这组）

| 文档 | 读它做什么 |
| --- | --- |
| [架构总览](ARCHITECTURE.md) | 分层、两条主数据流、九个模块的状态矩阵与口径红线 |
| [文件地图](file-map.md) | **逐文件**：每个文件夹与每个文件干什么、依赖方向、改哪跑哪个测试、倒排「想改 X 去哪」 |
| [模块索引](modules/README.md) | **面试导航**：九行矩阵（技术路线 / 技术栈与模型 / 关键参数 / 状态）、技术栈总表、被问到什么去看哪节 |
| [01 Agent Loop](modules/01-loop.md) | 主循环、审批边界、有界错误回灌 |
| [02 意图与路由](modules/02-routing.md) | Jev 快路由实验，为什么它不算意图识别 |
| [03 上下文工程](modules/03-context.md) | 预算、抽取式压缩、四段拼装、摘要与对话落盘的实测数字，以及压缩不是无损、历史有上限的那一面 |
| [04 工具与 MCP](modules/04-tools.md) | 六个工具、四类权限、MCP scope 隔离 |
| [05 记忆分层](modules/05-memory.md) | 已有三层、缺情景记忆与写入判据 |
| [06 检索与溯源](modules/06-rag.md) | 链路参数、三态、为什么用 hash 向量、召回指标为何不算 |
| [07 安全边界](modules/07-guardrails.md) | 拒绝推断、双签名，以及 injection 缺口 |
| [08 可观测](modules/08-observability.md) | 五层 span、成本口径、未对齐 OTel |
| [09 评测与门禁](modules/09-eval.md) | 两套分母、断言维度、为什么暂时不上 judge |
| [ADR 0001](adr/0001-tool-calling-over-text-react.md) | 原生 tool calling vs ReAct 文本解析 |
| [ADR 0002](adr/0002-thick-write-thin-read.md) | 写路径厚、读路径薄 |
| [ADR 0003](adr/0003-offline-deterministic-eval.md) | 确定性离线评估做主判据 |

### 3.2 产品与证据

| 文档 | 读它做什么 |
| --- | --- |
| [README](../README.md) | 总览、启动命令、技术口径与未验证边界 |
| [PRD](PRD.md) | 需求与架构设计（含历史决策，历史目标不等于当前验收） |
| [面试讲解稿](interview.md) | 逐技术点的"为什么需要 / 不用会怎样 / 一句话价值" |
| [面试评分卡](interview-scorecard.md) | 指标分母对照、RuleClient/mock/live 边界、"不能说"红线 |
| [Harness 覆盖对照](harness-coverage.md) | 六层架构、前馈/反馈、厚薄取舍逐项对照与缺口 |
| [审查问题闭环表](review-closure.md) | 每个审查问题 → 修复文件 → 证明测试 → 当前状态（原始诊断结论已整合于此） |
| [工程踩坑录](pitfalls.md) | 按主题归档踩过的坑：现象 → 根因 → 处理 → 现在谁在守；含未修项与协作流程坑 |
| [旧 Graph 评估](eval-results.md) | `src.evals.run` 的 40 条（独立分母） |
| [harness 评估](harness-eval-results.md) | `src.evals.harness_run` 的 40 条（独立分母） |
| [离线 CLI 演示脚本](demo-script.md) | 面试现场六步演示、话术、异常处置 |
| [演示证据](demo-evidence-20261126.md) | 冻结版实际运行证据与状态链 |
| [RAG 实验室说明](rag-lab.md) | 可视化控制台用法、四阶段分数、语料切片与索引状态 |

## 4. 快速开始

```powershell
# 安装依赖（Windows / CPython 3.12）
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 自主 Agent 离线演示（零密钥）
.\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline

# 全量单测
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v

# 两套独立评估
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.run
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.harness_run --output data/runtime/harness-eval-final.json

# 录屏前自检
.\scripts\verify_interview_demo.ps1
```

## 5. 验证边界（别越过这条线）

- 默认离线跑的是 **RuleClient 规则替身**，不是真实 LLM；mock transport 只验证协议，都不是在线调用。
- 真实 **DeepSeek live、Jev live、浏览器麦克风 ASR** 均未验证。
- BGE-M3 / Cross-Encoder 只验证加载边界与参数契约，未加载真实权重测效果。
- 两套 40 条是合成开发回归，不是留出集、不是线上准确率；P50/P95 是本机单次观测，不是 SLO。
- Jev 不是完整意图识别模块，只是白名单触发的 guide/other 二分类 hint 实验，默认关闭。
