# 文件地图：每个文件夹、每个文件是干什么的

> 一句话：这是一份**逐文件**的导览。不解释原理，只回答「这个文件在系统里站哪个位置、被谁调用、改它会影响什么」。
>
> 三种用法：
> - 想快速认路 → 看 §2 一屏总览 + §3 目录树；
> - 想知道某功能改哪里 → 直接跳 §6 倒排表；
> - 想弄清调用方向 → 看 §4 依赖关系。
>
> 技术口径以 [README](../README.md) 为准，目录级说明见 [项目结构与导航](project-structure.md)，模块原理见 [模块索引](modules/README.md)。

## 1. 先明确这个仓库是什么

本地 AI 产品经理面试作品集。用一句话记录育儿事件（喂养/睡眠/日常）、查询、周报、有出处的育儿问答，并演示一个**带宿主审批边界的自主 Agent Harness**。不部署、不接生产库、所有业务数据为合成样本。

代码共 **78 个 Python 文件、11,589 行**，其中 `app`、`harness`、`context`、`rag`、`src` 合计 7,014 行，`tests/` 共 4,575 行（含测试辅助文件，按换行符计行）。

四套可跑入口，别混淆（细节见 [project-structure §1](project-structure.md)）：

| 入口 | 命令 | 走哪条链 |
| --- | --- | --- |
| 自主 Agent CLI（主入口） | `python -m app.agent_cli --offline` | `harness/` + `context/` + `rag/` |
| Streamlit 工作台 | `streamlit run app/streamlit_app.py` | 同上（页面版） |
| 旧 Graph CLI（对照层） | `python -m app.cli --offline` | `src/graph/`（LangGraph） |
| RAG 实验室 | `streamlit run app/rag_lab.py` | 只读 `rag/` |

## 2. 一屏总览

| 目录 | 职责 | 文件数 | 行数 | 从哪进 |
| --- | --- | --- | --- | --- |
| `app/` | 四个入口 + 语音转写，只做 I/O 与界面 | 5 | 917 | `agent_cli.py` |
| `harness/` | 自主 Agent 支架：循环、工具、审批、审计、草稿 | 8 | 1383 | `runtime.open_harness()` |
| `context/` | 上下文工程：估算→抽事实→分额度→压缩→拼装→落盘，外加观测遮蔽 | 8 | 1396 | `assemble()` |
| `rag/` | 唯一检索链路：切片→向量→粗排→精排→准入 | 8 | 1002 | `KnowledgeInvoker` |
| `src/` | 旧确定性工作流 + 共享基础能力（策略、存储、模型、账本、评估） | 32 | 2348 | `src.runtime.open_runtime()` |
| `tests/` | 全量离线单测，285 项 | 17 | 4711 | `unittest discover` |
| `docs/` | 架构、模块、ADR、面试稿、评估与证据 | 25 | — | 见 §3.7 |
| `data/` | 语料、合成种子、本地运行产物 | 3 + 产物 | — | — |
| `scripts/` | 录屏前离线自检脚本 | 1 | 208 | PowerShell |
| 根文件 | README、依赖声明、环境示例、忽略规则 | 6 | — | — |

## 3. 全量文件树（每个文件一句话）

### 3.1 `app/` — 交互入口

```
app/                        # 只有 I/O 和界面，不放业务规则
├── agent_cli.py      113   # 自主 Agent REPL：--offline/--trace/--namespace/--session/--baby，
│                           #   维护跨轮 history，控制命令不进历史
├── streamlit_app.py  256   # 浏览器工作台：文字/录音、草稿审批、对话落盘、按库复用 MCP 读会话
├── cli.py             86   # 旧 Graph 文字 CLI（确定性工作流，保留作对照）
├── rag_lab.py        417   # RAG 控制台：检索诊断 / 门槛扫描 / 语料切片 / 索引状态，四页签只读
└── asr.py             50   # Vosk 离线 WAV 转写；无模型时页面退化为纯文字输入
```

`app/` 没有 `__init__.py`，用 namespace package 直接 `python -m app.xxx` 跑。

### 3.2 `harness/` — 自主 Agent 支架（本项目重点）

```
harness/
├── agent.py          624   # 核心：SYSTEM_PROMPT、Decision/ToolCall 协议、OpenAIClient（真实模型）、
│                           #   RuleClient（离线规则替身）、AutonomousAgent（ReAct 循环、
│                           #   审批状态机、错误回灌重试、上下文装配与观测遮蔽）
├── tools.py          186   # 工具注册表：6 个工具、JSON Schema 校验、read/proposal/commit/undo
│                           #   四级权限、schemas(only=...) 按路由收窄可见性
├── runtime.py        212   # 装配入口 open_harness()：SQLite、MCP 只读会话生命周期、审计、checkpoint、
│                           #   画像、快路由、预算与两个 store，全部在这里接好
├── memory.py          81   # 短期草稿：harness_pending 表的待确认草稿、版本冲突检测
├── audit.py          103   # 写入/撤销审计，与业务写在同一 SQLite 事务；UndoResult
├── tool_scope.py     100   # scope_for(text)：把本轮原话映射成模型可见的工具子集（只省 schema token）
├── fast_route.py      71   # 可选 Jev 指南快路由（guide/other 二分类 hint，默认关闭）
└── __init__.py        12   # 对外只导出 open_harness / AutonomousAgent / ToolRegistry 等
```

### 3.3 `context/` — 上下文工程

```
context/
├── estimate.py        63   # token 上界估算：CJK 1 字 1 token、其余 4 字符 1 token，不引分词器
├── facts.py          170   # 关键事实抽取：数值/时间/类别/模糊限定/否定，用来算「压缩丢没丢信息」
├── budget.py         125   # 预算切分 Plan 与出口复核 enforce()；超限抛 BudgetExceeded，不静默截断
├── compact.py        384   # 抽取式压缩：最近轮保原文 + 中间段按事实密度选句；Seed 支持增量延长
├── pipeline.py       110   # 四段拼装 [system][摘要][最近轮][当前输入]，fixed/current 自算
├── observe.py        268   # 工具观测封顶：clip_payload 按结构截到 320 token、mask_observations 遮蔽旧观测
├── store.py          221   # 两个库两种语义：CompressionStore（可丢摘要）、TurnLog（不可丢对话轮次）
└── __init__.py        58   # 统一导出
```

### 3.4 `rag/` — 唯一检索链路

```
rag/
├── chunking.py       133   # 结构化切片：按小节切、段落回退、重叠窗口、长度封顶、稳定 ID
├── embedding.py      131   # 可插拔向量化：默认 hash 字面向量，可显式切本地 BGE-M3
├── retrieval.py      113   # 混合粗排：BM25 + 向量双路召回，RRF 融合
├── rerank.py         138   # 精排 + 绝对相关性门槛（0.68）决定准入，相对分只排已准入证据
├── store.py          210   # Chroma 持久化、索引指纹、同目录构建/回读锁与旧版本回收
├── invoke.py         201   # KnowledgeInvoker.index/invoke/inspect/close，三态 grounded/no_evidence/unavailable
├── types.py           56   # Chunk / RetrievalHit 内部契约，与 Graph 的 Evidence 解耦
└── __init__.py        28   # 只暴露 KnowledgeInvoker 与数据结构
```

### 3.5 `src/` — 旧工作流与共享基础能力

```
src/
├── paths.py           23   # 项目路径与 data/runtime 校验，MCP 子进程也复用
├── runtime.py         87   # open_runtime()：三个入口共用的模型/存储/检索装配；不含网络搜索
├── graph/                  # 旧 LangGraph 确定性工作流（对照层）
│   ├── state.py      145   #   五层共享状态契约：TurnInput → IntentDecision → Draft → Review → Confirmation
│   ├── nodes.py      261   #   节点实现：接输入、载上下文、规则意图、路由、提案、复核、确认、检索
│   ├── workflow.py   100   #   拓扑：add_node/add_conditional_edges，运行时不把凭证放进状态
│   ├── services.py    30   #   依赖注入容器：FeedingTools + 只读健康顾问
│   ├── __main__.py    12   #   只编译图并打印 Mermaid，不跑业务
│   └── __init__.py     2
├── guardrails/
│   └── policy.py     137   # 确定性护栏：normalize、explicit_amount、should_clarify、validate_draft
├── tools/
│   ├── sqlite_feeding.py 142  # 真实 SQLite 读写：固定参数化 SQL，不暴露给模型
│   ├── mcp_client.py 252      # MCP client：逐次发现；可复用只读会话，授权写入仍用独立进程
│   ├── mcp_server.py  80      # MCP stdio server：发现工具 ≠ 授权
│   ├── contracts.py   35      # 受限业务操作与工具描述的数据契约
│   └── grants.py       9      # 写入凭证只在受信后端签发，模型不持有
├── memory/
│   ├── profile.py     49      # 长期画像：只存用户主动设置的默认奶量，不从单次记录反推
│   └── checkpoint.py  15      # LangGraph 的 SQLite checkpointer 工厂
├── models/
│   └── deepseek.py   129      # 旧链路的 DeepSeek 适配：意图 JSON、无副作用提案 schema、离线替身
├── skills/
│   └── weekly_report.py 44    # 只读周报：读→按自然日聚合→标缺记→给建议
├── agents/
│   ├── main_agent.py   81     # 旧链路主编排：恢复待确认草稿、新一轮先清 checkpoint
│   └── health_advisor.py 70   # 只读顾问：只选已有证据，不让自由生成的医疗结论进输出
├── observability/
│   └── ledger.py     173      # span 账本：固定事件名与数值白名单，禁止序列化状态/原话
├── evals/
│   ├── run.py        271      # 旧 Graph 40 条评估：真实图、MCP、SQLite、Chroma
│   ├── harness_run.py 215     # 自主 harness 40 条评估：独立分母
│   ├── dataset.json            # 旧 Graph 标注集（40 条，dataset_version 1.0）
│   ├── harness_dataset.json    # harness 标注集（40 条，含 guide_min_score=0.68）
│   └── report-template.md      # 评估报告模板（指标口径与必填元数据）
└── （各包 __init__.py，2–6 行，只写包职责，不建库不联网）
```

### 3.6 `tests/` — 全量离线单测（285 项）

```
tests/
├── test_context.py             589 / 73  # 估算、事实抽取、预算、压缩的可断言边界
├── test_harness.py             640 / 31  # 工具契约、SQLite 副作用、确认、错误回灌与循环预算
├── test_harness_capabilities.py 439 / 20 # 本地 MCP 只读复用/重连、顾问隔离、跨进程草稿与默认值
├── test_observe.py             294 / 26  # 截断不破坏结构、标量不改写、遮蔽幂等与如实报错
├── test_jev_route.py           263 / 10  # Jev 快路由：MockTransport 验协议与回退
├── test_streamlit_rag.py       450 / 14  # 页面走 harness：三态标签、审批写入、刷新接续
├── test_context_store.py       223 / 18  # 摘要指纹/延长/饱和，对话库接续与 400 条上限
├── test_tool_scope.py          218 / 19  # 工具子集规则边界 + 紧预算下的实际收益
├── test_rag.py                 372 / 17  # 召回/拒答/出处与故障边界，旧版回收及双进程回读锁
├── test_rag_lab.py             203 / 15  # RAG 控制台：检视明细与只读边界
├── test_text_flow.py           168 /  9  # 旧链路文字流：真实 SQL 副作用 + DeepSeek 契约
├── test_harness_observability.py 152 / 7 # trace 结构、敏感字段隔离、用量只认可控输入
├── test_stage_three.py         113 /  5  # 阶段 3 smoke：stdio 协议、磁盘 checkpoint、画像、Chroma
├── test_support.py             164 / 10  # 临时目录收尾本身：删得掉、GC 不提前删、不误删固定目录或其他进程的活跃目录
├── test_evals.py               119 /  6  # 评估指标与脱敏账本自身的回归
├── test_scaffold.py             52 /  5  # 阶段 1 路由边界，无密钥无网络
└── support.py                   258  —  # 测试专用：TempNamespace / release_chroma / sweep_stale
```

### 3.7 `docs/` — 文档

```
docs/
├── ARCHITECTURE.md            # 分层、两条主数据流、九模块状态矩阵、口径红线
├── PRD.md                     # 需求与设计（含历史决策，历史目标≠当前验收）
├── project-structure.md       # 目录级导航 + 四入口 + 验证边界
├── file-map.md                # ← 本文：逐文件地图
├── interview.md               # 面试讲解稿：逐技术点「为什么需要 / 不用会怎样」
├── interview-scorecard.md     # 评分卡：指标分母、RuleClient/mock/live 边界、禁止话术
├── harness-coverage.md        # 六层架构逐项对照与缺口清单
├── review-closure.md          # 审查问题 → 修复文件 → 证明测试 → 状态
├── pitfalls.md                # 工程踩坑录：现象/根因/处理/谁在守，含未修项
├── eval-results.md            # 旧 Graph 40 条结果
├── harness-eval-results.md    # harness 40 条结果
├── demo-script.md             # 现场六步演示话术与异常处置
├── demo-evidence-20261126.md  # 冻结版运行证据（历史快照，数字不改写）
├── rag-lab.md                 # RAG 控制台用法与四阶段分数说明
├── adr/
│   ├── 0001-tool-calling-over-text-react.md   # 为什么用原生 tool calling
│   ├── 0002-thick-write-thin-read.md          # 为什么写路径厚、读路径薄
│   └── 0003-offline-deterministic-eval.md     # 为什么用确定性离线评估做主判据
└── modules/
    ├── README.md              # 面试导航：九行矩阵、技术栈总表、倒排跳转
    ├── 01-loop.md             # 主循环与审批边界
    ├── 02-routing.md          # Jev 快路由实验
    ├── 03-context.md          # 上下文工程六层 + 观测遮蔽
    ├── 04-tools.md            # 六个工具、四类权限、MCP scope
    ├── 05-memory.md           # 记忆分层与缺口
    ├── 06-rag.md              # 检索链路参数与三态
    ├── 07-guardrails.md       # 拒绝推断、双签名、injection 缺口
    ├── 08-observability.md    # span 清单与成本口径
    └── 09-eval.md             # 两套分母与断言维度
```

### 3.8 `data/`、`scripts/` 与根文件

```
data/
├── guides/
│   ├── README.md              # 语料来源与使用限制（NHS 两份公开指南的中文短摘要）
│   └── nhs.json               # 2 篇文档 / 4 个小节，供检索演示
├── mock/seed.json             # 合成种子：1 个画像 + 1 条记录，synthetic=true
└── runtime/                   # 全部为运行产物，已被 .gitignore 忽略（见 §7）

scripts/
└── verify_interview_demo.ps1  # 录屏前自检 208 行：复制源码到临时目录→算快照 SHA→
                               #   跑全量单测→跑 harness 评估→CLI 七步状态链→导出证据 JSON

.env.example                   # DeepSeek 密钥/模型名 + 本地库路径示例，复制为 .env 才生效
.gitignore                     # 排除 .venv、.env、data/runtime、*.sqlite3、录音、编辑器目录
.streamlit/config.toml         # 页面主题（浅色）、只绑 127.0.0.1、上传上限 2MB
requirements.in                # 直接依赖：langgraph、openai、mcp、chromadb、streamlit、vosk…
requirements.txt               # 按 CPython 3.12 / Windows 解析后的锁定版本
README.md                      # 总览、启动命令、技术口径、未验证边界
```

## 4. 依赖方向（谁调谁）

看这张表比逐个翻 import 快。**箭头只表示「上层依赖下层」，反向不存在**。

| 模块 | 依赖 | 被谁依赖 |
| --- | --- | --- |
| `app/` | `harness`、`src.runtime`、`src.memory.profile`、`src.observability.ledger` | 无（最外层） |
| `harness/agent.py` | `context`（装配/压缩/遮蔽）、`src.graph.state`、`openai` | `harness/runtime`、`app/` |
| `harness/runtime.py` | `harness/*`、`context`、`rag`、`src.guardrails`、`src.memory`、`src.tools.mcp_client`、`src.skills` | `app/`、`tests/` |
| `harness/tools.py` | `rag`、`src.agents.health_advisor`、`src.graph.state`、`src.observability.ledger` | `harness/runtime`、`harness/agent` |
| `harness/audit.py` | `src.tools.sqlite_feeding`、`src.memory.profile`、`harness/memory` | `harness/runtime` |
| `context/` | 只依赖标准库 | `harness/agent`、`harness/runtime` |
| `rag/` | 标准库 + `chromadb`（只在 `store.py::_get_client` 里懒加载） | 四个入口全部（唯一检索链路） |
| `src/graph/` | `src/guardrails`、`src/tools`、`src/skills`、`src/agents`、`src/memory` | 旧 Graph CLI 与 `src.evals.run` |
| `src/models/deepseek.py` | `openai` | 旧 Graph 链路 |
| `src/observability/ledger.py` | 只依赖标准库 | 所有链路（span 白名单是硬校验） |

三条边界，改代码时别破坏（靠约定维持，目前**没有测试强制**——这是可补的一条）：

1. **`context/` 不许 import `harness/`**：上下文工程只做纯函数与 SQLite，能被单独测。
2. **`rag/` 不许 import `src/graph/`**：内部契约是 `rag/types.py`，跨边界处才转换成 Graph 的 `Evidence`。
3. **模型永远看不到 `src/tools/sqlite_feeding.py`**：它只出现在宿主侧；模型只能拿到 `harness/tools.py` 里的六个工具。

## 5. 文件 ↔ 测试对照

改完某个文件，跑哪几个测试最省时间：

| 改动文件 | 必跑测试 |
| --- | --- |
| `harness/agent.py` | `test_harness`、`test_harness_observability`、`test_tool_scope`、`test_observe` |
| `harness/tools.py` | `test_harness`、`test_harness_capabilities` |
| `harness/runtime.py` | `test_harness_capabilities`、`test_streamlit_rag` |
| `harness/audit.py`、`harness/memory.py` | `test_harness`、`test_harness_capabilities` |
| `context/*` | `test_context`、`test_context_store`、`test_observe` |
| `rag/*` | `test_rag`、`test_rag_lab`、`test_stage_three` |
| `src/guardrails/policy.py` | `test_text_flow`、`test_scaffold`、`test_harness` |
| `src/observability/ledger.py` | `test_evals`、`test_harness_observability` |
| `src/evals/*` | `test_evals`（慢，跑一次即可） |
| `app/streamlit_app.py` | `test_streamlit_rag` |
| `app/agent_cli.py`、`scripts/*.ps1` | 没有单测，靠 `verify_interview_demo.ps1` 的 CLI 七步链 |

## 6. 倒排表：我想改 X，该动哪个文件

| 我想…… | 去这里 |
| --- | --- |
| 改系统提示词 / 加一条行为约束 | `harness/agent.py` 的 `SYSTEM_PROMPT` |
| 加一个新工具 | `harness/tools.py::build_default_registry`，再在 `tool_scope.py` 加关键字 |
| 改写入前的校验规则 | `src/guardrails/policy.py::validate_draft`（两条链路共用） |
| 改数据库表结构 / 加字段 | `src/tools/sqlite_feeding.py`（业务表）、`harness/audit.py`（审计）、`harness/memory.py`（草稿） |
| 调预算、留多少给输出 | `context/budget.py` 的 `Budget(total, reserve_output)` |
| 调压缩强度、留几轮原文 | `context/compact.py` 的 `KEEP_RECENT_TURNS`、`SUMMARY_SHARE` |
| 调单条工具结果的 token 上限 | `context/observe.py` 的 `OBSERVATION_TOKENS` |
| 改检索门槛、切片长度 | `rag/rerank.py` 的 `DEFAULT_LEXICAL_THRESHOLD`、`rag/chunking.py` |
| 换向量后端 | `rag/embedding.py::get_embedding_backend` |
| 改页面布局 / 按钮 | `app/streamlit_app.py::view` |
| 加一个 trace 事件 | `src/observability/ledger.py` 的 `NAMES`（**不登记会直接抛 ValueError**） |
| 加一条评估用例 | `src/evals/harness_dataset.json` |
| 改自检步骤 | `scripts/verify_interview_demo.ps1` 的 `cases` 元组 |
| 改端口 / 主题 | `.streamlit/config.toml` |
| 换模型 | `.env` 的 `DEEPSEEK_MODEL`（默认 `deepseek-v4-flash`） |

## 7. `data/runtime/` 里会生成什么

这个目录被 `.gitignore` 整体忽略，删掉不影响版本库，但**不同文件的可删性完全不同**：

| 产物 | 是什么 | 能不能删 |
| --- | --- | --- |
| `offline-records.sqlite3`、`offline-checkpoints.sqlite3`、`offline-profiles.sqlite3` | 旧 Graph 的记录/草稿/画像 | 可删（会丢演示数据） |
| `harness-{mode}-records.sqlite3` | 自主链路的记录 + 审计 + 待确认草稿 | 可删（会丢记录与审计） |
| `harness-{mode}-context.sqlite3` | 按会话的压缩摘要 | 可删，删了只回到整段重算 |
| `harness-{mode}-dialog.sqlite3` | 页面会话的对话轮次 | **慎删**，删了这段对话就没了 |
| `chroma/` | Chroma 本地索引 | 可删，下次启动重建 |
| `vosk-model-small-cn-0.22/` | 离线 ASR 模型（66MB） | 别删，删了语音输入不可用 |
| `demo-<token>/` | 自检脚本产物：源码快照、单测日志、`cli-checks.json` | 可删；被文档引用的那个别删 |
| `eval/`、`harness-eval-final.json` | 两套评估报告与 trace | 被文档引用，别删 |
| `capabilities-*`、`eval-*`、`harness-test-*`、`qa-*`、`web-*` | 测试临时 namespace | 只清扫能确认所属进程已退出的受管目录 |

**2026-12-01 清过一轮并已修根因**：清前 844MB / 1750 项（`harness-test-*` 678、`capabilities-*` 510、`jev-*` 251、`eval-*` 139、`harness-eval-*` 103、`qa-*` 39、`web-rag-*` 12、`web-harness-*` 4，另有 `ctx-*`、`demo-*` 与 10 个同名评估 JSON 副本），按前缀删掉 **1712 项、745.8MB**，保留 9 项被文档引用或不可再生的产物。

之后把「跑一轮测试就长几十个目录」这件事修掉了：`tests/support.py` 提供 `temp_namespace()`，收尾时先 `release_chroma()` 按路径停掉 Chroma 的共享 system、再 `gc.collect()`、再带重试地 `remove_tree()`；另有两道兜底——每个进程首次在项目 `data/runtime` 创建临时目录前，`sweep_stale()` 只清理由测试管理、目录名携带 PID 且操作系统能确认所属进程已退出的遗留目录；活跃、无归属标记或状态不明的目录都保留。`atexit` 仅对本进程登记且尚未删掉的目录再试一次。**验收：连续跑四轮全量，`data/runtime` 稳定在 11 项 / 71MB，残留 0。**

顺带修掉一个隐蔽竞态：`TemporaryDirectory.__del__` 会在对象被回收时删目录，而测试里常见写法是 `tmp = self.enterContext(TemporaryDirectory(...))` 只取 `.name` 就丢引用——目录可能在测试体跑到一半时被删，Chroma 随后报 `Error creating hnsw segment reader: Nothing found on disk`。`TempNamespace` 没有 `__del__`，删除只发生在显式 `cleanup()`，这条 Flake 也就没了。

## 8. 不用看的目录

| 目录 | 原因 |
| --- | --- |
| `.venv/` | 项目虚拟环境（依赖已锁定在 `requirements.txt`） |
| `.python/`、`.uv-cache/` | 包管理器缓存 |
| `.git/` | 版本库 |
| `.taste-skill/` | 本地设计检查的临时目录，已被忽略 |
| `**/__pycache__/` | 字节码缓存 |

## 9. 维护这份文档的约定

新增或删除文件时，**同一批改动里**要同步三处，否则这份地图就会开始骗人：

1. 本文 §3 对应目录块（加一行，写清职责与行数）；
2. [project-structure.md](project-structure.md) 对应小节；
3. §5 的文件↔测试对照（如果新增了测试文件）。

行数不必每次精确到个位——大致量级对了就够用，写死精确行数反而会让文档频繁过期。
