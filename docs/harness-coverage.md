# Harness 六层覆盖对照

> 用途：把当前项目与文章中的 Agent Harness 定义逐项对齐。本文是**能力边界说明**，不是新功能验收。源文件以 `harness/`、`rag/`、`src/` 和两套评估为准；指标口径见 [面试评分卡](interview-scorecard.md)，审查问题闭合见 [闭环表](review-closure.md)。

## 总体判断

当前项目已经实现了一个本地 Harness 骨架，但**不是文章意义上的完整企业级 Harness**。

准确定位是：

> **中偏厚、写路径厚、读路径薄的本地 Harness。**
>
> 模型/规则替身负责提出工具调用；宿主掌握工具执行、批准、撤销、状态、审计和 trace。写路径刻意硬编码，保障安全；读路径保留工具选择空间，但当前默认用 RuleClient 验证，真实模型能力上限尚未验证。

架构上符合「智能体 = 模型 + Harness」：模型适配器在 `harness/agent.py`，Harness 控制层在同一目录的工具、状态、审计与运行时装配中。证据上要注意：默认离线跑的是 `RuleClient`，真实 DeepSeek live 未验证，因此 40/40 不是模型准确率。

---

## 六层逐层对照

| 文章层级 | 文章要求 | 当前实现 | 状态 | 关键边界 |
|---|---|---|---|---|
| 1. 执行循环与任务编排 | 思考-行动-观察闭环，复杂任务拆解，子智能体调度 | `harness/agent.py::_run_model` 实现多轮工具循环，最多 6 轮、单批最多 8 次、跨轮累计最多 12 次；60 秒后不再派发新调用；工具结果回灌下一轮 | **部分实现** | 有循环，无 planner、任务图、依赖管理；健康顾问是同步单节点能力隔离，不是被调度的多智能体 |
| 2. 上下文管理 | 动态组装、摘要压缩、观察遮蔽 | `context/` 全流程接入主循环：预算分配、抽取式压缩、四段拼装、出口复核、摘要与对话轮次按会话落盘；CLI 与 Streamlit 都维护跨轮历史，页面刷新后从对话库接续；工具 schema 按路由收窄；工具观测进上下文前按结构截到 320 token，超预算时遮蔽旧观测 | **较完整** | 遮蔽按条数（最近 2 条）而不按重要性；截断上限是常量、不随预算缩放；现有观测主要是一行统计与短目录，这两条实测收益接近 0；对话库只保留最近 400 条消息，更早的轮次会真的忘掉 |
| 3. 工具编排与执行环境 | 精简工具、输出格式化、环境隔离 | `harness/tools.py` 注册 7 个工具（模型可见 5 个），模型只看到 read/proposal；schema 严格校验；namespace/session 隔离 SQLite，知识页共享只读本地 Wiki；工具返回按结构封顶（保首尾、标 `truncated`、标量不改） | **较完整** | 工具权限和输出格式化较好；没有容器/OS 沙箱；截断只作用于进模型的观测，不改回给用户的工具正文 |
| 4. 状态与记忆 | 工作记忆、会话记忆、长期记忆、交接班 | run 内 messages/steps；checkpoint 保存 pending draft；页面对话历史另存对话库（最近 400 条消息）；命名会话恢复；15 分钟 TTL；按宝宝保存已确认默认奶量 | **较完整** | 「交接班」恢复了草稿与页面聊天历史，但不恢复授权；CLI 的对话不落盘；长期画像目前只有一个字段 |
| 5. 安全护栏与权限治理 | 最小权限、资源熔断、输入输出审查、人机回环 | commit/undo 不暴露给模型；版本 CAS、baby/session 隔离、审计、undo、schema 校验、原话核对、trace 脱敏、显式确认 | **最扎实** | 有轮次/调用数/TTL/超时上限；没有 token/费用预算熔断，也没有通用 prompt injection 检测 |
| 6. 可观测性与评估 | 全链路追踪、黑匣子、耗时、算力、错误、基准测试 | `src/observability/ledger.py` 有 span、parent、round、layer、status/code、duration、usage；两套 40 条离线评估；脱敏 trace | **部分到较完整** | 本地 trace 故意不记录正文和业务值，不是完整黑匣子；评估是合成开发回归，不是线上/真实用户/人工依据审阅 |

---

## 前馈与反馈

### 前馈控制：已建立

执行前边界主要由以下机制提供：

- `SYSTEM_PROMPT` 限定模型只做 proposal/read；
- `MODEL_KINDS` 让模型只看 read/proposal 工具；
- schema 校验 required / type / enum / additionalProperties；
- 整批权限预检：一个越权调用拒绝整批；
- 写前原话核对：模型参数必须与用户原话一致；
- 业务范围护栏：单位、整数、1–500 mL、笔记长度；
- draft version、baby_id、session 绑定；
- RAG 阈值启动校验、最大轮数、最大调用数、TTL、HTTP 超时。

### 反馈控制：已闭环（有界）

已有反馈：

- 工具结果作为 observation 回灌下一轮；
- **可修正失败的错误回灌**：`invalid_arguments`、`draft_mismatch` 这类模型参数可修正的失败，会把固定错误码 + 固定提示作为 tool 消息回灌给模型一次，让其重试；重试仅一次，仍失败即终止；
- `verified_read` 守门，无核验结果不展示模型话术；
- 冲突/过期后重载数据库真源；
- 审计 + undo 形成事后纠错；
- no_evidence 拒答，unavailable 单独提示；
- 评估失败案例回灌修复。

回灌的安全边界（`harness/agent.py` 的 `RETRYABLE_CODES`、`_RETRY_HINT`）：

- 只回灌固定 code 与固定提示，不含原话、业务值、工具参数、异常正文或身份；
- 基础设施故障（`tool_failed`、`guides_unavailable`）、权限、撤销、无证据等终态不重试；
- RuleClient 是确定性替身、无自我修正能力，不参与重试；只有显式开启 `retry_on_tool_error` 的 client 才回灌；
- 重试不暴露 `commit_record`/`undo_last` 工具，也不触碰宿主审批与事务；
- 回灌记入 `harness_tool_feedback` span，可脱敏观测。

剩余缺口：

> 回灌只覆盖「模型参数可修正」的两类错误，不是通用的语法检查 / 自动测试闭环。

---

## 概念边界对应

| 文章概念 | 当前项目对应 |
|---|---|
| 普通聊天窗口 | `app/agent_cli.py` 和 Streamlit 只是入口，工具循环、审批与上下文都在 `harness/` 与 `context/`；UI 层不实现 Agent 逻辑 |
| 提示词/上下文工程 | system prompt、顾问 prompt、Jev criteria、RAG 注入；`context/` 的预算、压缩、拼装已接进 CLI 与 Streamlit 的主循环 |
| Harness 工程 | `harness/agent.py`、`tools.py`、`runtime.py`、`memory.py`、`audit.py`、`fast_route.py` |
| 开发框架/脚手架 | `src/graph/` 是旧确定性工作流与对照层；`rag/` 是知识基础设施；`.venv`、SQLite 是运行存储；当前 Wiki 不启动 Chroma |

---

## 面试准确说法

| 主题 | 建议说法 |
|---|---|
| 模型与 Harness | “架构上模型/Harness 分离，但当前离线证据用的是 RuleClient，真实 DeepSeek live 未验证。” |
| 写路径 | “写路径故意做厚：宿主状态机、版本 CAS、原话核对、范围校验、审计撤销都在代码里。” |
| 读路径 | “读路径相对薄：只给工具 schema，让模型/规则替身选择工具，但必须有工具证据才能回答。” |
| 反馈闭环 | “工具失败分两类：参数可修正的回灌脱敏错误码让模型重试一次，基础设施故障直接终态；回灌不携带原文或业务值，也不扩大写入权限。” |
| Jev | “Jev 是白名单触发的 guide/other 二分类 hint 实验，不是完整意图识别，也不是生产路由器。” |
| 指标 | “75/75 是工具路由代理，0/13 是事实错配代理，P50/P95 是本机观测，不是 SLO。” |
| 子智能体 | “健康顾问是能力隔离的同步证据筛选器，不是任务调度型 Sub-agent。” |

---

## 下一步优先级

1. 真实 DeepSeek live 合成烟测，补上「模型能力上限」这半边证据。
2. 明确 planner/sub-agent 边界，或做一层显式子任务契约。
3. 把反馈闭环扩展为通用校验回灌（如语法检查、自动测试结果回灌），而不只覆盖参数错误。
4. 补 token/费用预算熔断，并在文档中说明没有容器沙箱。
