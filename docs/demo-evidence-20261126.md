# 冻结版离线 CLI 演示证据（2026-11-26）

> **当前工作树提示：** 本文是 2026-11-26 的历史冻结快照，下方 stdout、测试数（91）和快照 SHA 均对应那一版源码，不应改写。此后工作树继续演进：错误回灌与有界重试（`harness/agent.py` 的 `RETRYABLE_CODES` / `_RETRY_HINT`，6 项 `ToolFeedbackLoopTests`）、上下文工程六层（`context/`）、工具子集路由、页面会话落盘、观察遮蔽与工具返回截断、一次 trace 白名单补登记（`harness_tool_feedback` 未注册会让「带 `--trace` + 一次参数回灌」直接抛 `unknown trace event`，已修并加回归），以及测试临时目录的收尾改造（`tests/support.py`，跑完不再在 `data/runtime` 留几十个目录）。**截至 2026-12-01 自检：`Ran 264 tests … OK`、harness eval 40/40、CLI 七步状态链全绿，快照 SHA-256 `bc170870…`**，输出在 `data/runtime/demo-aa6f5e79cca1/`（运行时产物，不入 Git）。重跑时以实际 stdout 为准，不要引用本冻结数字当作当前结果。

- **生成时间：** `2026-11-26T17:51:57+08:00`（北京时间）。
- **代码状态：** Git HEAD `90a955b` 加本地未提交的冻结工作树，包含 Streamlit 新 RAG 后续补丁和 Jev 合成问句白名单。自检执行的源码、测试、语料和脚本快照 SHA-256：`89b8fa688c2a96ca7cf8d3966328e4a49323a4ca4511e8c6e8b60e7de09b4c43`。这不是提交哈希。
- **证据范围：** `scripts/verify_interview_demo.ps1` 在新建的 `data/runtime/demo-*` 源码副本运行，使用独立 namespace、session、baby 和合成输入。脚本阻止外部网络请求；未读取真实 `.env` 或覆盖已有运行报告。

## 自检实际 stdout

```text
[setup] evidence: data/runtime/demo-660ebe23641e/cli-checks.json
[setup] snapshot SHA-256: 89b8fa688c2a96ca7cf8d3966328e4a49323a4ca4511e8c6e8b60e7de09b4c43
[unittest] Ran 91 tests in 67.021s; OK
[harness eval] 40/40; Failed cases: none; model requests: 0
[CLI initial] 0/0/0/0
[CLI proposal] propose_record/ok; 0/0/1/0
[CLI preview] harness_turn/needs_confirmation; 0/0/1/0
[CLI confirm] commit_record/ok; 1/1/0/0
[CLI query] query_records/ok; 1/1/0/0
[CLI undo] undo_last/ok; 0/1/0/1
[CLI grounded] retrieve_guide/grounded; 0/1/0/1
[CLI no_evidence] retrieve_guide/no_evidence; 0/1/0/1
[evidence] generated: 2026-11-26T17:51:57+08:00
[PASS] Offline interview preflight complete.
```

## SQLite 状态核验

计数取自该次 `cli-checks.json`，由脚本在每轮回显后只读核对；列顺序为**有效记录 / 审计 / 待确认 / 已撤销**。

| 步骤 | 输入类别 | 有效记录数 | 审计数 | 待确认数 | 已撤销数 | 结论 |
|---|---|---:|---:|---:|---:|---|
| 初始 | 尚未输入 | 0 | 0 | 0 | 0 | 全新库 |
| 提案后 | 合成喂养提案 | 0 | 0 | 1 | 0 | 草稿待确认，无业务写入 |
| `/草稿` 后 | 只读重看 | 0 | 0 | 1 | 0 | 回显同一版本，仍待确认 |
| 确认后 | 明确确认 | 1 | 1 | 0 | 0 | 记录和审计落库，草稿消费 |
| 查询后 | 本地统计查询 | 1 | 1 | 0 | 0 | 读取已写记录，状态不变 |
| 撤销后 | 同命名会话撤销 | 0 | 1 | 0 | 1 | 有效记录回滚，审计保留 |
| 有据问答后 | 辅食开始时间 | 0 | 1 | 0 | 1 | 验证了章节定位和摘要，状态不变 |
| 无据拒答后 | 域外问题 | 0 | 1 | 0 | 1 | 拒答，无引用、无写入 |

## 普通业务回显

仅摘录 `cli-checks.json` 中脚本实际匹配到的普通回显文本；不附上原始输入、业务数值或身份。

| 步骤 | CLI 原文片段 |
|---|---|
| 提案后 | `草稿：` |
| `/草稿` 后 | `尚未写入` |
| 确认后 | `写入审计` |
| 查询后 | `次喂养，合计` |
| 撤销后 | `已撤销本会话` |
| 有据问答后 | `When to start introducing solid foods` |
| 无据拒答后 | `没有足够依据` |

## 脱敏 trace

仅摘录同一文件中的 `trace_excerpt`；脚本从 CLI 的 `trace >` JSON 中挑出 `name`、`status`、`code`。这不是普通业务回显，也不包含完整 trace。

| 步骤 | Trace 白名单字段（实际值） |
|---|---|
| 提案后 | `name=propose_record`, `status=ok`, `code=ok` |
| `/草稿` 后 | `name=harness_turn`, `status=interrupted`, `code=needs_confirmation` |
| 确认后 | `name=commit_record`, `status=ok`, `code=ok` |
| 查询后 | `name=query_records`, `status=ok`, `code=ok` |
| 撤销后 | `name=undo_last`, `status=ok`, `code=ok` |
| 有据问答后 | `name=retrieve_guide`, `status=ok`, `code=grounded` |
| 无据拒答后 | `name=retrieve_guide`, `status=refused`, `code=no_evidence` |

## 证据边界

- 自主 CLI 的 harness 评估为独立合成用例 40/40；旧 Graph CLI 在本记录写作时仍用 legacy `src.rag`，由另一套 40 条评估覆盖（2026-11-30 起四入口已共用同一套 `rag/`，旧 Graph 40 条在统一检索下重跑仍为 40/40）。Streamlit 的检索由离线 AppTest 验证，不计入任何一套 40 条。指南的结构化 `source_id` 由 harness H-36 校验，离线 CLI 自检核对章节定位与摘要。
- Jev 是默认关闭的可选实验，仅可发送预置合成问句。本次 CLI 自检未启用 Jev；测试中的 Jev 和 DeepSeek 均用 mock transport。真实 Jev 调用、准确率、成本、提速，以及 DeepSeek live、真实 ASR 和可选 BGE-M3 / Cross-Encoder 权重效果仍未验证。
- 测试耗时是这次本机观测；评估报告中的 P50/P95 也是本机单次观测，不是 SLO。运行产物均在 Git 忽略的 `data/runtime` 下，不复制运行库或完整日志到证据文档。

首次自检在既有 Chroma 多索引测试中出现一次 `Error creating hnsw segment reader: Nothing found on disk`；相同快照的独立全量测试和重新自检均通过。未跳过或放宽测试，也未改索引行为；上方只引用通过那次的实际输出。
