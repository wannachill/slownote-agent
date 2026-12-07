# 2026-11-26 代码审查问题闭环表

> 2026-12-07 Wiki 迁移说明：下文的 Chroma、向量门槛、旧工具名与性能数字属于迁移前记录，不代表当前实现。当前指南使用两步本地 Wiki 导航，详见 [06 · 本地 Wiki 导航](modules/06-wiki.md)；历史指标不回填为 Wiki 效果，真实 DeepSeek live 仍未验证。

> 对 2026-11-26 代码审查提出的 15 项问题逐条核验。原始诊断报告未纳入版本库，其结论已整合进本表与 [Harness 覆盖对照](harness-coverage.md)。状态描述当前工作树和已有离线证据，不代表生产验收；“明确不修”表示原建议中有意不照搬的方向，并非忽略风险。本轮只整理文档，不变更实现。

| # | 原诊断问题 | 修复文件 | 修复方式 / 当前证据 | 证明测试或证据 | 当前状态 |
|---:|---|---|---|---|---|
| 1 | 写入确认缺用户批准绑定 | `harness/agent.py`, `harness/memory.py`, `harness/runtime.py` | 确认由宿主状态机处理，绑定命名会话、baby、草稿版本；CAS 消费草稿并与记录/审计事务协调。模型不暴露 commit。 | `tests/test_harness.py::test_wrong_version_wrong_baby_replay_and_expiration`；`tests/test_harness_capabilities.py::test_concurrent_confirmation_has_one_commit_and_loser_recovers` | 已修 |
| 2 | 工具权限分级与身份/撤销作用域 | `harness/agent.py`, `harness/tools.py`, `harness/runtime.py`, `harness/audit.py` | read/proposal 面向模型；commit/undo 由宿主处理；宝宝及命名会话由宿主注入和校验。 | `tests/test_harness.py::test_model_cannot_commit_or_undo_before_or_after_proposal`；`tests/test_harness_capabilities.py::test_undo_is_scoped_to_named_session_even_for_same_baby` | 已修 |
| 3 | 审计、撤销原子性与幂等 | `harness/runtime.py`, `harness/audit.py` | 本地 SQLite 事务保存记录与审计；undo 标记审计撤销并回滚业务有效态；限定到当前授权的会话/宝宝目标。 | `tests/test_harness.py::test_audit_and_undo_failures_roll_back_and_log_without_payload`；`tests/test_harness_capabilities.py::test_undo_is_scoped_to_named_session_even_for_same_baby` | 已修 |
| 4 | schema 校验不足、提案可能偏离原话 | `harness/tools.py`, `harness/runtime.py`, `harness/agent.py` | 结构化 schema 校验 required/type/enum/额外字段；再做业务范围和原话槽位核对；异常值不提交。 | `tests/test_harness.py::test_bare_schema_rejects_unknown_fields_and_numeric_enums_distinguish_bools`；`test_valid_shape_cannot_override_quantity_from_user`；异常值零副作用回归 | 已修 |
| 5 | RuleClient 路由误判及模型能力口径 | `harness/agent.py`, `harness/fast_route.py` | RuleClient 明确是离线确定性替身；受限句式与安全澄清；Jev 只对白名单合成问句给 guide/other hint。 | `tests/test_harness.py::test_h03_accepts_only_the_bounded_record_sentence`；`tests/test_jev_route.py`；`docs/harness-eval-results.md` | 部分修：离线路径通过；真实用户话术覆盖和 live 模型路由未验证 |
| 6 | OpenAI 兼容在线适配未经 live 证明 | `harness/agent.py`, `tests/test_harness.py` | SDK 调用使用 mock transport 验证协议与错误响应；不声称真实模型已验证。 | `test_mock_wire_tool_call_and_tool_result_roundtrip`；`test_mock_invalid_protocol_rejects_before_execution_and_trace_is_redacted` | 部分修：协议 mock 已测；DeepSeek live 明确未验证 |
| 7 | 查询/时间/周报口径不完整 | `harness/runtime.py`, `harness/tools.py`, `src/skills/weekly_report.py` | 上海时区自然日；harness 查询和周报以本地记录为据，周报限定最近七个已结束自然日并标注覆盖/趋势边界。 | `tests/test_harness.py::test_shanghai_date_at_utc_midnight_boundary_and_minute_precision`；`tests/test_harness_capabilities.py::test_real_mcp_weekly_skill_compares_only_covered_weeks_and_is_baby_scoped` | 已修（演示口径内） |
| 8 | 两层记忆与双入口状态隔离 | `harness/memory.py`, `harness/agent.py`, `harness/runtime.py`, `app/streamlit_app.py` | harness checkpoint 按命名会话与宝宝作用域恢复草稿，恢复需重新预览；长期画像保存已确认默认值。Streamlit 仍属旧 Graph 工作流。 | `test_checkpoint_resume_requires_repreview_and_is_session_and_baby_scoped`；`test_confirmed_profile_is_per_baby_persistent_and_does_not_override_explicit_amounts`；`docs/PRD.md §0.1` | 部分修：各入口未合并成统一执行/审计服务，按设计保持隔离 |
| 9 | 顾问边界、拒答需宿主强制 | `harness/agent.py`, `harness/tools.py`, `src/agents/health_advisor.py`, `rag/invoke.py` | 检索返回 grounded/no_evidence/unavailable 三态；顾问只据候选证据输出引用，不接记录工具。 | `tests/test_harness_capabilities.py::test_advisor_mock_uses_separate_prompt_no_tools_and_only_grounded_citations`；`tests/test_rag.py`；`docs/harness-eval-results.md` | 部分修：离线证据边界有测；不是临床建议，也不等同医疗验证 |
| 10 | RAG 阈值与基础设施故障混淆 | `rag/rerank.py`, `rag/invoke.py`, `harness/runtime.py` | 服务端词面绝对阈值默认 0.68，可配置；非法值配置错误与无证据、设施不可用分开返回。 | `tests/test_harness.py::test_invalid_lexical_threshold_fails_before_initialization`；`test_zero_lexical_threshold_does_not_admit_zero_evidence`；`tests/test_rag.py::test_absolute_threshold_is_configurable_not_candidate_normalization` | 部分修：实现与合成回归已覆盖；0.68 不是独立留出集校准值 |
| 11 | RAG 索引/向量对齐和离线复现 | `rag/store.py`, `rag/embedding.py`, `rag/retrieval.py`, `rag/rerank.py` | 按 ID/维度校验索引数据；区分 hash 与显式本地 BGE 后端；Chroma 持久化，粗排在 Python。已定位临时目录提前清理和句柄泄漏两类触发因素。冻结演示里同快照复跑通过的报错仍待归因。 | `tests/test_rag.py` 索引隔离、向量配对与异常测试；`docs/demo-evidence-20261126.md` 的同快照复跑记录 | 部分修：可复现回归已过；冻结演示那次 HNSW 报错的根因和真实权重表现仍待验证 |
| 12 | 小语料被误读为 Wiki/全量知识库 | `data/guides/*.json`, `README.md`, `docs/PRD.md` | 文档限定为两份指南、四小节和少量审核摘要；Markdown 是导入能力，没有 Wiki 编译产物。 | `README.md` 语料说明；`docs/harness-eval-results.md` 证据范围 | 已修（口径）；知识覆盖仍有限 |
| 13 | MCP 发现/授权与本地事务边界 | `harness/runtime.py`, `src/tools/mcp_client.py`, `README.md`, `docs/demo-script.md` | MCP 用于相应入口的工具协议调用；自主 harness 通过 MCP 读工具，批准写入/撤销由本地 SQLite 宿主事务执行；grant 不等于用户批准。 | harness 事务测试；`docs/demo-evidence-20261126.md` 状态链；入口对照文档 | 部分修：旧 Graph 与 harness 写入拓扑不同，不能概括成统一 MCP 写路径 |
| 14 | 测试与评估分母、异常副作用核验 | `tests/test_harness.py`, `tests/test_harness_capabilities.py`, `src/evals/harness_run.py`, `src/evals/run.py` | 两套独立评估；harness 对逐轮路由、状态和 SQLite/审计副作用断言，异常/未确认/并发和协议错误有专项回归。 | `docs/eval-results.md`；`docs/harness-eval-results.md`；`docs/demo-evidence-20261126.md`（91 tests、40/40） | 已修（当前合成回归范围内） |
| 15 | trace 脱敏、观测与文档状态混杂 | `harness/agent.py`, `harness/runtime.py`, `src/observability/ledger.py`, `README.md`, `docs/PRD.md`, `docs/interview.md` | harness trace 采用字段白名单；区分业务回显、审计与 trace；按入口分别说明评估和未验证边界。 | `test_mock_invalid_protocol_rejects_before_execution_and_trace_is_redacted`；`tests/test_harness_observability.py`；`docs/demo-evidence-20261126.md` | 部分修：本地脱敏 trace 已覆盖；远程 LangSmith 未启用，跨入口观测未统一 |

## 当前明确保留的边界

- 不合并旧 Graph 与 harness：入口、执行机制、分母不同；Streamlit AppTest 单独报告。
- 不把 RuleClient 或 mock 运输层当成真实模型验证；DeepSeek live 仍未验证。
- 不声称已有完整 Wiki、生产身份认证、统一多入口审计或医疗安全认证。
- 本表状态是本地项目证据整理，不是新的测试执行记录；测试证据引用原报告/用例名，未在本次文档任务中重跑。
