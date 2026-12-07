# 06 · 本地 Wiki 导航

> **状态：当前指南实现** ｜ 代码：`rag/wiki.py`、`scripts/build_wiki.py`、`scripts/lint_wiki.py` ｜ 验证：`tests/test_wiki.py`、`tests/test_rag_lab.py`

## 0. 速览

```text
data/guides/nhs.json（只读 raw）
  → scripts/build_wiki.py（确定性编译，不调模型）
  → data/guides/wiki/{页面.md, index.md}
  → list_guide_pages（先读短目录）
  → read_guide_page（按 page_id / section 下钻）
  → 原文节 + source_id / citation / locator / excerpt
```

目录缺失时，目录工具会扫描页面并记录一条 warning；编译器 `--check` 与 `scripts/lint_wiki.py` 用于发现生成物和 raw 语料不同步。所有运行时、编译和评测页面加载都走 `rag.wiki.load_pages()`，section 的 evidence ID 也由同一处生成。

当前模型可见的知识工具是 `list_guide_pages` 与 `read_guide_page`。目录只负责导航，读页工具校验当前轮确实先列过目录，再返回整页或指定节。只有页面内容能支持本轮问题时才形成 evidence；知识顾问只使用本轮问题和页面证据。输出是基于本地中文摘要整理的内容，不是 NHS 网页原文引语，也不是个体化医疗判断。

## 1. 参考映射

| 参考 | 借鉴 | 不照搬 / 适配理由 |
|---|---|---|
| Karpathy · LLM Knowledge Base gist | raw 只读、Wiki 编译产物、schema 三层；先看 index 再读详情；用 lint 做体检 | 不用 LLM 编译：raw 只有 2 篇、4 节，内容已结构化；确定性脚本无需模型、结果可 diff、支持 `--check`。Karpathy 提到的 index 适用规模约为百个来源、数百页；本项目远小于该上限。 |
| llms.txt v2（llmstxt.org） | H1、blockquote、H2 分组和项目符号链接目录形状 | 链接是本地相对 `.md` 路径，并额外给工具使用的 `page_id`，不是 URL 发现协议。 |
| Anthropic Agent Skills | 两级渐进披露：短目录常驻上下文，按需读页面；引用只下钻一层 | 不做第三级引用：目前只有 2 页、4 节，页面内不再嵌套引用文件。 |
| llm-wiki skill v3（反例） | 用作复杂度对照 | 不照搬 FastEmbed、sqlite-vec、BM25、RRF 组合；四节小语料上它增加维护面，没有已验证的质量收益。 |

## 2. 为什么退掉向量 RAG

raw 语料包含 **2 篇指南、4 节、summary 合计 190 个字符**。退休前 Git 版本 `450ab40` 中，向量 RAG 的 8 个实现文件合计 **869 行**；当时 `rag/` 另含 Wiki 加载器，整个目录为 1,109 行。当前 `rag/` 收敛到 2 个文件、**297 行**，只保留 Wiki 数据契约与加载/证据逻辑。

测试数字需要区分口径：退休前 `tests/test_rag.py` 有 20 个测试方法、`tests/test_rag_lab.py` 有 15 个，合计 35 个直接模块用例；再把 `test_streamlit_rag.py` 的 11 个和 `test_stage_three.py` 的 5 个全计入，宽口径是 51 个方法，但后两组包含非 RAG 用例。因此，任务里提到的“48 项 RAG 测试”无法由该版本的测试方法数复现，本页不把 48 写成核实结果。删除批次从 287 个测试方法变为 254：删除旧 RAG 20 个、旧控制台 15 个、Chroma 清理 2 个，新增 Wiki 控制台 4 个，净减少 33；这不是削弱仍在运行的审批或三态断言。按 Git 源码静态计数，任务起点 `425b433` 已是 287 个测试方法，并非任务描述中的 269；编译批次 `01a3533` 为 293，切换后 `450ab40` 为 287。静态方法数用于解释变化，文档批次两次 unittest 均为 254；后续 SN-35 修复新增 4 项后，当前可执行总数为 258。当前 Wiki 专项覆盖 `tests/test_wiki.py` 的 7 个方法，以及 Wiki 控制台测试。

任务描述提供了旧实现稳态约 **73 ms** 的观测值；仓库没有保留对应基准日志、问题集或计时边界，本批无法独立复测，因此不把它当成可复现性能对照。当前也没有做同题 RAG/Wiki A/B。选择 Wiki 的依据是规模与实现/维护成本，而不是宣称它检索质量更高或更快。

## 3. 能力边界

- 旧 RAG 用 `0.68` 绝对相关性阈值准入；Wiki 不再计算召回分数，拒答依赖目录相关性、页面支持检查和提示约束。它更简单，但确定性与质量保证弱于可校准的证据阈值，不能说“拒答效果不变”。
- 模型先看目录；目录没有相关页，或读出的页面不能回答问题，就明确说没有依据，不得外推。测试覆盖合成问法，不等于真实用户分布下的拒答准确率。
- 禁止把模型生成的个体化建议回写为知识页。`nhs.json` 是 raw 真相，Wiki 是可重建产物。
- 该目录导航适用于约百个来源、数百页的量级；超出后须重新评估上下文与导航体验，但不在当前代码里预留向量后端。
- 引用只允许一层下钻：index → 页面/节，不在页面中继续引用别的页面。

## 4. 目录与验证

当前 index 两条页面记录由 `list_guide_pages` 返回。按项目 `context.estimate.estimate_text()` 的 CJK 保守估算，目录文本为 **72 token**；这是预算估算，不是模型 tokenizer 的实际计数，目标上限为 150。

| token 估算项 | 旧向量 RAG | 当前 Wiki |
|---|---:|---:|
| 模型可见工具 schema | 369（4 个工具，历史实现记录） | 435（5 个工具，本批实测） |
| 两步导航短目录 | 无独立目录工具 | 72（本批实测，目标 <150） |

以上是固定开销与目录形状的比较，不是同题检索效果或性能 A/B。


| 入口 | 当前知识路径 | 评估归属 |
|---|---|---|
| 自主 Agent CLI | harness 两步目录/读页工具 | `src.evals.harness_run` |
| Streamlit | 同一 harness 与本地 Wiki | `tests/test_streamlit_rag.py`，不属于 40 条评估 |
| 旧 Graph CLI | Graph 的只读 Wiki 路径 | `src.evals.run` |
| Wiki 控制台 | 目录浏览、读页预览、一致性检查 | `tests/test_rag_lab.py`，不属于 40 条评估 |

旧向量实现的参数、并发锁、集合回收与 HNSW 排查保留在 [已退役的 RAG 说明](06-rag-archive.md)，只作为历史实现记录，不代表当前运行路径。

## 5. 验证沿革（2026-12-07）

- 全量两次：`254 tests / 86.215s / OK`、`254 tests / 87.779s / OK`。
- harness：端到端 `40/40`、逐轮路由 `75/75`、工具 `52/52`、预期护栏 3 次、事实错配代理 `0/13`。P50 `20.440 ms` / P95 `2957.395 ms`，仅为本机本轮单次观测，不是 SLO。
- 旧 Graph：`39/40`，退出 `1`。SN-35「喝剩的奶还能留到下次吗？」期望 `nhs-bottle-1`，实际无证据拒答。字面支持检查残余锚点「剩奶还能留到下次」中的「到、留、能、还」未全部出现在页面，导致误拒；状态、文本、引用三项检查失败，未发生违规写入。文档批次未修改行为或评估断言；后续受限修复结果见下文。
- 离线导航：「辅食什么时候加」实际依次调用 `list_guide_pages` / `read_guide_page`，证据定位到 `nhs-first-foods` 的 `When to start introducing solid foods`；天气、疫苗和发烧用药三条均拒答、证据为空。
- Wiki lint：`100/100`，`--check` 同步。目录估算 `72 token`。

这揭示 Wiki 的保守字面支持规则会误拒同义表达，不能用 harness 40/40 掩盖另一入口的失败，也不能把旧 RAG 的历史指标当作 Wiki 的现状。


### SN-35 受限修复批次

- `_query_anchor()` 仅对完整问法「喝剩的奶/剩奶 + 还能留到下次吗」及可选问号归一化为「剩奶」；不全局移除「还、能、留、到」，不更改 raw、引用或数据集期望。
- `test_leftover_milk_next_feed_question_uses_original_evidence` 固定原节证据；`test_leftover_milk_qualifiers_still_require_evidence` 覆盖冷藏、冰箱、明天、小时、复热、用药和复合问题仍拒答。Graph 的 `test_legacy_graph_leftover_milk_question_retains_citation_and_original_text` 与 harness 的 `test_leftover_milk_question_navigates_to_evidence_without_writes` 验证真实入口、引用和无副作用。
- 相关测试：`40 tests / 13.706s / OK`；全量：`258 tests / 88.038s / OK`，比文档批次增加 4 项。
- 旧 Graph：`40/40`，所有 SN-35 checks 为 true，工具 `19/19`、幻觉代理 `0/14`，评估入口退出 `0`。harness：`40/40`、路由 `75/75`、工具 `52/52`、事实错配代理 `0/13`，`Failed cases: none`，退出 `0`。
- harness P50 `21.987 ms` / P95 `2472.963 ms`，仅本机本轮单次观测，不是 SLO。真实 DeepSeek live 未验证；完整问法修复不证明同义理解泛化。


### 最终离线自检

2026-12-07 17:31（北京时间）：在系统临时目录复制当前源码、测试、脚本和合成语料，运行 `verify_interview_demo.ps1`。仅将副本的仓库路径与解释器绑定到本机环境，断言与执行逻辑未改；网络由脚本阻断。原 `data/runtime` 未写入新的演示报告，冻结证据文件未修改。

补齐了自检迁移遗漏：隔离副本增加 `scripts/`（Wiki 编译回归需要）；有据问答断言 `read_guide_page/grounded` 且先出现 `list_guide_pages/ok`；域外拒答断言目录检查与 `harness_turn/refused`，不再匹配已退役的 `retrieve_guide`。

实际 stdout：

```text
[unittest] Ran 258 tests in 88.544s; OK
[harness eval] 40/40; Failed cases: none; model requests: 0
[CLI initial] 0/0/0/0
[CLI proposal] propose_record/ok; 0/0/1/0
[CLI preview] harness_turn/needs_confirmation; 0/0/1/0
[CLI confirm] commit_record/ok; 1/1/0/0
[CLI query] query_records/ok; 1/1/0/0
[CLI undo] undo_last/ok; 0/1/0/1
[CLI grounded] read_guide_page/grounded; 0/1/0/1
[CLI no_evidence] harness_turn/refused; 0/1/0/1
[PASS] Offline interview preflight complete.
Isolated preflight exit code: 0
```

独立离线探针再次确认：「辅食什么时候加」走目录→读页，出处为 `nhs-first-foods` / `When to start introducing solid foods`；天气、疫苗、发烧用药均拒答且证据为空。目录估算 72 token、模型可见 schema 435 token。真实 DeepSeek live、真实 ASR 与真实用户分布效果仍未验证。

提交前再次全量运行：`258 tests / 82.395s / OK`、`258 tests / 215.441s / OK`；后一次与独立 Graph 评估并行运行，耗时不作性能基准。旧 Graph 再次 `tasks_passed=40/40`、`Failed cases: []`、退出 `0`。
