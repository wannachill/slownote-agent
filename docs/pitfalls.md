# 工程踩坑录

> 按主题归档本项目从骨架到当前状态踩过的坑，每条都写清**现象 → 根因 → 怎么处理的 → 现在谁在守**。
> 与 [审查问题闭环表](review-closure.md) 的分工：那份记「外部审查提了 15 项、逐条怎么闭合」；这份记「自己踩出来的坑」，偏执行现场，包含那些修完之后仍然会复发或有意不修的。
> 口径：下文的行号与测试数会随代码漂移，**以函数名为准**；所有「实测」都来自本机跑出来的数字，不代表线上。

## 0. 一屏：最容易复发的十条

| # | 坑 | 为什么会复发 |
|---|---|---|
| 1 | `TemporaryDirectory` 的 `__del__` 提前删目录 | 反复出现过三次，每次表现都是 Chroma 报 `hnsw segment reader: Nothing found on disk`，看着像玄学 |
| 2 | Chroma client 不 close，Windows 删不掉目录 | 不报错，只是目录悄悄留下；`ignore_cleanup_errors=True` 把错误吞了 |
| 3 | ledger 的 span 名未注册 | **不开 trace 时测试全绿**，一开 `--trace` 就 `ValueError` |
| 4 | 压缩在同一预算下永不触发 | 5 轮只占额度 4%，很容易做出“压缩了 20 轮”的假 demo |
| 5 | `SYSTEM_PROMPT` 点名工具 + 窄视图 | 模型去调看不见的工具，预检整批拒绝，看起来像模型能力问题 |
| 6 | 页面每次操作新建 agent 实例 | `_repreview_required` 恒为真，点确认必失败；CLI 不会遇到 |
| 7 | 全 0 分被归一化成 1 | 归一化函数里 `hi == lo` 时返回 1.0，等于给零证据放行 |
| 8 | 改了代码没改文档 | 数字全过期，且过期方式很难靠肉眼发现 |
| 9 | 本机沙箱钩子拦截删除 | 会把“环境限制”误判成“代码回归”，反过来也危险 |
| 10 | 中文注释写入时编码丢失 | 变成一串问号，出现在最该被读的锁逻辑上方 |

---

## 1. 资源与并发

> P-01 至 P-04 是 Chroma / 向量 RAG 时期的资源与索引并发记录。当前 Wiki 路径不启动 Chroma；这些条目保留作历史排障证据。

这一类坑的共同特征：**不报错、不崩、只是悄悄留下痕迹**，而痕迹往往在几十步之后才以另一种形式爆出来。

### P-01 临时目录被 `__del__` 提前删掉（本项目最贵的一个坑）

**现象**：全量单测偶发 `Error creating hnsw segment reader: Nothing found on disk`，单跑目标测试必过，全量跑约 1/3 概率失败。同一份代码“跑三次干净、第四次漏三十个”。

**根因**：`tmp = self.enterContext(TemporaryDirectory(...))` 只取了 `.name`，没有保留对象引用。返回的字符串进入作用域后，`TemporaryDirectory` 对象立刻被 GC，其 `__del__` 在**测试体执行中途**删掉目录。Chroma 的 HNSW 段缓存指向已消失的路径。

**处理**：新增 `tests/support.py::TempNamespace`，重构后**没有 `__del__`**，因此从结构上不可能提前删；清理靠显式 `cleanup()` + `atexit` 兜底。

**谁在守**：`tests/test_support.py::test_gc_does_not_remove_the_directory_early`；`tests/support.py` 顶部的说明注释。

> 这个坑的教训比修复本身重要：它把「chroma 偶发」这个持续了三轮的错误归因（前一版记录写作“Chroma/Windows 偶发，根因未定位”）一次性否掉了。**同一现象反复出现在不同文件，大概率不是底层库的锅，而是某个被广泛复制的坏模式。**

### P-02 Chroma 句柄泄漏导致目录删不掉

**现象**：`data/runtime` 下临时目录持续累积，一个月涨到 **844MB / 1750 项**。

**根因**：`RAGStore(chroma_dir).rebuild(...)` 创建的一次性 store 从不 close，其 Chroma client 持有已删除临时目录的全局段缓存。Windows 上有句柄的文件/目录不能被删除，`rmtree` 报错，而 `TemporaryDirectory(ignore_cleanup_errors=True)` 把错误吞了——所以**没有任何日志**。

**处理**：`RAGStore.close()` + `__enter__/__exit__`；测试里对一次性 store 用 `try/finally` 托管；`tests/support.py::release_chroma()` 在删目录前先按 `persist_directory` 释放 Chroma 的 system 引用。

**谁在守**：`tests/test_support.py::test_release_chroma_unblocks_removal`；`tests/test_support.py::remove_tree()` 的多次重试。

### P-03 跨进程首开锁：`Path.open` 没有重试

**现象**：CLI 与页面同目录同时首开索引，约 **4%** 概率（120 次实测命中 5 次）报 `PermissionError: [Errno 13] ...\chroma-harness-offline\.init.lock`，用户侧表现为「本地指南暂不可用」。

**根因**：两个进程同时创建同一个尚不存在的锁文件时，Windows 会短暂返回共享冲突；`rag/store.py` 原本直接 `path.open("a+b")`，零重试。更糟的是 `harness/runtime.py` 只把 `ChromaInitLockTimeout` 当作「下轮可重试」，裸 `PermissionError` 被记成**永久失败**并缓存，CLI 只有一轮机会。

**处理**：`_open_init_lock()` 对共享冲突退避重试（0.05→0.2s，预算 2s），耗尽才抛 `ChromaInitLockTimeout`；runtime 侧把「共享冲突」也归入可重试，不再缓存为永久失败。

**尾巴（有意不修）**：`Path.open` 可能把共享冲突和 ACL 拒绝都报成 `errno=13, winerror=None`。实测目录级禁建时，既有文件仍能以 `a+b` 打开，新文件却建不了；换唯一文件名的探针能区分这一类问题，但不能识别既有 `.init.lock` 自身的 ACL 拒绝。本轮按收益判断不加探针，永久拒绝仍可能消耗约 2 秒退避。详见[已退役 RAG 归档](modules/06-rag-archive.md#5-失败与兜底)。

### P-04 锁文件必须常驻，不能删

**现象**：早期设计想「用完删掉锁文件，保持目录干净」。

**根因**：删除后，等待者和后来者会各自创建**新的**同名文件，拿到两个不同的 inode/句柄，锁形同虚设。

**处理**：锁文件常驻索引目录，只锁内容不删文件。

**谁在守**：`rag/store.py::_directory_lock` 的注释；[已退役 RAG 归档](modules/06-rag-archive.md) §5 记录了这条历史取舍。

### P-05 并发确认只能有一次提交

**现象**：两个窗口同时点「确认写入」，可能写两条记录。

**根因**：草稿的「读取—校验—消费」不是原子的。

**处理**：宿主侧 CAS——草稿带版本号，消费时校验版本，输了的一方回滚并重新预览。

**谁在守**：`tests/test_harness_capabilities.py::test_concurrent_confirmation_has_one_commit_and_loser_recovers`。

---

## 2. RAG 检索（历史实现）

以下 P-06 至 P-16 记录已退役的向量 RAG 代码，不代表当前知识路径。当前 Wiki 取舍见 [06 · 本地 Wiki 导航](modules/06-wiki.md)。

这一类坑的共同特征：**分数看起来正常，但语义已经错了**——所以只能靠设计断言，不能靠肉眼。

### P-06 Chroma 集合名不支持中文

**现象**：用中文做集合名，创建失败。

**处理**：统一 `baby_guides_v1` → 现在带语料指纹 `baby_guides_v2_<sha 前 40 位>`。

### P-07 numpy 数组的布尔歧义

**现象**：`if arr:` 对多元素数组直接抛 `ValueError: truth value of an array is ambiguous`。

**处理**：所有向量判定走 `validate_vectors()` 显式检查，不用真值判断。

### P-08 全 0 分被归一化成 1（最隐蔽的一个）

**现象**：明明零重合的候选，居然通过了门槛。

**根因**：`rerank()` 里的 `norm()` 在 `hi == lo` 时返回 `[1.0] * n`——当只有一个候选或所有分数相同时，0 分被归一化成满分。

**处理**：准入判定加**前置条件** `score > 0`，即使门槛配成 0 也不放行零重合。这条写进了 [ADR-0002](adr/0002-thick-write-thin-read.md) 的「绝对门槛」立场。

**谁在守**：`tests/test_harness.py::test_zero_lexical_threshold_does_not_admit_zero_evidence`。

### P-09 不能直接放开两字查询：泛词也会高分

**现象**：文档曾只写「过不了 0.68 就一条都不给」，但「辅食」「奶瓶」这类查询从来查不出东西。

**根因**：原实现查询分词后不同的单字 token 不足 3 个就判 0，「辅食」在 4 个切片上全为 `0.0`；但直接绕过长度闸门会让「宝宝」也从 `no_evidence` 变为 `grounded`，四个分数为 `[1.0, 1.0, 0.0, 1.0]`，仅靠 0.68 挡不住。

**处理**：只给精确匹配的「辅食」「奶瓶」开主题入口，仅使用章节标题或预置关键词，正文和文档名不参与；普通问句和默认门槛不变。

**谁在守**：`tests/test_rag.py::test_short_guide_topics_require_supported_anchor_and_keep_rejections`、`test_short_guide_topic_ignores_body_only_match` 和 `tests/test_rag_lab.py::CoverageExplanationTests`。其他过短问法仍可能被拒，不是通用语义识别。

### P-10 覆盖度分母是整个查询，长问句天然吃亏

**现象**：「六个月能吃固体吗」语义上问的正是辅食起始月龄，却被拒。

**实测**：该查询精排最高 **0.636**，被 0.68 挡掉——字面没命中足够多的双字锚点。这是「0.68 是演示取值、不是标定结果」最硬的证据。

**处理**：不改算法，把这个数字写进文档，作为门槛取值性质的说明。

### P-11 中文停用词表：不建就会大面积误命中

**现象**：「今天天气怎么样」也能命中育儿指南。

**根因**：中文单字+双字切分下，「天」「气」这类通用字有区分度为零的命中。

**处理**：`_STOP_CHARS` + `_STOP_BIGRAMS` 双表，疑问词、语气词、通用量词全滤掉；双字同时要求两个字符都不在停用字表里。

### P-12 `keywords` 参与精排，不是纯文本匹配

**现象**：早期「什么时候加辅食」的**问句**和摘要的**词面**对不上，召回失败。

**处理**：覆盖度取 `heading + text` 与 `keywords`（语料 section 的 `queries`）的**较大值**。所以「同一章节能被多种问法召回」来自预置问法参与匹配，不是巧合。

### P-13 切片切在问句和答案之间

**现象**：固定字数硬切，命中问句却拿不到结论。

**处理**：结构化优先（按章节）+ 超长再按 400 字切 + 60 字重叠；`_split_long` 在窗口后半找句末切分，且**不能切得太早**（否则重叠窗口卡在同一个句末，死循环）。

### P-14 引用身份：文档级 vs 章节级

**现象**：换成新 RAG 后，旧评估集 SN-33..36 的引用断言全红。

**根因**：新切片 `source_id` 是**文档级**（`nhs-first-foods`），旧数据集期望**章节级**（`nhs-first-foods-1`）。

**处理**：`Chunk` 加 `section_index` 与 `citation` 属性（`{source_id}-{section_index+1}`，位置稳定、人类可读），评估断言优先取 `citation`，**数据集期望值一个都没改**——测试是契约，不是障碍。

### P-15 `nan` 阈值被误判成“越界”

**现象**：阈值传 `nan` 时，校验报的是「必须 0..1」，而不是「非法值」。

**根因**：`0 <= nan <= 1` 求值为 `False`，所以 `nan` 天然“不满足区间”，和其他越界值混在一起。

**处理**：显式 `math.isfinite` 先判非法。

### P-16 旧版本集合不回收；直接回收又会撞上并发回读

**现象**：语料变更会生成新集合，原先旧集合只增不减。隔离实验中，无锁回收还复现了另一进程刚确认旧版 `ready`、还没 `load` 就被删，回读抛出 `NotFoundError`。

**根因**：`built_at` 只能说明集合建了多久，不能说明有没有进程正在回读。光加 120 秒宽限期不能消除这个窗口。

**处理（已修）**：同一目录的 `.init.lock` 保护 `rebuild → load`、`vectors` 懒加载与回收。当前集合先置 `ready` 并记录 `built_at`；之后只从 `baby_guides_v2_` 的非当前版本中按时间保留最近 1 个，只删有有效时间戳且超过 120 秒的其余旧版。删除失败只记 warning；已加载的检索使用内存向量，不受旧集合删除影响。

**谁在守**：`tests/test_rag.py::test_prunes_only_superseded_guide_collections`（三版保留两版、无关集合不删、当前版已就绪）、`test_prune_keeps_versions_without_build_time_or_inside_grace_period`（无时间戳与宽限期内不删）、`test_cross_process_prune_waits_for_index_and_lazy_readback`（两条回读路径都守住锁；删后向量仍可用）。

## 2.1 RAG → Wiki：缩小知识路径

### P-a 小语料上向量与精排过度设计

**现象**：语料只有 2 篇、4 节，summary 合计 190 字符；旧实现同时维护切片、embedding、BM25、RRF、精排、Chroma 版本锁和控制台。

**证据**：退休前版本 `450ab40` 的向量 RAG 实现文件合计 869 行（不含同目录的 Wiki 加载器）；当前 `rag/` 为 2 个文件、297 行。旧 `test_rag.py` / `test_rag_lab.py` 有 35 个测试方法；把包含非 RAG 用例的 Streamlit 与阶段测试也全算入是 51 个，不是可复现的“48 项 RAG 测试”。原任务给出的约 73 ms 稳态数没有对应 benchmark 记录与计时口径，本批未独立验证。Karpathy 的 index 路线适用量级约百个来源、数百页，本语料远低于该范围。

**处理**：退役向量检索，改为只读 raw、确定性编译页、短目录与按需读页；不据此宣称效果或延迟优于旧实现。

**谁在守**：[Wiki 设计说明](modules/06-wiki.md)记录实际规模、行数、测试分母与拒答边界；旧实现细节留在[归档](modules/06-rag-archive.md)。

### P-b 追星照搬会把小问题复杂化

**现象**：llm-wiki skill v3 默认加入 FastEmbed、sqlite-vec、BM25 与 RRF；高星不等于适合当前数据规模。

**根因**：把参考实现的完整技术栈当作目标，而不是按来源数量、页面数和可测收益选型。

**处理**：借鉴其健康检查思路，不引入向量/混合检索；语料已有清晰章节，确定性编译更容易复现和 review。

**谁在守**：[Wiki 参考映射](modules/06-wiki.md#1-参考映射)明确列出借鉴项和不照搬理由。

### P-c index 与页面目录可能漂移

**现象**：模型先读目录；若 index 漏页或指向旧路径，导航会看不到新页或读到无效目标。

**处理**：`build_wiki.py` 确定性生成并支持 `--check`；`lint_wiki.py` 校验漏页、多页、链接、frontmatter 和 raw id；`rag.wiki.load_pages()` 校验 index 与页面元数据。

**谁在守**：`tests/test_wiki.py::test_compiler_is_deterministic_and_check_detects_one_byte_change`、`test_lint_reports_an_index_that_omits_a_page`。

### P-d 评测与运行时各自拼证据会制造假失败

**现象**：迁移中若运行时和评测各自生成 section evidence，`chunk_id` 或 locator 算法稍有差异就会让正确回答被判失败。

**处理**：运行时工具、旧 Graph、构建校验、lint 和 harness 评测统一调用 `rag.wiki.load_pages()` / `section_evidence()`；评测期望不再从 raw 自行拼第二套 chunk。

**谁在守**：`src/evals/harness_run.py` 导入 `load_pages`、`section_evidence`；`tests/test_wiki.py::test_evidence_identity_and_locator_are_stable` 固定出处身份。

### P-e 三处工具白名单漏同步（历史风险）

**现象**：工具名若只加入注册表、未同步工具 scope 与 ledger 白名单，带 trace 的调用可能在运行时被拒或报 `ValueError`。

**处理**：本次文档批次没有复现该问题；当前工具名需同时核对 `harness/tool_scope.py` 与 `src/observability/ledger.py` 的注册集合。尚无一个统一测试自动比较全部白名单，不能声称风险已被完全消除。

**谁在守**：`tests/test_harness.py` 覆盖工具路由，`tests/test_harness_observability.py::test_retry_feedback_is_traced_instead_of_crashing_the_run` 覆盖 trace 事件；新增工具仍需人工检查所有白名单。

---

## 3. 上下文工程

这一类坑的共同特征是：**机制写完了，但触发不了**——最容易做出“看起来很美”的假 demo。

### P-17 固定开销的 79% 是工具 schema，不是 system prompt

**实测**：SYSTEM_PROMPT 96 token；模型可见的 4 个工具 schema 合计 369 token；`fixed = 465`。

**结论**：要省 token 先省 schema，不是省历史。反直觉但真实，是很好的面试素材（也直接催生了 P-19）。

### P-18 同一预算下压缩永不触发

**实测**：单轮历史约 27 token，5 轮 136 token；4096 预算下历史额度 3114、余量 2978。

**结论**：当前场景压缩**根本不会触发**。如果 demo 说“20 轮压缩了多少”，那是假的（20 轮≈540 token，压根不用压）。

**处理**：文档与访谈稿都改成「机制可测 ≠ 效果达标」，压缩的测试必须构造 50–100 轮长历史才能触发降级。

### P-19 `SYSTEM_PROMPT` 点名工具，与窄视图自相矛盾

**现象**：加了工具子集路由之后，模型频繁去调**本轮看不见**的工具，预检整批拒绝。

**根因**：`SYSTEM_PROMPT` 原本列举了四个工具名，而窄视图只注入其中一两个。模型按提示词办事，宿主管线按 schema 拒绝。

**处理**：改成**不点名**的分工描述（96 → 92 token）。这条看起来是“少写几个字”，实际是修一个必然复现的功能故障。

### P-20 工具子集只收窄可见性，不收窄执行权

**反例**：一开始想用路由同时收窄权限。

**为什么不行**：执行权按路由收窄后，模型的预检会整批拒绝且不重试，等于拿功能可用性换 token。

**设计**：`schemas(only=...)` 收窄视图，`allowed`（按 kind）管安全，两者是「并且」关系——**视图只能更窄，不能借名字放宽权限**。

### P-21 按半轮截断历史，服务端直接 400

**根因**：assistant 消息带 `tool_calls` 时必须配对 `tool` 结果消息，截半轮就会不成对。

**处理**：以**轮**为单位整轮取舍；摘要只拼原文整句（超 80 token 整句跳过，不截半句）。

### P-22 摘要消息的 overhead 没计入额度

**现象**：边界上偶尔超 4 token，被出口复核整段丢弃。

**根因**：`MESSAGE_OVERHEAD` 是每条消息的固定开销，预算算额度时只扣了正文。

**处理**：前缀 + overhead 一起扣。

### P-23 抽事实时最长优先跨句吞词

**现象**：摘要里出现了 before 里没有的事实。

**根因**：把整段历史拼成一条文本再扫，`facts._scan` 的**最长优先**让某处的「睡眠」把别处的「睡」吞掉。

**处理**：`_facts_of()` 逐条消息抽取再合并，不做跨消息拼接。

### P-24 「不太确定」没有被识别成 hedge

**处理**：正则改 `不(?:太|是很|怎么)?确定`，并归一到同一规范值；hedge 与 negation 拆成两类（「好像 120ml」和「没有 120ml」语义相反，合并会掩盖丢失）。

### P-25 口语省略宾语：「喂了150ml」

**现象**：category 抽不出来。

**处理**：category 增加「喂」「睡」，靠最长优先避免与「喂奶」「睡觉」重复计数。

### P-26 占位符比原文还长

**现象**：遮蔽之后 token 反而变多，`saved` 是负数。

**根因**：中文占位符本身约 31 token。

**处理**：**不比原文短就不换**。

### P-27 占位符被二次遮蔽，长度越写越怪

**处理**：占位符以固定前缀开头，第二次遇到直接跳过。

### P-28 逐字段封顶 ≠ 整体封顶

**现象**：两个大字段各自没超，加起来超了。

**处理**：外层按超标比例收紧。注意不能简单减半——减半会让 320 的预算只用掉 169。

### P-29 标量不能截断

**现象**：想省 token 把 `total_ml` 截成 `1`。

**判定**：**这是改数据，比丢掉更糟**。字符串保首尾、列表按条数丢、标量一个不动。

### P-30 控制命令占了「最近 4 轮」的名额

**处理**：`keep_in_history()` / `is_control()` 把确认、取消、撤销挡在历史外——它们不携带事实，只占名额。

---

## 4. 工具契约与模型交互

### P-31 `pending_draft` 是 `@property`，不是方法

第一版写成 `self.pending_draft()`，直接 `TypeError`。小事，但说明“读过代码”和“照着印象写”差别很大。

### P-32 页面每次操作新建 agent 实例，导致确认必失败

**现象**：页面上点「确认写入」必然失败。

**根因**：`__init__` 里 `_repreview_required = self._draft is not None`，而页面每次操作都 `with open_harness(...)` 新建实例 → 恒为真。CLI 整个会话共用一个实例，所以不会遇到。

**处理**：`confirm()` 里先在同一实例发一次 `/草稿`（页面确实展示了回显，这一步幂等）；若返回版本与页面展示不一致，展示新回显、**不写入**。

**教训**：同一段能力被两个入口以不同生命周期使用时，“能跑”不等于“对”。

### P-33 工具失败后直接 return，模型看不到错误

**现象**：工具报 `invalid_arguments`，agent 直接结束，模型没有机会修正。

**处理**：`MAX_RETRIES=1` + `RETRYABLE_CODES={invalid_arguments, draft_mismatch}`，回灌一次 `{ok:false, code, hint}`（固定文案，无原话/业务值/参数/异常/身份）。

**边界**：基础设施故障、权限、确认、`no_evidence`、末轮**都不重试**；重试不暴露 commit/undo。

### P-34 `draft_mismatch` 重试仍然受原话核对保护

**验证**：模型在重试里给 130，写回库的仍是 120（用户原话）。**重试不能成为绕过原话约束的后门。**

### P-35 Mock 的真值陷阱

用 `if client.retry_on_tool_error:` 判断时，`Mock()` 的属性是真值对象，永远成立。

**处理**：用 `is True` 严格判定。

### P-36 `propose` 缺 `baby_id` 被静默过滤

早期 bug：参数缺 `baby_id` 时记录被过滤掉，表现为“什么都没发生”。修法是由宿主注入身份，不信任模型传。

---

## 5. 可观测与 trace

### P-37 ledger 的 span 名是硬白名单，未注册直接抛

`ledger.NAMES` 未注册的 span 名会 `ValueError: unknown trace event`。而**不开 trace 时 `span()` 走空实现**，所以测试全绿也发现不了。

### P-38 `harness_tool_feedback` 用了但没注册（真 bug）

**现象**：带 `--trace` 跑，只要触发一次参数回灌，整个 run 直接崩。254 项测试全绿也没抓到。

**处理**：补登记 + 回归 `test_retry_feedback_is_traced_instead_of_crashing_the_run`。

**教训**：白名单机制的价值和风险是同一个东西——它保证了 trace 的干净，也保证了漏注册会在“没人跑 trace”的时候静默存活。

### P-39 未知 code 不抛错，静默记成 `unknown`

所以新增 code 必须走枚举名（`scope_write`），不要拼接工具名——拼出来的名字永远不会匹配，也不会报错。

### P-40 按位置解包 span 的断言，加一个就跑偏

**现象**：新增 span 后，`test_harness_observability` 里「解包 4 个 span」的断言全碎。

**处理**：改成按名字取。

### P-41 日志脱敏是契约，不是随手可改的断言

`test_index_failure_is_sanitized_and_does_not_block_record_confirmation` 断言日志**只有一行** `WARNING:harness.runtime:harness.guide_index_failed`。我为了排查临时加了 `exc_info=True`，该测试立刻变红。

**含义**：排查时加的调试代码必须还原；脱敏是刻意设计，要改先改断言。

---

## 6. 测试基础设施

### P-42 临时目录累积到 844MB

**实测**：顶层 1750 项，待删 1741 项 / 751.3MB。单个测试目录约 462–470KB，体积 ≈ 数量 × 460KB。

**处理**：分三批删除（1432 + 280 + 10 项，0 失败），844MB → 70MB。第一批耗时约 37 分钟——Windows 删大量小文件很慢，单个目录约 1.5s。

**发现**：`harness-eval.json` 是**自检脚本的输出名**（`verify_interview_demo.ps1`），删了下次自检会重建，不是证据文件。

### P-43 只靠“当轮删干净”不够，要有兜底

**现象**：修完删除逻辑后仍然“跑三次干净、第四次漏三十个”。

**处理**：两道兜底——每轮首次建目录前 `sweep_stale()` 清上一轮遗留，`atexit` 再试一次。验收标准是**连续四轮全量 264/264、残留 0**。

### P-44 `sweep_stale` 的判据从 mtime 改成 pid 归属

**早期**：只删 mtime 早于进程启动的目录。问题是一个跑得很久的测试可能误伤自己刚建的目录。

**现在**：目录名带 `pid<n>-`，只删**所属进程已退出**的。`KEEP_DIRS` 保护 `rag-lab`、`chroma`、`eval`、`vosk` 等固定目录。

### P-45 前缀写太短，把固定目录一起删了

**事故**：`TEMP_PREFIXES` 里写了 `'rag-'`，而 `'rag-lab'.startswith('rag-')` 为真——固定索引目录被当成临时目录清掉，只能 `app.rag_lab.lab_invoker()` 重建。

**处理**：前缀收紧 + `KEEP_DIRS` 白名单 + 回归 `test_never_touches_keep_dirs`。

> 自己踩自己的坑：清理工具本身成了破坏源。**任何“按模式删除”的代码，第一件事应该是写一条“不该删的没被删”的测试。**

### P-46 本机沙箱的删除钩子会造出假失败

**现象**：一次全量测试后 `data/runtime` 出现 41 个残留目录，看起来像回归。

**根因**：WorkBuddy 沙箱的 safe-delete 钩子拦截了 `rmtree`（单目录 >50 文件即拦），不是代码问题。

**处理**：跑测试统一带 `CODEBUDDY_SAFE_DELETE_ENABLED=0` 与 `CODEBUDDY_BROKERED_FS_HOOK_ENABLED=0`。

**双向风险**：不加这两个变量，会把环境限制误判成代码 bug；反过来，长期关着这两个变量跑，也可能掩盖真实的删除失败。判断依据要落到「有没有代码路径改动」上。

### P-47 `rmtree(onerror=)` 在新版本弃用

Python 3.12+ 改用 `onexc`。这类“写法过时但不报错”的问题只有看 deprecation 警告才会发现。

---

## 7. 文件与数据

### P-48 自检脚本的 `folders` 元组漏了新包

**现象**：新增 `context/` 后，自检副本里 8 个模块 `ImportError: No module named 'context'`。

**根因**：`scripts/verify_interview_demo.ps1` 复制文件时按白名单列目录，`context` 没加。

**教训**：**新目录必须同时进三处**——`.gitignore` 判断、自检脚本的复制名单、`docs/file-map.md` 的树。漏第三处只是文档旧，漏第二处会让自检假绿（或假红）。

### P-49 证据文档里的测试数会随代码漂移

`docs/demo-evidence-20261126.md` 是**冻结快照**，里面的数字（91 项、快照 SHA）不能改；当前工作树的数字写在顶部提示里。混淆这两者会让“可复现”变成假话。

### P-50 `data/runtime` 里什么能删，必须先 grep 引用

保留清单是 `grep -r "data/runtime/" docs README.md scripts` 逐条核对出来的，不是凭印象留的。当时差点删掉被演示证据引用的 `demo-*` 目录。

---

## 8. 协作流程（让 Codex 改代码的那些坑）

这部分不是代码坑，但成本最高——一次误判要花一整轮去纠正。

### P-51 改了代码不改文档

**现象**：测试 264 → 269，文档里 6 处数字全是旧的；`file-map.md` 里的行数、文件数、`sweep_stale` 的行为描述全过期。

**处理**：每轮核查固定跑一遍 `grep -rn "<旧数字>" docs README.md`，把「文档同步」当作验收项而不是收尾。

### P-52 提交标题与内容相反

**现象**：commit 标题 `fix: separate transient sharing errors from permanent permission denial`，而实际结论是「本机无法区分，跳过修复」。

**处理**：推送前 amend 成 `chore: checkpoint verified ...`，正文如实写明未实现。**标题谎报比不写更糟**，因为 `git log` 是长期资产。

**教训**：让 agent 自己写 commit message 时，必须要求「标题只描述已发生的事实」，并且**推送前人工看一眼 `git log -1`**。

### P-53 声称改了，实际没落盘

**判断方法**：看 `git log --oneline`、`git status --short` 的文件数、源码 mtime。三者一起比，“说做了”和“做了”很容易区分。

**当时的情况**：连续一轮 `git log` 无变化、源码 mtime 停在 14:19，而回复里写的是“已完成”。

### P-54 中文注释写入时变成一串问号

**现象**：`rag/store.py` 里两行中文注释被写成 `# Windows ？ ERROR_SHARING_VIOLATION ？？？？？？ EACCES？`（原文是连续半角问号，这里改用全角，好让本文档自己能通过下面的检索），恰好是最该被读的锁逻辑上方。

**处理**：重写注释；每轮验收加一条 `grep -rnE '\?{4,}' --include=*.py --include=*.md app context harness rag src tests docs README.md` 必须无输出。注意**必须显式限定这九个路径**——`.python/` 和 `.uv-cache/` 里的第三方库里本身就有成串问号（`tarfile` 的占位符、`markdown_it` 的替换规则），全仓 grep 会一直有噪声。

**教训**：这类损坏不报错、不影响运行、只在人读的时候暴露——**任何 agent 写中文的项目都该有一条这样的检索**。

### P-55 越界改范围

**现象**：任务是「只做演示资产包」，结果是演示资产 + 接入可选路由 + 迁移页面 + 改旧 Graph。

**处理**：先冻结范围，再决定保留还是回退；越界改动若保留，必须补对应的硬约束与回归（例如「Jev 只允许合成输入」原本只是文案，没有技术强制）。

### P-56 质量问题清单会被“静默降级”

给 Codex 的审查提示词写得很细（P0 到 P3、18 处宽泛异常、5 个超长函数），实际产出是 15 个文件被改、**没有审计报告**。

**教训**：两阶段任务（先审计、后修复）必须把「第一阶段禁止编辑」变成**技术约束**（只读沙箱），否则 agent 会直接跳到“看起来更有产出”的那一半。

---

## 9. 环境与工具链

### P-57 git 全局代理指向未运行的服务

**现象**：`git ls-remote` 报 `Failed to connect to github.com:443 over proxy 127.0.0.1`。

**根因**：全局 `http.proxy=http://127.0.0.1:7890`（Clash），但代理没启动。而 `github.com:443` 实测**可直连**。

**处理**：仓库级 `git config http.proxy ""` + `NO_PROXY=github.com`，不动全局配置。

### P-58 推送凭据其实已经在系统里

`credential.helper=manager`（Git Credential Manager）+ Windows 凭据管理器。无需 PAT，也不必重新登录。

**安全的探测方式**：`GCM_INTERACTIVE=never GIT_TERMINAL_PROMPT=0 git push --dry-run`——既验证凭据，又不会真的推。

### P-59 Altair 6 的阶梯线参数变了

`mark_line(step="...")` 在 Altair 6 是非法参数，要写 `mark_line(interpolate="step-after")`。图表页报错时才发现的，属于“版本升级后的静默 API 变更”。

### P-60 Bash heredoc 里的删除命令会被安全策略拦

写 md 时正文含另一套 shell 的删除命令字样，被拦。改用 `Write` 工具直接写文件即可。

---

### P-61 MCP 读取每次启动子进程

**现象**：此前实测一次性读调用约 `2.6 s`，复用同一会话的纯 `call_tool` 只需 `4–5 ms`。两者计时范围不同：后者不含工具发现和应用内开销。

**根因**：每次读调用都重新起 stdio 子进程、做握手和发现；周报读取两个窗口，就付两次冷启动成本。

**改法**：仅 Harness 读路径懒启动、复用 stdio 会话，每次依然发现工具与实时读库。默认 runtime 退出时关闭，页面按记录库路径跨轮复用；读会话内串行、断线只重连一次。旧 Graph 的授权写入仍走一次性进程。

**本次实测**：相同合成库和完整 `list_tools + call_tool` 口径，旧路径连续三次 `6206.557 / 7071.956 / 5584.475 ms`，新路径为 `5916.871 / 11.628 / 10.696 ms`。Harness 端到端查询 `5622.209 → 14.886 ms`、周报 `11570.574 → 17.510 ms`（新路径均已预热；新路径首次查询 `5488.768 ms`）。这是本机单次对照，不是 SLO。

**超时与排队**：同库对照中，旧实现在首个请求超时清理期间让第二个请求等锁 22.000 秒，后者总耗时 27.110 秒。现在从请求进入传输层起计算 20 秒预算，计入排队与断线重试。旧子进程清理期间保留锁，排队超时的请求退出，后续请求可在清理后重建会话。修复后以真实子进程注入 35 秒停顿，运行中的请求和排队请求分别在 20.016 秒和 20.000 秒返回超时。同一会话对象随后成功读取并复用新进程。

**谁在守**：`tests/test_harness_capabilities.py::test_persistent_reads_reuse_process_but_rediscover_every_call`、`test_persistent_read_reconnects_after_child_exit`、`test_read_deadline_covers_queue_and_preserves_timeout_recovery`。页面 `test_page_cache_release_closes_read_child` 验证缓存释放后回收子进程。

---

## 10. 还没修 / 会复发

如实列在这里，避免“踩坑录”变成“已完成清单”。

| 项 | 现状 | 复发条件 |
|---|---|---|
| 锁的分类器仍可能混淆瞬时冲突与永久拒绝 | 已实测可用新文件探针区分目录级禁建；探针无法判别既有锁文件的 ACL，按收益暂不改 | 永久权限拒绝可能让每轮消耗约 2 秒退避 |
| POSIX `flock` 无超时 | 只在 Windows 验证过 | 在 Mac/Linux 上跑且持锁进程不退出 |
| 旧版本集合回收 | [已修，三条回归守护](#p-16-旧版本集合不回收直接回收又会撞上并发回读) | 缺有效时间戳、宽限期内或回收失败的集合仍可能留存 |
| 对话库 400 条上限 | 显式取舍 | 超长会话时被丢的轮次连同其事实一起消失 |
| 真实 DeepSeek live 未验证 | 明确的验证边界 | 任何“模型准确率”的说法都必须带上“离线规则替身” |
| 宽泛异常捕获 | 多数是 fail-closed 且有各自文案 | 把“检索故障”降级成“无证据”这一类，仍然是最高风险面 |
| 冻结证据中的 Chroma HNSW 偶发错误 | 属旧向量 RAG 历史路径；P-01/P-02 定位过临时目录提前清理与句柄泄漏，冻结演示中的另一条报错仍待归因。当前 Wiki 不使用 HNSW | 若复现旧版环境，再保存原 client 的按 ID 回读、向量回读及关闭重开对照 |

---

## 附：这份文档怎么用

面试被问到「你踩过什么坑」时，**不要按时间罗列**，按这三条选：

1. **选“排查过程比修复更值钱”的**：P-01（三次误判成底层库问题，最后定位到 `__del__`）、P-38（测试全绿但一开 trace 就崩）。
2. **选“修完之后留了边界”的**：P-03（分类器分不清，明确写下已知限制而不是假装解决）、P-08（全 0 分归一化，加了 `score > 0` 前置而不是调门槛）。
3. **选“能反向说明设计判断”的**：P-17/P-18（固定开销 79% 是 schema、压缩永不触发——主动承认 demo 不能吹“压缩”）、P-10（0.636 被拒，说明 0.68 是演示取值）。

反过来，面试里**不要主动说**的：P-31、P-47 这类纯手误，说多了显得在凑数。

与其它文档的关系：

- 想知道「哪些问题被外部审查提过、怎么闭合」→ [review-closure.md](review-closure.md)
- 想知道「为什么选这个方案、放弃了什么」→ [adr/](adr/)
- 想知道「每个文件是干什么的」→ [file-map.md](file-map.md)
- 想知道「每个模块的技术路线与参数」→ [modules/README.md](modules/README.md)
