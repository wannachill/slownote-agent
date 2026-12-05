# SlowNote Agent

AI 产品经理面试作品集：用一句话记录喂养、成长、日记或自定义事件，也能回查近期记录、生成周报，或询问有来源的育儿信息。只做本地演示，不部署、不接小程序和生产数据库。所有演示业务数据都使用合成样本。

| 入口 | 状态 | 能力 | 评估归属 |
| --- | --- | --- | --- |
| `src/graph` CLI（`python -m app.cli --offline`） | 旧确定性工作流，保留作安全与对照路径 | 文字记录、确认、查询与周报；指南使用统一 `rag/` | `src.evals.run`：旧 Graph 40 条 |
| Streamlit（`app/streamlit_app.py`） | 与自主 CLI 同一条 harness 主循环 | 文字、录音转写、待确认回显与画像；多轮历史、上下文预算与摘要落盘在页面上同样生效 | `tests/test_streamlit_rag.py` 验证三态标签、审批写入、放弃草稿、长历史压缩落盘；不计入两套 40 条，真实麦克风未验证 |
| `app/agent_cli.py`（`python -m app.agent_cli --offline`） | 当前自主 Agent 主入口 | harness 工具循环、宿主确认与撤销、周报、命名会话及 `rag/` 检索 | `src.evals.harness_run`：独立的 harness 40 条 |
| RAG 控制台（`streamlit run app/rag_lab.py`） | 只读可视化控制台，不是业务入口 | 四个页签：检索诊断（召回漏斗、四阶段分面图、准入判定、命中词分解）、门槛分析、语料与切片、索引状态；不读写记录库 | `tests/test_rag_lab.py`：检视三态、阈值、脱敏、页签分支与分解一致性 |

**阶段 5 已通过本地离线回归；真实 DeepSeek live 未验证。** 四个入口共用同一套 `rag.KnowledgeInvoker`，区分有出处、无证据和指南不可用；各入口的审批和记忆流程仍独立。旧的 `src/rag` 已删除，旧 Graph CLI 改用同一套检索，其 40 条评估已重跑通过；旧 Graph 不是自主 CLI 每次写入前的必经层。

## 自主 Agent 与统一 RAG（阶段 5）

启动自主 agent（离线零密钥即可演示工具循环）：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline
```

演示话术：`刚喝了120毫升` → `propose_record` 回显草稿（无业务写入）→ `确认` → **宿主**调用 `commit_record` 落库并记审计 → `今天喝了多少奶` → `query_records` 查询真实记录 → `撤销` → **宿主**执行 `undo_last`。再问 `什么时候添加辅食` 查看引用，问 `火星上有水吗` 查看无依据拒答。离线时提案和查询由 RuleClient 选工具；确认与撤销始终不交给模型。

RAG 默认使用 `hash-512` 字面向量 + `lexical-coverage`，Chroma 本地持久化索引，BM25 / 向量扫描 / RRF 在 Python 完成，不走 Chroma ANN。精排先用绝对相关性门槛拒答（PowerShell 可设置 `$env:SLOWNOTE_RAG_LEXICAL_THRESHOLD`，默认 `0.68`），再用相对分排序。接受 `[0, 1]`，配置 `0` 时仍排除零相关证据；空值、非有限值或越界会在启动时报配置错误。正常检索中的缺证据与索引或检索故障分开提示；引用是本地整理的中文摘要，不是 NHS 原文引语。自主 CLI、Streamlit 和旧 Graph CLI 的离线路由均支持「辅食」和「奶瓶」两个短主题；候选需命中章节标题或预置关键词，其他过短查询不因此放行。

同一索引目录的 `.init.lock` 保护 Chroma 首开、构建后回读及旧集合回收；`vectors` 首次从磁盘加载也用这把锁。新版本就绪后，尽力回收已超过 120 秒的旧指南集合，保留当前版、按构建时间排序的最近一个旧版，以及没有有效时间戳的集合。双进程测试覆盖了回读与回收竞争，不代表已做高并发压测。详见 [RAG 并发与回收说明](docs/modules/06-rag.md#5-失败与兜底)。

可选 BGE-M3（稠密分支）或 Cross-Encoder 只能通过 Python 显式注入本地权重；需自备可选依赖和 safetensors 快照，不自动下载或切换。可选权重未验证，默认路径不依赖它们。当前语料只有两份指南、四个小节；Markdown 是导入能力（`kind="wiki"`），不生成知识页。

模块 C 离线演示（建议用独立命名空间）：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline --namespace interview-demo --session feeding-demo --baby demo
```

- `生成周报`：通过本地 MCP 发现并调用只读工具，按北京时间汇总最近七个已结束的自然日；任一对比窗口存在无记录日时不判断趋势。MCP 是工具发现和调用协议；模型看到的是宿主审核后的 function calling schema，写入和撤销仍走宿主事务，不走 MCP。
- `/设置默认奶量 130` → `确认设置` → `还是老样子`：只为当前宝宝保存显式默认量，并据此生成待确认草稿。普通记录不会修改画像；默认值在回显后发生变化时，旧草稿不能提交。
- 显式命名会话使用本地 SQLite checkpoint，只恢复待确认草稿，不恢复授权或聊天历史。同一命名空间、会话和宝宝重启后，先 `/草稿` 重看，再输入 `确认`；草稿有效期为 15 分钟。它不复用旧 Graph 的 LangGraph checkpoint。
- 指南先由 RAG 判定证据是否达标。1–2 条直接展示出处；3 条及以上且配置在线选择器时，健康顾问可筛选，格式错误、超时或异常时回退到达标原候选。合法空选择或越界引用仍拒答。顾问不持有 MCP client、数据库或记录工具；筛选分支仅经 mock 验证，真实 DeepSeek live 未验证。

### 可选实验：Jev 指南快路由（默认关闭）

只在自主 CLI 试点，不改变 Streamlit / 旧 Graph。显式使用 `--jev-synthetic` 才启用，不能与 `--offline` 同用。只有 `什么时候添加辅食？`（正例）、`火星上有水吗？`（拒答对照）两条预置合成问题，在 NFKC 归一化并去除首尾空白后完全匹配，才会将对应白名单字面量发送给 Jev。`guide` 必须同时满足选项概率 ≥ `0.85`、置信度 ≥ `0.80`，阈值尚未标定。其他输入不调用 Jev，沿用原 harness；有待确认草稿时也跳过 Jev。

通过门槛只触发 `retrieve_guide`，仍走原工具校验、RAG 门槛和顾问；无依据时仍拒答。低置信度、其他意图、超时、限流和异常响应都回到原 agent loop。Jev 不接收对话历史、画像、宝宝 ID、数据库记录或检索证据，不提供工具参数，也不能确认或撤销。

**隐私与验证边界：** Jev 请求只发送固定的白名单文本，不透传原始输入。白名单不约束 DeepSeek：在线模式的原有回退与顾问仍可能处理本轮文本，因此整场演示只用合成数据。真实启用需在进程环境设置 `TYPESAFE_API_KEY`，并按原方式配置 DeepSeek（用于回退和在线顾问）。默认离线演示不需要密钥。`--trace` 只记录固定路由状态和耗时，不记录文本、密钥或概率；DeepSeek token 账本不包含 Jev 用量。本轮只用 mock transport 验证协议、回退与权限，未验证真实调用、准确率、提速或费用。

## 五层架构

| 分层 | 职责 | 代码入口 |
| --- | --- | --- |
| 交互 | 文字直入；浏览器录音经 ASR 转文字；回显、确认、结论 | `app/`、`src/agents/main_agent.py` |
| 认知 | 意图置信度、路由、异常值检查和写前反思 | `src/graph/`、`src/guardrails/` |
| 能力 | 结构化参数、服务端工具、MCP、周报技能、健康顾问 | `src/tools/`、`src/skills/`、`src/agents/` |
| 知识 | SQLite 会话 checkpoint、结构化宝宝画像、本地 Chroma 与可追溯指南 | `src/memory/`、`rag/`、`data/` |
| 评估 | 标注集、离线评估、成本延迟账本；本地脱敏日志 | `src/evals/`、`src/observability/` |

```mermaid
flowchart TD
    Input[交互：文字或语音转写] --> Context[知识：读取当前会话和宝宝画像]
    Context --> Route{认知：判意图并路由}
    Route -->|低置信度| Clarify[反问，不执行]
    Route -->|记录| Draft[能力：模型提出结构化草稿]
    Draft --> Review{认知：范围与语义自检}
    Review -->|异常或有歧义| Clarify
    Review -->|可提交确认| Confirm{交互：回显草稿并等待确认}
    Confirm -->|同会话批准原版本| Write[能力：服务端校验并幂等写入 SQLite]
    Confirm -->|取消或需要更正| NoWrite[不写；更正后重新回显]
    Route -->|查询| Read[能力：本地只读查询]
    Route -->|周报| Report[能力：周报技能聚合本地记录]
    Route -->|指南问答| Search{知识：Chroma 有可引用证据？}
    Search -->|有| Advisor[能力：只读健康顾问]
    Search -->|无| Refuse[拒答：说明缺少依据]
    Clarify --> Reply[交互：输出当前结果]
    NoWrite --> Reply
    Write --> Reply
    Read --> Reply
    Report --> Reply
    Advisor --> Reply
    Refuse --> Reply
    Reply --> Trace[评估：脱敏链路与结果]
```

图为旧 Graph 的演示链路；自主 CLI 改用独立的 harness 工具循环和宿主审批。关键边界是**模型提出参数，不批准、不执行写入**。例如「刚喝了 120 毫升」先生成草稿，检查时间、数量和单位，再回显。用户明确确认同一版本，服务端才允许写入；更正后必须重新确认。若用户问「最近喝了多少」，走 SQL 只读聚合，不检索指南。若问「这种波动说明什么」，指南无依据时拒答，不用模型常识补空白。在评估捕获范围内，节点状态贯穿全链路，包括确认中断、恢复或失败；普通交互默认不落 trace 文件。Harness 六层覆盖、前馈/反馈边界和厚薄取舍见 [Harness 覆盖对照](docs/harness-coverage.md)。

## 十个技术点如何解决业务问题

下表按**实际入口归属**标注，技术点并不意味着每套入口都完整实现；RuleClient 是离线替身，真实 DeepSeek live 未验证。指标分母与不能外推的边界见 [面试评分卡](docs/interview-scorecard.md)。

| 技术点 | 业务锚点与取舍 | 主要实现归属 |
| 1. 意图识别 | 「今天喝奶了吗」是查询，不是记录；低置信度或冲突时应澄清。 | 旧 Graph：分类/门控；harness：RuleClient 离线替身，Jev 仅白名单 guide/other hint |
| 2. Function calling | 提取「120 mL」等结构化参数；服务端校验 schema 和业务规则。模型没有数据库凭证，参数不是执行授权。 | harness：结构化提案与严格校验；在线模型未验证 |
| 3. MCP | Function calling 管模型提议；MCP 管应用发现/调用工具。 | 旧 Graph：授权写经 MCP stdio；harness：MCP 读工具，宿主本地事务写入 |
| 4. Skill | 周报固化读取、聚合与覆盖说明；简单查询无需 Skill。 | 旧 Graph 与 harness：各自周报路径；harness 纳入独立评估 |
| 5. Sub-agent | 健康顾问只基于候选证据，不做诊断。 | 旧 Graph / harness 顾问路径；非 MCP 写权限 |
| 6. RAG | 指南有出处才答，无据拒答。 | 四个入口共用 `rag.KnowledgeInvoker`：混合检索、精排准入、三态与出处 |
| 7. 两层记忆 | checkpoint 恢复待确认草稿；画像保存已确认默认值。 | 旧 Graph 与 harness：各自状态/画像实现，入口隔离 |
| 8. 反思自检 | 数量和单位先经确定性规则校验；异常值先澄清。 | 旧 Graph：可选模型复核；harness：宿主/规则护栏，不声称 LLM 自检 |
| 9. 评估体系 | 两组 40 条分母独立；具体指标定义见评分卡。 | 旧 Graph：`src.evals.run`；harness：`src.evals.harness_run`；Streamlit AppTest 独立 |
| 10. 可观测性 | 本地脱敏链路与成本/延迟账本；远程 LangSmith 未启用。 | 旧 Graph 与 harness 各自报告/trace；P50/P95 仅本机单次观测 |

## 本地运行与验证

Windows x64 / CPython 3.12。`requirements.txt` 精确锁定直接和间接依赖；`requirements.in` 记录直接依赖约束。已创建 `.venv` 的本地工作区可以直接运行离线命令，不需要 API 密钥。

```powershell
# 仅在尚未创建虚拟环境时执行前两条（需已安装 Python 3.12）
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 离线验证：只编译拓扑、输出 Mermaid 并运行拓扑与文字功能回归测试
.\.venv\Scripts\python.exe -B -m src.graph
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

用 `uv venv` 创建的环境也可用 `uv pip sync requirements.txt --python .venv\Scripts\python.exe` 安装锁定依赖。锁文件针对 Windows x64 / Python 3.12。

### 启动 Streamlit 本地工作台（不需要密钥）

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Streamlit 默认选「本地演示」，与自主 CLI 共用同一套 harness：多轮历史、工具循环与审批写入都在同一条链路上。用 `什么时候添加辅食？` 查看指南摘要及章节出处；用 `火星上有水吗？` 验证缺少依据时拒答。无法识别的问句会请你说明类别、数量和单位。指南索引或检索故障会单独显示「指南暂不可用」，不当作无证据。每次操作都会重新打开 runtime 并检查索引版本，暂不缓存跨轮 Chroma 客户端。

页面与自主 CLI 共用 `data/runtime/harness-{offline,online}-records.sqlite3` 及同名的 context 库；旧 Graph 的 `offline-records.sqlite3` 保留为对照，不再由页面读写——旧库里已确认的记录不会出现在页面上。对话历史另存 `harness-{offline,online}-dialog.sqlite3`（只保留最近 400 条消息）：刷新页面后，网址里的会话句柄相同，页面会从该库读回历史并显示「已接续此前 N 轮对话」，接着问仍然记得上一轮说过的事。删掉这个库只会丢掉这段对话，不影响已确认的记录。

旧 Graph CLI（仍用旧检索）：`.\.venv\Scripts\python.exe -B -X utf8 -m app.cli --offline`。默认上海时区；CLI 支持 `--timezone`。CLI 命令为 `/确认`、`/取消`、`/更正`、`/退出`。如需恢复同一草稿，用 `--session <启动时显示的ID>` 重启；浏览器刷新则保留网址中的会话句柄。会话句柄不是账户认证，请勿分享；仅在本机单进程演示。业务记录已确认后保持持久化，checkpoint 只留待确认草稿，完成或取消后清除。

| 演示输入 | 预期结果 |
| --- | --- |
| `刚喝了 120 毫升` / `体重 6.8 kg` / `身高 65 cm` | 回显结构化草稿，未确认不落库 |
| `日记：下午散步` / `自定义：会挥手了` | 原文保留、不扩写，再等待确认 |
| `今天喝了多少奶？` / `最近7天喝了多少奶？` | 查询本地奶量；缺记录不等于未喂养 |
| `今天的成长记录` / `今天的日记` / `今天的自定义记录` | 查看当天对应记录 |
| `生成周报` | 旧 Graph：含今天及前六天，按日统计、标记漏记；harness 周报则只用最近七个已结束的自然日。两者都不从记录推断健康 |
| `什么时候添加辅食？` / `指南：火星上有水吗？` | 前者返回指南摘要和出处；后者证据为空，拒答 |
| `还是老样子` | 仅使用在画像里主动保存的默认奶量；未设置或版本冲突则要求重述 |
| `刚喝了 800 毫升` | 超出演示范围，要求核对而不写入；该范围不是健康建议 |

默认采用明确的单意图句式，不做多条拆分、时间补录、随意单位换算或医学推断。在画像中保存默认奶量后，明确说出的本次奶量仍优先，且不自动改写默认值。

### 本地录音与 ASR

Streamlit 的“录音”页先录制 WAV，使用 Vosk 离线识别。点击“本地转写”后先校对或修改转写文本，再点提交；即便是语音记录，也必须另点“确认写入”。原始音频不保存到项目文件、不进入 checkpoint、不上传给 DeepSeek。带中文数字的识别结果如不符合记录句式，请在校对框改为阿拉伯数字。

复现语音入口：从 [Vosk 官方模型页](https://alphacephei.com/vosk/models) 下载 `vosk-model-small-cn-0.22.zip`，解压至 `data/runtime/vosk-model-small-cn-0.22`，确保目录内有 `am/final.mdl`。模型不入 Git；无麦克风或未装模型时可直接打字。浏览器麦克风需用户授予权限，最多提交 30 秒的音频给本地 ASR。

### 可选 DeepSeek 模式

- **RuleClient**：自主 CLI 的离线确定性替身，不是 LLM；验证的是本地工具、审批、事务、检索和拒答。
- **Mock transport**：由测试伪造 HTTP 响应，验证 OpenAI 兼容请求、异常协议拒绝和脱敏 trace，不访问真实服务，不证明模型表现。
- **真实 DeepSeek live：未验证。** 项目有可选在线接口，本轮没有发请求。若以后单独验证，请只使用合成输入；在线模型会接收业务文本，harness 的部分决策还会看到当前工具响应。不要使用真实育儿数据。

旧 Graph 的审批后写入走受授权的 MCP stdio；这不是自主 CLI 的写入路径。Harness 中 MCP 只用于查询、周报等读操作，确认写入与撤销由本地 SQLite 事务和审计管理。健康顾问只对候选指南证据做选择，不接 MCP client，不访问宝宝记录，也不展示模型自由生成的正文。

### 两套离线评估：各 40 条，分母独立

**旧 Graph：**

```powershell
# 全量离线：写入 data/runtime/eval/report.json 与 report.trace.jsonl
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.run

# 单例：换文件名保留全量结果；展示同一 run 内先暂停、后确认、再调用 MCP 写库
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.run --case SN-01 --output data/runtime/eval/confirmation.json
$trace = Get-Content -Raw data/runtime/eval/confirmation.trace.jsonl | ConvertFrom-Json
$trace | Select-Object case_id, run_id
$trace.spans | Format-Table id, parent, layer, name, status, duration_ms
```

**自主 harness：**

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.harness_run
# 可选：导出 JSON 到新的运行报告文件，不覆盖已有文件
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.harness_run --output data/runtime/harness-eval-final.json
```

两套评估都使用合成开发回归样本，每例隔离 SQLite / Chroma；报告与脱敏 trace 不入 Git。P50/P95 是本机单次观测，不是 SLO。结果分别见 [旧 Graph 评估](docs/eval-results.md) 和 [自主 harness 评估](docs/harness-eval-results.md)，不合并分母、不外推线上准确率。在线 DeepSeek、真实浏览器录音、可选 BGE-M3 和 Cross-Encoder 权重不在本轮验收范围；另见 [面试讲解稿](docs/interview.md)、[审查问题闭环表](docs/review-closure.md) 和 [Harness 覆盖对照](docs/harness-coverage.md)。

## 演示录屏计划（尚未录制）

演示资产：[模块索引（面试导航）](docs/modules/README.md) · [文件地图（逐文件说明）](docs/file-map.md) · [工程踩坑录](docs/pitfalls.md) · [离线 CLI 面试脚本](docs/demo-script.md) · [实际运行证据](docs/demo-evidence-20261126.md) · [录屏前 PowerShell 自检](scripts/verify_interview_demo.ps1) · [面试评分卡](docs/interview-scorecard.md) · [审查闭环表](docs/review-closure.md) · [Harness 覆盖对照](docs/harness-coverage.md) · [项目结构与导航](docs/project-structure.md) · [RAG 可视化说明](docs/rag-lab.md)。

1. 输入「刚喝了 120 毫升」，展示结构化草稿和确认回显；先取消并验证没有新增，再提交并查到新记录。
2. 用「还是老样子」对比有已确认默认值与无默认值时的行为；再演示异常值被拦住。
3. 展示只读周报，以及一次带出处的指南问答和一次无依据拒答。
4. 对照一条脱敏 trace 或本地日志讲清路由、工具、时延，再展示评估和一个失败复盘。

## 分阶段交付

1. **骨架**：独立 Git、虚拟环境、锁文件、五层状态与节点契约、交付物占位。
2. **最小文字闭环**：DeepSeek、混合意图、参数提取、一个喂养写工具和一个查询工具、确认与本地 SQLite。
3. **补齐能力**：MCP、周报、只读健康顾问、指南 RAG、两层记忆、反思自检、Streamlit 与录音入口。
4. **评估与讲解**：40 条标注集、指标、脱敏 trace 或日志、成本延迟账本、面试讲解和失败复盘。

5. **自主 CLI 与统一 RAG**：本地 harness、宿主授权与审计、单套检索链路、独立 40 条离线评估；协议有 mock 覆盖，DeepSeek live 未验证。

每阶段结束先验证并停下，不自动进入下一阶段。
