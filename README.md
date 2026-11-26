# SlowNote Agent

AI 产品经理面试作品集：用一句话记录喂养、成长、日记或自定义事件，也能回查近期记录、生成周报，或询问有来源的育儿信息。只做本地演示，不部署、不接小程序和生产数据库。所有演示业务数据都使用合成样本。

**阶段 4 已交付：** 四类记录、周报、指南问答和浏览器录音可在本地演示；附 40 条合成标注、离线对照结果、脱敏 trace、成本延迟账本和面试稿。

**阶段 5（自主 Agent + 完整 RAG）已交付：** 在原确定性图之上新增 `harness/`（自主 agent loop）与 `rag/`（独立 RAG 子系统）。模型在运行时自主选择工具、多轮循环，不再由硬编码 if-else 决定路径；RAG 覆盖切片 → 向量化 → BM25+向量 RRF 粗排 → Cross-Encoder 精排 → 带出处召回，并兼容 LLM Wiki 的三层知识思想。写入采用「自主执行 + 可撤销审计」。原 `src/graph` 保留为确定性安全执行层。

## 自主 Agent 与完整 RAG（阶段 5）

两套引擎并存，职责不同：

| 引擎 | 定位 | 入口 |
| --- | --- | --- |
| `harness/` 自主 agent | 模型在运行时自主选工具、多轮循环；控制流不写死 | `app/agent_cli.py`、`harness/agent.py` |
| `src/graph` 确定性图 | 带确认回显的安全执行层；旧版 40 条评估基于它 | `app/cli.py`、`src/graph/workflow.py` |
| `rag/` 独立检索子系统 | 切片→向量→混合粗排→精排→知识召唤 | `rag/invoke.py` |

启动自主 agent（离线零密钥即可演示工具循环）：

```bash
.\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline
# 有 .env 配 DEEPSEEK_API_KEY 时可去掉 --offline 走真实模型
```

演示话术：`刚喝了120毫升` → agent 自主调 `propose_record` 出草稿 → `确认` → 自主调 `commit_record` 落库并记审计 → `今天喝了多少奶` → 自主调 `query_records` → `撤销` → 自主调 `undo_last` 回滚。每一步打印轮次与工具名，直观展示「模型决策、harness 执行」。

RAG 可插拔后端（面试讲取舍）：默认 `hash-512` + `lexical-coverage` 零依赖开箱即跑；装 `FlagEmbedding` 并下载权重后自动升级为 `BGE-M3` 向量 + `bge-reranker-v2-m3` 精排。8GB 显存可跑但不要与生成模型同时驻留。

## 五层架构

| 分层 | 职责 | 代码入口 |
| --- | --- | --- |
| 交互 | 文字直入；浏览器录音经 ASR 转文字；回显、确认、结论 | `app/`、`src/agents/main_agent.py` |
| 认知 | 意图置信度、路由、异常值检查和写前反思 | `src/graph/`、`src/guardrails/` |
| 能力 | 结构化参数、服务端工具、MCP、周报技能、健康顾问 | `src/tools/`、`src/skills/`、`src/agents/` |
| 知识 | SQLite 会话 checkpoint、结构化宝宝画像、本地 Chroma 与可追溯指南 | `src/memory/`、`src/rag/`、`data/` |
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

图为演示链路。关键边界是**模型提出参数，不批准、不执行写入**。例如「刚喝了 120 毫升」先生成草稿，检查时间、数量和单位，再回显。用户明确确认同一版本，服务端才允许写入；更正后必须重新确认。若用户问「最近喝了多少」，走 SQL 只读聚合，不检索指南。若问「这种波动说明什么」，指南无依据时拒答，不用模型常识补空白。在评估捕获范围内，节点状态贯穿全链路，包括确认中断、恢复或失败；普通交互默认不落 trace 文件。

## 十个技术点如何解决业务问题

| 技术点 | 业务锚点与取舍 | 阶段 |
| --- | --- | --- |
| 1. 意图识别 | 「今天喝奶了吗」是查询，不是记录。结合 LLM 分类、规则兜底和置信度阈值；证据冲突或信心不足时反问。 | 2 |
| 2. Function calling | 提取「120 mL」等结构化参数；服务端校验 schema 和业务规则。模型没有数据库凭证，参数不是执行授权。 | 2 |
| 3. MCP | 让语音和文字等入口复用记录、查询、统计工具，客户端动态发现后仍按白名单过滤。Function calling 管“模型如何提议调用”，MCP 管“应用如何发现并调用外部工具”；单一入口用本地函数也足够。 | 3 |
| 4. Skill | 周报把读取、聚合、标注缺失与撰写固化为一个可复用流程。一次简单查询无需 Skill；漏记不等于没发生。 | 3 |
| 5. Sub-agent | 健康顾问有独立提示词和只读白名单，与记录写入隔离；不做诊断。查询一个数字无需子代理。 | 3 |
| 6. RAG | 指南问答返回带出处和章节的证据；无命中或相关性不足就拒答。记录查询和统计无需向量库。 | 3 |
| 7. 两层记忆 | SQLite checkpoint 按会话恢复待确认草稿；长期画像保存用户明确确认的默认值。「老样子」无默认就问；当轮明确值优先但不改长期默认，冲突时不静默覆盖。 | 2 内存确认；3 持久化与画像 |
| 8. 反思自检 | 确定性规则检查数量与单位；LLM 补做原话与草稿的语义核对，不能推翻硬校验。异常值先反问，不自动猜测或改值。 | 2 基础校验；3 自检 |
| 9. 评估体系 | 40 条标注覆盖写入、追问、只读、拒答和失败路径。分别测意图准确率、槽位 F1、工具成功率、幻觉率、端到端完成率，核对实际 SQLite 副作用。 | 4 |
| 10. 可观测性 | 用本地脱敏日志展示一次调用链，记录耗时、token 与成本；本项目不上传 trace，远程 LangSmith 未启用。 | 4 |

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

### 启动本地工作台（不需要密钥）

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

也可用命令行：`.\.venv\Scripts\python.exe -B -X utf8 -m app.cli --offline`。默认上海时区；CLI 支持 `--timezone`。CLI 命令为 `/确认`、`/取消`、`/更正`、`/退出`。如需恢复同一草稿，用 `--session <启动时显示的ID>` 重启；浏览器刷新则保留网址中的会话句柄。会话句柄不是账户认证，请勿分享；仅在本机单进程演示。业务记录已确认后保持持久化，checkpoint 只留待确认草稿，完成或取消后清除。

| 演示输入 | 预期结果 |
| --- | --- |
| `刚喝了 120 毫升` / `体重 6.8 kg` / `身高 65 cm` | 回显结构化草稿，未确认不落库 |
| `日记：下午散步` / `自定义：会挥手了` | 原文保留、不扩写，再等待确认 |
| `今天喝了多少奶？` / `最近7天喝了多少奶？` | 查询本地奶量；缺记录不等于未喂养 |
| `今天的成长记录` / `今天的日记` / `今天的自定义记录` | 查看当天对应记录 |
| `生成周报` | 近七个自然日（含今天）、有记录天数、每日统计和记账建议；不从记录推断健康 |
| `什么时候添加辅食？` / `指南：火星上有水吗？` | 前者返回指南摘要和出处；后者证据为空，拒答 |
| `还是老样子` | 仅使用在画像里主动保存的默认奶量；未设置或版本冲突则要求重述 |
| `刚喝了 800 毫升` | 超出演示范围，要求核对而不写入；该范围不是健康建议 |

默认采用明确的单意图句式，不做多条拆分、时间补录、随意单位换算或医学推断。在画像中保存默认奶量后，明确说出的本次奶量仍优先，且不自动改写默认值。

### 本地录音与 ASR

Streamlit 的“录音”页先录制 WAV，使用 Vosk 离线识别。点击“本地转写”后先校对或修改转写文本，再点提交；即便是语音记录，也必须另点“确认写入”。原始音频不保存到项目文件、不进入 checkpoint、不上传给 DeepSeek。带中文数字的识别结果如不符合记录句式，请在校对框改为阿拉伯数字。

复现语音入口：从 [Vosk 官方模型页](https://alphacephei.com/vosk/models) 下载 `vosk-model-small-cn-0.22.zip`，解压至 `data/runtime/vosk-model-small-cn-0.22`，确保目录内有 `am/final.mdl`。模型不入 Git；无麦克风或未装模型时可直接打字。浏览器麦克风需用户授予权限，最多提交 30 秒的音频给本地 ASR。

### 可选 DeepSeek 模式

首次将 `.env.example` 复制为项目内 `.env`（已有 `.env` 则编辑而不覆盖），配置 `DEEPSEEK_API_KEY`。界面选择 DeepSeek，或在 CLI 删除 `--offline`。只输入合成文字：线上模式会向官方 API 发送分类、提参、自检所需的文字；指南问答会附上本地公开摘要以供选择。不会发送账号密钥以外的本地凭证、SQLite 记录、原始录音或整个画像。记录／画像／checkpoint 各自用独立 SQLite 文件，在线与离线也分开；远程 tracing 目前强制关闭。

DeepSeek Function calling 只允许提出喂养参数（不注册真实写工具）；核对原话和数值、执行范围校验后，在线的第二次 LLM 语义复核只能阻断。之后，只有用户批准当前草稿，Graph 的写节点才通过 MCP stdio 发出带授权的写请求。健康顾问是独立子图，只注入读能力，所注入的 MCP client 仍受只读工具白名单限制；一般指南问答不读取宝宝数据。在线顾问仅可选已有来源 ID，输出直接引用本地审核摘要。Chroma 使用本地字符片段向量、按指南小节索引和阈值拒答，仅覆盖小型演示语料，并非通用语义或健康问答系统。

### 复现 40 条评估与一条完整 trace

```powershell
# 全量离线：写入 data/runtime/eval/report.json 与 report.trace.jsonl
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.run

# 单例：换文件名保留全量结果；展示同一 run 内先暂停、后确认、再调用 MCP 写库
.\.venv\Scripts\python.exe -B -X utf8 -m src.evals.run --case SN-01 --output data/runtime/eval/confirmation.json
$trace = Get-Content -Raw data/runtime/eval/confirmation.trace.jsonl | ConvertFrom-Json
$trace | Select-Object case_id, run_id
$trace.spans | Format-Table id, parent, layer, name, status, duration_ms
```

每例使用独立 SQLite / Chroma 临时运行目录，不读取演示数据库；回归直接核对真实落库结果。JSON 报告含分母、逐例检查、耗时和成本汇总，JSONL trace 只有案例 ID、随机 run ID、白名单事件名与数值元数据，不包含原话、草稿、宝宝 ID、业务记录或密钥。两个文件都不入 Git。查看 [离线基线与修复对照](docs/eval-results.md)、[评分口径与成本模板](src/evals/report-template.md) 和 [面试讲解稿](docs/interview.md)。

线上评估不属于本次验收。若你明确要对合成标注集发起 DeepSeek 请求，可自行配置项目 `.env`，再加 `--online`（可能计费）；如需成本估算，可提供版本化 `--rates` JSON。远程 LangSmith tracing 保持关闭。

### 已验证与未验证

回归覆盖实际 MCP 动态发现、SQLite checkpoint 重开、版本冲突、周报、Chroma 引用/拒答、音频适配器与脱敏 trace。40 条是用于开发回归的合成样本，不是独立测试集，也未人工核验开放问答。当前工作区已安装并成功加载 Vosk 模型；麦克风效果建议录屏前按设备试一次。未使用真实 DeepSeek 密钥。

## 演示录屏计划（尚未录制）

1. 输入「刚喝了 120 毫升」，展示结构化草稿和确认回显；先取消并验证没有新增，再提交并查到新记录。
2. 用「还是老样子」对比有已确认默认值与无默认值时的行为；再演示异常值被拦住。
3. 展示只读周报，以及一次带出处的指南问答和一次无依据拒答。
4. 对照一条脱敏 trace 或本地日志讲清路由、工具、时延，再展示评估和一个失败复盘。

## 分阶段交付

1. **骨架**：独立 Git、虚拟环境、锁文件、五层状态与节点契约、交付物占位。
2. **最小文字闭环**：DeepSeek、混合意图、参数提取、一个喂养写工具和一个查询工具、确认与本地 SQLite。
3. **补齐能力**：MCP、周报、只读健康顾问、指南 RAG、两层记忆、反思自检、Streamlit 与录音入口。
4. **评估与讲解**：40 条标注集、指标、脱敏 trace 或日志、成本延迟账本、面试讲解和失败复盘。

每阶段结束先验证并停下，不自动进入下一阶段。
