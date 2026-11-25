# SlowNote Agent

AI 产品经理面试作品集：用一句话记录喂养、成长、日记或自定义事件，也能回查近期记录、生成周报，或询问有来源的育儿信息。只做本地演示，不部署、不接小程序和生产数据库。所有演示业务数据都使用合成样本。

**当前：阶段 2，最小文字闭环。** 命令行可提议喂养记录、校验并回显、等待明确确认、写入本地 SQLite，再只读核对奶量。DeepSeek 可配置，另有不联网的规则演示模式。语音、MCP、周报、RAG、长期画像及评估仍未实现。

## 五层架构

| 分层 | 职责 | 代码入口 |
| --- | --- | --- |
| 交互 | 文字直入；浏览器录音经 ASR 转文字；回显、确认、结论 | `app/`、`src/agents/main_agent.py` |
| 认知 | 意图置信度、路由、异常值检查和写前反思 | `src/graph/`、`src/guardrails/` |
| 能力 | 结构化参数、服务端工具、MCP、周报技能、健康顾问 | `src/tools/`、`src/skills/`、`src/agents/` |
| 知识 | SQLite 会话 checkpoint、结构化宝宝画像、本地 Chroma 与可追溯指南 | `src/memory/`、`src/rag/`、`data/` |
| 评估 | 标注集、离线评估、成本延迟账本；本地日志或可选 LangSmith | `src/evals/` |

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

图为目标行为。关键边界是**模型提出参数，不批准、不执行写入**。例如「刚喝了 120 毫升」先生成草稿，检查时间、数量和单位，再回显。用户明确确认同一版本，服务端才允许写入；更正后必须重新确认。若用户问「最近喝了多少」，走 SQL 只读聚合，不检索指南。若问「这种波动说明什么」，指南无依据时拒答，不用模型常识补空白。运行入口贯穿全链路记录节点状态，包括确认中断或失败，不等到最终结论才记日志。

## 十个技术点如何解决业务问题

| 技术点 | 业务锚点与取舍 | 阶段 |
| --- | --- | --- |
| 1. 意图识别 | 「今天喝奶了吗」是查询，不是记录。结合 LLM 分类、规则兜底和置信度阈值；证据冲突或信心不足时反问。 | 2 |
| 2. Function calling | 提取「120 mL」等结构化参数；服务端校验 schema 和业务规则。模型没有数据库凭证，参数不是执行授权。 | 2 |
| 3. MCP | 让语音和文字等入口复用记录、查询、统计工具，客户端动态发现后仍按白名单过滤。Function calling 管“模型如何提议调用”，MCP 管“应用如何发现并调用外部工具”；单一入口用本地函数也足够。 | 3 |
| 4. Skill | 周报把读取、聚合、标注缺失与撰写固化为一个可复用流程。一次简单查询无需 Skill；漏记不等于没发生。 | 3 |
| 5. Sub-agent | 健康顾问有独立提示词和只读白名单，与记录写入隔离；不做诊断。查询一个数字无需子代理。 | 3 |
| 6. RAG | 指南问答返回带出处和章节的证据；无命中或相关性不足就拒答。记录查询和统计无需向量库。 | 3 |
| 7. 两层记忆 | SQLite checkpoint 按会话恢复待确认草稿；长期画像保存用户明确确认的默认值。「老样子」无默认就问；当轮明确值优先但不改长期默认，冲突时不静默覆盖。 | 2 预留会话确认；3 持久化与画像 |
| 8. 反思自检 | 确定性规则检查数量与单位；LLM 补做原话与草稿的语义核对，不能推翻硬校验。异常值先反问，不自动猜测或改值。 | 2 基础校验；3 自检 |
| 9. 评估体系 | 40 条标注覆盖写入、追问、只读、拒答和失败路径。分别测意图准确率、槽位 F1、工具成功率、幻觉率、端到端完成率，核对实际 SQLite 副作用。 | 4 |
| 10. 可观测性 | 用本地脱敏日志或可选 LangSmith 展示一次调用链；记录耗时、token 与成本。演示不上传真实育儿数据，默认关闭远程 tracing。 | 4 |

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

用 `uv venv` 创建的 venv 默认不含 pip，安装或重建可改用 `uv pip sync requirements.txt --python .venv\Scripts\python.exe`。在 Windows x64 / Python 3.12 上更新锁文件使用 `uv pip compile requirements.in --python .venv\Scripts\python.exe --python-platform x86_64-pc-windows-msvc --no-header -o requirements.txt`，不把另一平台的解析结果混入这个锁文件。可选预览入口（只显示占位，不进行模型调用）：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

### 文字闭环：离线模式（推荐先试）

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m app.cli --offline
```

| 操作 | 输入示例 | 预期行为 |
| --- | --- | --- |
| 查基线 | `今天喝了多少奶？` | 返回本地记录数与奶量；空库会明确说明缺少记录 |
| 提议记录 | `刚喝了 120 毫升` | 回显宝宝、时间、类别和数量；此时没有新增记录 |
| 取消或更正 | `/取消` 或 `/更正` | 不落库；更正须重新输入整条记录、重新确认 |
| 确认 | 重输 `刚喝了 120 毫升`，再输入 `/确认` | 写入一条本地记录 |
| 查结果 | `今天喝了多少奶？` | 较基线增加 1 次、120 mL |
| 验证失败分支 | `刚喝了 800 毫升` 或 `还是老样子` | 反问而非猜测；不新增 |
| 退出 | `/退出` | 已确认记录保留；待确认草稿随进程丢弃 |

查询支持今天、昨天、最近 7 个自然日（含今天），默认按 `Asia/Shanghai`，可用 `--timezone Europe/London` 等 IANA 时区覆盖。喂养仅接受明确的“刚喝了/喂了 + 整数毫升”句式（如 `喂了90ml`），以输入时间记录。1–500 mL 是演示的输入范围，不是健康建议。不支持多个意图、补录相对日期、其它记录类型或指南问答。离线模式不模拟真实模型推理，也不读取 `.env`；记录持久化在 `data/runtime/offline-records.sqlite3`。

### 启用 DeepSeek

```powershell
# 首次才复制。若已有 .env，请直接编辑，不要覆盖它。
Copy-Item .env.example .env
# 在 .env 设置自己的 DEEPSEEK_API_KEY 后运行：
.\.venv\Scripts\python.exe -B -X utf8 -m app.cli
```

默认用 `deepseek-v4-flash`，请求发往 DeepSeek 官方 OpenAI 兼容端点。只输入合成样本：线上模式会将输入文字发送给 DeepSeek 做分类和提参；不会发送 SQLite 记录、确认草稿或数据库凭证。不需要 LangSmith，远程 tracing 在阶段 2 强制关闭。在线演示库默认 `data/runtime/records.sqlite3`，和离线演示库隔离；所有运行文件和密钥均不提交。

在线模式用 LLM 分类，服务不可用时用完整句式规则兜底；置信度低于 0.75 或分类与规则冲突就反问。记录分支只让模型调用无副作用的 `propose_feeding` 参数契约，服务端核对原话、类型和范围。即使分类靠规则兜底，在线提参失败也不会偷偷转成写入。只有用户在当前会话批准原草稿后，服务端才能触发幂等 SQLite 写入。阶段 2 使用进程内 checkpointer 承接确认中断；持久化 checkpoint 与长期画像留到阶段 3。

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
