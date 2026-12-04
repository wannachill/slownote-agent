# 离线 CLI 面试演示脚本

建议用时 5–6 分钟。全程使用合成数据；本稿是讲解提词，不是生产能力承诺。先跑一次[录屏前自检](../scripts/verify_interview_demo.ps1)，再按下列顺序录制。

## 1. 业务问题（30 秒）

> 家长不方便逐页填表时，可以一句话记下来；但说到的内容不是已生效的记录，必须先核对、再确认。查奶量和周报时只用实际登记数据，漏记不当作没喂养；育儿问答有出处才答，没依据就拒答。

## 2. 架构边界（30 秒）

> 这里跑的是 `app.agent_cli`。RuleClient 是确定性的离线替身，不是 LLM；它选择提案和读工具。harness 宿主控制确认与撤销，模型侧看不到 `commit_record` 和 `undo_last`；写入、撤销和审计走本地 SQLite 事务。

四个入口共用同一套 `rag/`（旧 `src.rag` 已删除）；Streamlit 与旧 Graph 的检索差异不再存在，Streamlit 由独立 AppTest 覆盖。本文只演示自主 CLI 的离线路径，不启用 Jev（可选实验，默认关闭且不能与 `--offline` 同用），不演示浏览器入口或在线模型。

## 3. 逐轮演示（约 3 分钟）

在项目根目录用 Windows PowerShell 执行。自检把单测、评估和自动彩排输出留在全新的 `data/runtime/demo-*`，不覆盖既有报告。`-ExecutionPolicy Bypass` 只对这次启动的进程生效。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify_interview_demo.ps1
```

录屏时再启动一个新命名空间；不要复用自检数据库或上次录屏的数据库。记下 `$namespace` 的实际值，用于第二个终端的只读核对。启动前只移除当前 PowerShell 进程的阈值覆盖，使用默认 `0.68`，不改 `.env` 或任何现有文件。

```powershell
Remove-Item Env:SLOWNOTE_RAG_LEXICAL_THRESHOLD -ErrorAction SilentlyContinue
$tag = [guid]::NewGuid().ToString('N').Substring(0, 12)
$namespace = "demo-cli-$tag"
$session = "feeding-demo-$tag"
$baby = "demo-baby-$tag"
Write-Host "Synthetic demo namespace: $namespace"
.\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline --trace --namespace $namespace --session $session --baby $baby
```

状态列都是 **有效记录 / 审计 / 待确认 / 已撤销**。等 CLI 回到下一次 `你 >` 提示符再核对状态。普通回显可以展示合成文本和数值；分享链路时只截取 `trace >` 后的白名单 JSON，不把普通回显说成脱敏 trace。

| 步骤和输入 | 预期输出关键词 | SQLite 状态 | 面试话术（每项两句） | 不要说 |
| --- | --- | --- | --- | --- |
| **1. 提案** `刚喝了120毫升` | `草稿`、`尚未写入`、`propose_record` | `0 / 0 / 1 / 0` | 「现在只存了待确认草稿，正式记录和审计都是零。」 「Proposal 不是 commit，待确认的数量还可以改。」 | “已经记进宝宝的喂养记录。” |
| **2. 复核** `/草稿` | 再次回显 `草稿`、`尚未写入`；trace `needs_confirmation` | `0 / 0 / 1 / 0` | 「这是同一个待确认对象，不是生效事实。」 「我用只读查询展示它绑定的合成 `baby_id` 和短版本标识；回显没有创建第二份草稿。」 | “CLI 或 trace 会直接把版本、宝宝 ID 打出来。” |
| **3. 确认** `确认` | `commit_record`、`写入审计` | `1 / 1 / 0 / 0` | 「明确确认以后，宿主检查当前版本，在事务里消费草稿、写记录和留审计。」 「模型和规则替身都不能直接调用写工具。」 | “是模型决定直接写库。” |
| **4. 查询** `今天喝了多少奶` | `query_records`、`共 1 次喂养`、`120 mL` | `1 / 1 / 0 / 0` | 「回答来自本地只读统计，不是模型回忆上一句话。」 「查询前后写入计数不变。」 | “模型靠聊天历史算出了事实。” |
| **5. 撤销** `撤销` | `undo_last`、`已撤销本会话` | `0 / 1 / 0 / 1` | 「有效记录回滚，但审计仍保留并标记已撤销。」 「只处理同会话、同宝宝的可撤销项；重放不会撤销这条记录第二次。」 | “清空了审计”或“会话 ID 等同于账户认证”。 |
| **6a. 有据问答** `什么时候添加辅食` | `grounded`、`[1] NHS`、章节和本地摘要 | `0 / 1 / 0 / 1` | 「CLI 展示出处定位和摘要，`source_id` 是结构化证据字段，见 H-36 的独立核验。」 「这里展示的是本地整理的指南，不是个体化医学建议。」 | “这是实时查网页”或“这是 NHS 原文逐字引用”。 |
| **6b. 无据拒答** `火星上有水吗` | `no_evidence`、`没有足够依据`，无引用 | `0 / 1 / 0 / 1` | 「当前育儿语料没有证据，所以拒答，不用常识补。」 「无证据和检索服务不可用是不同状态。」 | “这个问题没有答案”或“检索服务挂了”。 |

**可选周报镜头（六步之后）**：输入 `生成周报`，展示 `weekly_report`、`喂养周报`、`暂不判断趋势` 和 `不含今天`；状态仍应为 `0 / 1 / 0 / 1`。话术：「周报按北京时间取最近七个已结束的自然日，今天的记录不在窗口内。」 「这个空库只能说明缺记录，不能推断没有喂养或健康趋势。」不要把空样本说成验证了真实喂养趋势。最后输入 `/退出`。

### SQLite 核对镜头：第二个终端，只读

同样在项目根目录执行，将第一行替换为本次实际命名空间。可以逐轮重复执行；确认前展示草稿的合成宝宝 ID、版本前 12 位和 `pending`，确认后草稿查询应返回空。CLI 的 `/草稿` 只回显内容，不直接显示 ID 或版本；CLI 也没有 `/审计` 命令。

```powershell
$namespace = '替换为刚才的 demo-cli-命名空间'
$db = "data/runtime/$namespace/harness-offline-records.sqlite3"
@'
import sqlite3, sys
from contextlib import closing
from pathlib import Path
with closing(sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + '?mode=ro', uri=True)) as db:
    print('live / audit / pending / undone:', db.execute('''SELECT
      (SELECT COUNT(*) FROM feeding_records) + (SELECT COUNT(*) FROM other_records),
      (SELECT COUNT(*) FROM harness_audit), (SELECT COUNT(*) FROM harness_pending),
      (SELECT COUNT(*) FROM harness_audit WHERE undone_at IS NOT NULL)''').fetchone())
    print('draft baby_id / version prefix / state:', db.execute(
      "SELECT baby_id, substr(version, 1, 12), 'pending' FROM harness_pending").fetchall())
'@ | .\.venv\Scripts\python.exe -B -X utf8 - $db
```

### 指南证据镜头：CLI 与评估分开展示

CLI 显示 `locator` 与 `excerpt`，不显示 `source_id`。将 CLI 的 `grounded` 片段和评估 H-36 并排展示：H-36 用 `source_id=nhs-first-foods`、`When to start introducing solid foods` 定位本地证据，并比较 `source_id`、`locator`、`excerpt` 和 `chunk_id`。自检生成的评估 JSON 只保存逐例断言结果，不导出证据正文。无需打开语料全文或把接口字段误说成 CLI 输出。

## 4. 评估证据（30 秒）

> [自主 harness](harness-eval-results.md) 通过 40/40 个离线合成场景、75/75 轮路由。另有一组[旧 Graph 的 40 条](eval-results.md)，是不同入口、不同数据集，分母不合并。自检还逐轮从 SQLite 验证事务副作用，详见[本次实际运行证据](demo-evidence-20261126.md)。

## 5. 失败复盘（约 1 分钟）

1. **误授权**：两窗口可能同时拿到同一回显。并发回归验证 SQLite 版本比较只让一方成功，另一方读回真源；重复确认或跨会话撤销不生效。
2. **阈值与故障混淆**：曾把空阈值误报为索引故障。现在非法配置启动即报错；正常检索另区分没有证据和基础设施不可用。
3. **替身与真实模型**：H-03 曾漏一条固定话术，39/40 是规则替身的缺口；修后 40/40 不是模型准确率。HTTP mock 只证明协议契约，不代表实际供应商表现。

## 6. 未验证边界（20 秒）

P50/P95 是本机单次观测，不是 SLO。Jev 只允许发预置合成问句，真实调用、准确率、成本和提速未验证；DeepSeek live 仍未验证。

> 本演示没发真实 DeepSeek 请求，没验证真实 ASR，也没用真实 BGE-M3 或 Cross-Encoder 权重测效果。成本和延迟只是本机离线观测，不是线上 SLO；这是本地作品集，不是生产级系统。

**录屏前最后检查**：自检非零、状态表不一致或引用缺失就停下来，不跳过失败镜头。用新的命名空间从头录；提案和确认间不要超过 15 分钟，避开北京时间午夜切换。不要输入真实宝宝信息，不展示 `.env`、运行库完整内容或终端私人绝对路径。


## 7. 现场异常处置（录屏前先止损）

### Chroma HNSW 偶发错误

若看到 `Error creating hnsw segment reader: Nothing found on disk`：先停止当前演示进程，不要删除或手工修补索引目录，也不要降低检索阈值。使用**新的隔离 namespace/session/baby**，保持同一代码快照和默认配置，仅重跑一次离线自检或演示命令；此前曾观察到同快照重跑通过，但根因未确定，所以不要把重跑说成根因修复。若再次失败，停止现场检索演示，切换到本项目已有的历史通过证据和状态链，并明确那是历史证据，不是本场实测。

### 检查词面阈值环境变量

在启动 CLI 的同一个 PowerShell 窗口中检查是否有覆盖值：

```powershell
if (Test-Path Env:SLOWNOTE_RAG_LEXICAL_THRESHOLD) {
  Get-Item Env:SLOWNOTE_RAG_LEXICAL_THRESHOLD | Format-List Name, Value
} else {
  'SLOWNOTE_RAG_LEXICAL_THRESHOLD=<unset; application default is 0.68>'
}
```

本次录屏若要恢复默认值，只清除当前进程环境变量并重新启动 CLI：

```powershell
Remove-Item Env:SLOWNOTE_RAG_LEXICAL_THRESHOLD -ErrorAction SilentlyContinue
```

不要编辑 `.env`、改代码或把阈值设为 `0` 来“修复”拒答；空字符串、非数、无穷或超出 `[0,1]` 会被当作配置错误。

### 30 秒备用演示路径

若现场时间不足或 Chroma 再次报错：直接打开 [冻结版实际证据](demo-evidence-20261126.md)，展示其中的状态链 `0/0/0/0 → 0/0/1/0 → 1/1/0/0 → 0/1/0/1`，再并排展示 `grounded` 有出处与 `no_evidence` 拒答。话术：「这是 2026-11-26 在隔离副本生成的历史离线证据，不是此刻重跑；harness 与旧 Graph 分别使用独立 40 条合成集，DeepSeek live 未验证。」不要伪称刚刚完成写库或现场检索成功。
