# 04 · 工具与 MCP

> **状态：已实现** ｜ 代码：`harness/tools.py`（204 行）、`src/tools/mcp_server.py`、`src/tools/mcp_client.py`、`src/tools/grants.py` ｜ 验证：`tests/test_harness.py`、`tests/test_scaffold.py`

## 0. 速览（面试先看这一屏）

**技术路线**

```text
工具定义（7 个注册 / 4 种 kind，模型可见 5 个）
  → ① 注册表按 kind 过滤 → 模型只看到 read + proposal（commit / undo 连签名都拿不到）
  → ② schemas() 生成 JSON Schema（严格模式，additionalProperties=false）→ 可按路由收窄成子集
  → ③ 调用：registry.call() 校验 kind + 参数 → 越权返回 not_allowed，整批不执行
  → ④ 写入：draft_version（内容摘要）+ write_grant（HMAC-SHA256 签名）双校验
  → ⑤ MCP stdio 暴露：read 进程只注册读工具，SQLite 以 readonly 打开
```

**技术栈与模型**：自建 `ToolRegistry` + JSON Schema（严格校验，多余字段直接拒）· MCP 1.30 官方 SDK（stdio）· HMAC-SHA256 + `hmac.compare_digest` · SQLite `readonly=True` · **模型不参与权限判断**，它只提参数

**核心要点**

1. **三层防线互相独立**：看不见（`MODEL_KINDS` 过滤）→ 调不动（`registry.call()` 校验 kind）→ 想伪造也不行（grant 需要宿主持有的 secret）。任一层单独成立。
2. **不靠提示词当安全边界**：`commit_record` / `undo_last` 根本不在 tools 列表里，模型不知道它们存在，而不是「告诉它别调」。
3. **MCP scope 是进程级隔离**：`build_mcp_server(read, write=None)` 让 read 进程里没有写工具的代码路径，不是配置约束。
4. **schema 是固定开销的一部分**：模型可见 5 个工具；知识查询拆成目录和读页两步，详情按需加载。

**关键参数**：7 个注册工具（read 4 / proposal 1 / commit 1 / undo 1）· 4 种 kind · 模型可见 5 个

## 1. 职责边界

**负责**

- 工具注册与 JSON Schema 校验（严格模式，多余字段直接拒绝）
- 四类权限分级：`read` / `proposal` / `commit` / `undo`
- 决定模型能看到哪些工具（`MODEL_KINDS = {read, proposal}`）
- 通过 MCP 以 stdio 暴露能力，read 与 write 用**不同进程、不同 scope**

**不负责**

- 业务语义校验（属 07 安全边界）
- 谁来决定确认（属 01 循环，宿主裁决）

## 2. 七个注册工具

| 工具 | kind | 模型可见 | 作用 |
|---|---|---|---|
| `query_records` | read | 是 | 查询本地记录统计 |
| `list_guide_pages` | read | 是 | 列出短目录，作为知识查询第一步 |
| `read_guide_page` | read | 是 | 按本轮目录中的 `page_id` / `section` 读页并返回出处 |
| `weekly_report` | read | 是 | 最近七个已结束自然日的周报 |
| `propose_record` | proposal | 是 | 提出草稿，**不写库** |
| `commit_record` | commit | **否** | 执行已批准草稿 |
| `undo_last` | undo | **否** | 撤销本会话最近一次写入 |

模型只拿到 `read` + `proposal` 的 schema。`commit` / `undo` **根本不出现在 tools 列表里**——不是靠提示词约束"不要调"，而是模型不知道它们存在。

## 3. 权限如何落到代码

三层防线，任一层独立成立：

1. **不可见**：`MODEL_KINDS` 过滤，模型拿不到 commit/undo 的签名。
2. **不可调**：`registry.call()` 校验 `spec.kind in allowed`，越权返回 `not_allowed`，整批不执行。
3. **不可伪造**：MCP 写入需要 `draft_version` + `write_grant`，两者都用 `hmac.compare_digest` 比对。

第 3 层最关键：`draft_version(baby_id, turn_id, draft)` 是内容摘要，`write_grant(secret, version)` 是宿主持有的签名。即使有人绕过前两层直接调 MCP，没有 secret 也签不出 grant。

## 4. MCP 的 scope 隔离

```python
build_mcp_server(read, write=None)   # read 实例根本不注册写工具
```

- `--scope read`：只注册查询类工具，且 SQLite 以 `readonly=True` 打开
- `--scope write`：额外注册写入，但**必须提供 grant secret**，否则启动即抛错

这不是配置约束，而是进程级隔离：read 进程不注册写工具。健康顾问只接收候选指南证据，不持有 MCP client。

**自主 Harness 的 MCP 读取会话**：第一次真实读取才启动一个本地子进程。专用线程运行 asyncio 事件循环，串行提交读请求；每次仍做 `list_tools`、检查 `READ_TOOLS` 白名单并实时取数，不缓存工具发现或查询结果。每个读取请求从进入传输层起共享 20 秒预算，包含等锁、启动、发现、读取和断线重试。预算耗尽返回 `LocalToolError`。超时后的子进程清理继续持锁，清理完成后，尚有预算的请求可以启动新进程。

CLI 和其他默认 Harness runtime 退出时显式关闭；Streamlit 用 `st.cache_resource` 按记录库路径复用，释放缓存或进程退出时关闭。默认 `LocalMcpReadTools` 未注入传输时仍逐次启动；旧 Graph 的写路径仍用独立一次性进程与 grant，不进入常驻只读会话。

## 5. 失败与兜底

| 失败模式 | 当前行为 | 可观测 |
|---|---|---|
| 参数缺字段 / 类型错 | schema 校验失败，`invalid_arguments` | 是 |
| 多余字段 | `additionalProperties: False` 直接拒绝 | 是 |
| 调用不存在的工具 | 视为越权，整批拒绝 | 是 |
| 权限不足 | `not_allowed`，不执行任何调用 | 是 |
| grant 不匹配 | `hmac.compare_digest` 失败，拒绝写入 | 是 |
| 工具内部异常 | 捕获为失败结果，不泄漏异常正文 | 是 |

## 6. 选型与放弃

| 方案 | 结论 | 理由 |
|---|---|---|
| 自建注册表 + 严格 schema（当前） | 采用 | 完全可控，便于断言 |
| MCP stdio（官方 SDK） | 采用 | 2026 事实标准，能对接 Claude/Codex 等宿主 |
| 直接把函数暴露给模型 | 放弃 | 无法约束参数，等于放弃权限边界 |
| 靠 system prompt 说"不要写库" | 放弃 | 提示词不是安全边界 |

## 7. 指标与现状

- 注册工具数 7；模型可见 5 个（read 4 / proposal 1），commit 与 undo 不可见
- schema 校验、越权拒绝、grant 校验均有单测覆盖
- MCP 只读回归覆盖三次查询只启动一次、每次重新发现，以及真实子进程退出后的单次重连。性能实测见[工程踩坑录](../pitfalls.md#p-61-mcp-读取每次启动子进程)。
- **未验证**：真实 MCP 宿主（Claude Desktop / Codex）下的端到端连通性，只验证了本地 client 与 server 的协议契约

## 8. 未实现

| 缺口 | 影响 | 备注 |
|---|---|---|
| 模型可见工具只有 5 个 | 展示面刻意收窄到演示业务 | 不以堆工具数量作为能力指标 |
| 无工具级超时 | 慢工具会拖住整个循环 | 需与预算模块一起做 |
| 无工具级重试策略 | 网络类工具失败即终止 | 当前工具都是本地，暂不需要 |
| MCP 未做 server 端鉴权中间件 | 依赖 secret 而非身份 | 本地场景可接受，需说明 |

## 9. 面试问答

**Q：你怎么保证模型不会偷偷写库？**
> 三层。第一层它看不见——`commit_record` 和 `undo_last` 不在它拿到的 tools 列表里。第二层它调不动——注册表校验 kind，越权整批拒绝。第三层就算绕过前两层直连 MCP，写入需要 `draft_version` 加宿主 secret 签出的 grant，`hmac.compare_digest` 比对，签不出来就写不进。我不靠提示词说"请不要写"。

**Q：为什么用 MCP 而不是自己写 RPC？**
> 因为 MCP 现在是对接宿主的事实标准，Claude Desktop、Codex 都能直接挂。自己写 RPC 只在我自己的进程里成立，换个宿主就得重写。而且 MCP 的 scope 隔离正好对上我的 read/write 分级。
