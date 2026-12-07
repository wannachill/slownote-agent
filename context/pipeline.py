"""请求拼装：把 system、压缩后的历史、当前输入拼成一次请求，并做出口复核。

顺序：`[system][早前摘要][最近轮原文][当前输入]`

- 稳定段在前、易变段在后，前缀才好被服务端复用（KV cache）。
- 当前输入永远最后一条：位置本身就是「这是你现在要回答的」这个信号。
- 摘要必须在最近轮之前读，否则时间线是倒的。

为什么没有「evidence」段
------------------------
设计稿里的五段式有一节「本轮检索结果」。本项目没做：指南由模型先调用
`list_guide_pages` 再调用 `read_guide_page`，证据作为 `tool` 消息回到对话里。把证据预注入
prompt 会变成第二套注入路径，与工具调用的页面支持检查、三态、溯源全部平行——等于为了
对齐一个概念而造一份重复逻辑。所以这里只有四段，缺的那一段是刻意的。

预算口径只有一处
----------------
`fixed`（system + 本轮工具 schema）与 `current` 都由本模块自己算，调用方传 system
文本和工具列表而不是传 token 数：同一个数字在两处算，早晚会不一致。

出口复核用 `Budget.enforce()` 实测一次。装配阶段推算「应该装得下」不算数，
拼完真的没超才算数。

落盘只影响摘要的来路
------------------
给了 `store` 就先把上一轮的摘要读出来当种子，压缩完再写回去（见 `store` 模块）。
它不改变拼装的段数与顺序，只决定摘要是「增量延长」还是「整段重算」。
"""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .budget import Budget, Plan
from .compact import KEEP_RECENT_TURNS, Compression, compress
from .estimate import estimate_messages, estimate_tool_schemas
from .store import CompressionStore


@dataclass(frozen=True)
class Assembly:
    """一次请求的完整拼装结果。`used` 是实测值，不是推算值。"""

    messages: list[dict[str, Any]]
    plan: Plan
    compression: Compression
    fixed: int
    current: int
    history: int
    used: int

    @property
    def level(self) -> str:
        return self.compression.level

    @property
    def headroom(self) -> int:
        return max(0, self.plan.history_allowance - self.compression.after_tokens)

    def report(self) -> dict[str, Any]:
        """扁平报告，只含整数与枚举，可直接进日志。"""
        return {
            'level': self.level,
            'summary_source': self.compression.summary_source,
            'fixed': self.fixed,
            'current': self.current,
            'history': self.history,
            'history_after': self.compression.after_tokens,
            'used': self.used,
            'kept_turns': self.compression.kept_turns,
            'summary_sentences': self.compression.summary_sentences,
        }


def assemble(
    *,
    system: str,
    tools: Sequence[Mapping[str, Any]],
    history: Sequence[Mapping[str, Any]],
    user_text: str,
    budget: Budget | None = None,
    keep_recent: int = KEEP_RECENT_TURNS,
    store: CompressionStore | None = None,
    session_id: str = "",
) -> Assembly:
    """拼一次请求。装不下硬约束时抛 `BudgetExceeded`，由调用方决定怎么报错。

    `store` 与 `session_id` 同时给才会落盘。缺一个就退回「每轮现算」——没有会话
    身份的调用方（离线演示、单元测试）不该静默写用户文本到磁盘。
    """
    budget = budget or Budget()
    system_message = {'role': 'system', 'content': system}
    fixed = estimate_messages([system_message]) + estimate_tool_schemas(tools)
    current_message = {'role': 'user', 'content': user_text}
    current = estimate_messages([current_message])
    history_tokens = estimate_messages(history)

    cached = store.load(session_id) if store is not None and session_id else None
    plan = budget.plan(fixed=fixed, current=current, history=history_tokens)
    compression = compress(history, plan, keep_recent=keep_recent,
                           seed=cached.seed() if cached is not None else None)
    messages = [system_message, *compression.messages, current_message]
    used = budget.enforce(messages, tools=tools)
    if store is not None and session_id:
        store.remember(session_id, compression)

    return Assembly(messages=messages, plan=plan, compression=compression, fixed=fixed,
                    current=current, history=history_tokens, used=used)
