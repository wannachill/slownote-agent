"""会话落盘：一个可丢的派生摘要（`CompressionStore`），一个不能丢的对话轮次（`TurnLog`）。

两者是两个库、两种语义，刻意不合并——先读下面第一段，就知道为什么。

摘要落盘买到的不是速度
--------------------
压缩是纯 Python 的抽取，几十微秒，落盘省不到什么计算。真正买到的是**摘要的稳定性**：
不落盘时每轮都从完整历史重算，而 `_select` 在额度紧张时会让旧句输给新句——同一段
历史，第 30 轮压出来的摘要和第 31 轮压出来的不一样，模型看到的事实会凭空消失又出现。
落盘之后摘要只在**新增轮次**上增量延长，已经写进去的事实不会自己改写。

一句话：这不是缓存加速，是给压缩结果一个稳定的过去。知道这个区别，才不会在面试里
把它说成「用缓存优化了性能」。

为什么压缩库里不存原始历史
------------------------
历史是调用方的状态（CLI 的 REPL 列表、页面的 `session_state`）。塞进压缩库就有两份真相，
还要处理并发写与过期。这里只存「从哪一轮到哪一轮、压出了什么」。要老实承认的代价：
抽取式摘要是原句拼接，所以**这个库里确实有用户原话**——它因此和 records 库同级对待：
只在 data/runtime 下、被 gitignore、按会话隔离、可以整个删掉（删了只是回到整段重算，
不会丢记录）。

原始历史后来还是落了盘，但落在另一个库
------------------------------------
页面有一个压缩层解决不了的问题：刷新就失忆。`st.session_state` 一清，界面还挂着草稿，
上下文却空了——用户以为它记得，其实只记得那条草稿。所以本模块多了 `TurnLog`（见文件
末尾），但它刻意用另一个文件（`harness-{mode}-dialog.sqlite3`），因为两者语义正好相反：
压缩库是可丢的派生数据，删了整个库只是回到整段重算；对话库是这段会话的真相，删了这段
对话就真没了。混在一个文件里，用户没法判断「删掉这个文件安不安全」——那才是会出事的地方。

失效只信指纹，不信时间
--------------------
`digest` 是「被摘要覆盖的那几轮」的内容哈希（见 `compact.digest_of`）。历史被改写
（撤销、手工编辑、换会话）时长度照样对得上，但内容已经不是同一段，只有指纹能发现。
所以过期判断不用 TTL：TTL 会让一份完全正确的摘要在 15 分钟后白扔，而指纹不会误杀。
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .compact import Compression, Seed

_SCHEMA = """CREATE TABLE IF NOT EXISTS context_summary (
    session_id TEXT PRIMARY KEY,
    digest TEXT NOT NULL,
    covered INTEGER NOT NULL,
    sentences INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    text TEXT NOT NULL,
    updated_at TEXT NOT NULL
)"""


@dataclass(frozen=True)
class CachedSummary:
    """一条落盘摘要。`session_id` 之外全是派生数据，没有原始历史。"""

    session_id: str
    text: str
    tokens: int
    sentences: int
    covered: int
    digest: str
    updated_at: datetime

    def seed(self) -> Seed:
        return Seed(self.text, self.tokens, self.covered, self.digest, self.sentences)


class CompressionStore:
    """一个会话一行；写覆盖，读整行。没有历史表，也没有软删除。

    故意不做「保留历次摘要」：那会让人误以为这里是审计日志，而审计在
    `harness.audit`。这里的东西丢了不影响任何事实，只是下一轮多算一次。
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(_SCHEMA)

    def load(self, session_id: str) -> CachedSummary | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("""SELECT text, tokens, sentences, covered, digest, updated_at
                                FROM context_summary WHERE session_id=?""",
                             (session_id,)).fetchone()
        if row is None:
            return None
        text, tokens, sentences, covered, digest, updated = row
        return CachedSummary(session_id, text, tokens, sentences, covered, digest,
                             datetime.fromisoformat(updated))

    def save(self, item: CachedSummary) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO context_summary
                          (session_id, digest, covered, sentences, tokens, text, updated_at)
                          VALUES (?, ?, ?, ?, ?, ?, ?)
                          ON CONFLICT(session_id) DO UPDATE SET
                            digest=excluded.digest, covered=excluded.covered,
                            sentences=excluded.sentences, tokens=excluded.tokens,
                            text=excluded.text, updated_at=excluded.updated_at""",
                       (item.session_id, item.digest, item.covered, item.sentences,
                        item.tokens, item.text, item.updated_at.isoformat()))

    def remember(self, session_id: str, compression: Compression, *,
                 now: datetime | None = None) -> bool:
        """把本轮产出的摘要写回去；没产出摘要就什么都不做。

        返回是否真的写了，调用方与测试都靠它区分「没写」和「写了空字符串」。
        级别是 `full`（历史全部放得下）时不写：没有摘要可存，旧行留着也无害——
        下一轮指纹对不上就会整段重算。
        """
        if not compression.summary or not compression.covered_digest:
            return False
        self.save(CachedSummary(session_id=session_id, text=compression.summary,
                                tokens=compression.summary_tokens,
                                sentences=compression.summary_sentences,
                                covered=compression.covered,
                                digest=compression.covered_digest,
                                updated_at=now or datetime.now().astimezone()))
        return True

    def drop(self, session_id: str) -> bool:
        """删掉一个会话的摘要。用户清空会话、或切换到新话题时调用。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("DELETE FROM context_summary WHERE session_id=?",
                              (session_id,)).rowcount > 0

    def clear(self) -> int:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("DELETE FROM context_summary").rowcount


_DIALOG_SCHEMA = """CREATE TABLE IF NOT EXISTS dialog_turn (
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
)"""

DIALOG_KEEP = 400  # 每会话保留的消息条数上限，即 200 轮
_TEXT_ROLES = frozenset({'user', 'assistant'})


class TurnLog:
    """一段会话的对话轮次：按 seq 追加，按 seq 读回。绑死会话身份，调用方不拼 id。

    它只解决「刷新接续」一件事，所以只收 `role` / `content` 两条文本，且只收
    `user` / `assistant`：结构消息（带 `tool_calls` 的 assistant）、`tool` 观测、
    冒名 `system` 一律拒收。历史里混进一条假 system 就等于绕过 `SYSTEM_PROMPT` 的
    安全边界——这是防注入，不是怕麻烦。

    保留上限显式（默认最近 400 条消息）。超过就丢最旧的，丢掉的轮次连同它们进过摘要的
    事实一起消失：摘要的指纹覆盖的是「当前这段历史」，历史一改就得重算。宁可承认
    「200 轮以前忘了」，也不让库无声无息地长到没法解释；长期记忆是 `harness.memory`
    的事，不是上下文的事。
    """

    def __init__(self, path: Path | str, session_id: str, *, keep: int = DIALOG_KEEP) -> None:
        if not session_id:
            raise ValueError('turn log needs a named session')
        if keep < 2:
            raise ValueError('keep must hold at least one turn')
        self.path, self.session_id, self.keep = Path(path), session_id, keep
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(_DIALOG_SCHEMA)

    def append(self, turns: Sequence[Mapping[str, Any]]) -> int:
        """追加若干条消息，返回写完之后这段会话的总条数。

        先整批校验再落库：一条坏消息不该让同批的好消息进库。返回总条数是给上限用的——
        调用方想确认「截断发生过」，看的是这个数而不是自己加。
        """
        rows = [self._text(turn) for turn in turns]
        if not rows:
            return self.count()
        with closing(sqlite3.connect(self.path)) as db, db:
            start = db.execute("SELECT COALESCE(MAX(seq), 0) FROM dialog_turn WHERE session_id=?",
                               (self.session_id,)).fetchone()[0]
            db.executemany("INSERT INTO dialog_turn (session_id, seq, role, content) VALUES (?, ?, ?, ?)",
                           [(self.session_id, start + offset, role, content)
                            for offset, (role, content) in enumerate(rows, 1)])
            # seq 只增不复用：截断掉最旧的几行之后，新行仍排在后头，不会有行号回头撞上。
            db.execute("DELETE FROM dialog_turn WHERE session_id=? AND seq<=?",
                       (self.session_id, start + len(rows) - self.keep))
            return db.execute("SELECT COUNT(*) FROM dialog_turn WHERE session_id=?",
                              (self.session_id,)).fetchone()[0]

    def load(self) -> list[dict[str, str]]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT role, content FROM dialog_turn WHERE session_id=? ORDER BY seq",
                              (self.session_id,)).fetchall()
        return [{'role': role, 'content': content} for role, content in rows]

    def count(self) -> int:
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT COUNT(*) FROM dialog_turn WHERE session_id=?",
                              (self.session_id,)).fetchone()[0]

    def drop(self) -> int:
        """删掉这段会话的全部轮次。换话题或清空会话时调用；不动别的会话。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("DELETE FROM dialog_turn WHERE session_id=?",
                              (self.session_id,)).rowcount

    @staticmethod
    def _text(turn: Mapping[str, Any]) -> tuple[str, str]:
        if set(turn) != {'role', 'content'}:
            raise ValueError('turn log only stores plain role/content messages')
        role, content = turn['role'], turn['content']
        if role not in _TEXT_ROLES:
            raise ValueError('turn log only stores user and assistant turns')
        if not isinstance(content, str):
            raise ValueError('turn content must be text')
        return role, content
