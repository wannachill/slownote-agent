"""历史压缩：最近轮保留原文 + 中间段抽取式摘要，按预算级别降级。

为什么是抽取式（ADR-0003）
------------------------
生成式摘要要额外一次模型调用，且每次输出不同：「到底丢了什么」只能人眼验收。
抽取式只用原文里出现过的句子拼接，于是「摘要是否捏造」可以被 diff 直接否掉，
「事实是否丢失」可以被 `facts.retention()` 写成测试。代价是读起来不连贯——
一笔可量化的债，换一条可验证的性质。

压缩后要守住四条不变量
----------------------
1. **不超额度**：结果用同一个 `estimate_messages` 复算 ≤ `plan.history_allowance`。
   超了就降级，不静默截断。
2. **最近轮不残缺**：以轮为单位整轮保留或整轮放弃，绝不把半轮（assistant 有
   tool_calls 而 tool 结果被丢）交给模型，那会直接 400。
3. **摘要不引入原文没有的字**：选句时整句取走，超长句整句跳过。
4. **工具观测不进摘要**：工具结果可按需重新取，用户陈述的事实不可重建。
   所以摘要源只含 user 与 assistant 的正文。
5. **落盘的摘要只在指纹对上时复用**（`seed` 参数）：历史被改写时长度照样对得上，
   只有内容指纹能发现，所以复用前必须校验，见 `_pick_summary`。

级别降级是单向的
----------------
`plan.level` 是预算给的上限，本模块只会执行同级或更低级：
- 给了 `compact` 但中间段连一条摘要句都放不下 → 如实退到 `recent_only`；
- `plan.level=minimal` → 一条历史都不放。
反向不会发生：压缩层不替产品决定「多花点 token」。

抽查口径
--------
事实保留率按**整段历史 → 压缩结果**算，不是只算被摘要的那段。这样这个数字
直接回答「用户历史里的关键信息现在还剩多少」，而不是「摘要写得全不全」。
"""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .budget import Plan
from .estimate import MESSAGE_OVERHEAD, estimate_messages, estimate_text
from .facts import Fact, extract_facts, missing as missing_facts, retention_ratio

# L1 短期记忆：最近 4 轮保留原文。低于 3 轮，「刚才说的那句」就找不回来了。
KEEP_RECENT_TURNS = 4
# 一条摘要句加前缀占不到 48 token 时，做摘要不如直接只留最近轮。
MIN_SUMMARY_TOKENS = 48
# 摘要最多占额度的 35%：压缩的目的首先是装进窗口，其次才是留信息，
# 把额度全给摘要会把当前问题挤到没有上下文可依。
SUMMARY_SHARE = 0.35
# 超过这个长度的句子整句跳过：截半句可能留下「喂了 120」这种残缺事实。
MAX_SENTENCE_TOKENS = 80
SUMMARY_PREFIX = "【早前对话摘要】"

# 事实优先级：数字最容易在复述中被改掉，权重最高；hedge 单列低权重，
# 因为它的丢失是语气扭曲，不是内容缺失。
_FACT_WEIGHTS = {"quantity": 3, "time": 2, "category": 2, "negation": 2, "hedge": 1}

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n+")


@dataclass(frozen=True)
class Compression:
    """一次压缩的结果与可验证指标。字段都是整数或纯文本，可直接进日志。

    `candidate_turns` 与 `summary_sentences` 必须成对读：前者是「多少轮进了抽取池」，
    后者是「实际塞下了几句」。只报前者会把「56 轮参与、只留下 22 句」说成
    「56 轮都被保留了」——那正是压缩最容易自欺的地方。
    """

    messages: list[dict[str, Any]]
    level: str
    keep_recent: int
    kept_turns: int
    candidate_turns: int
    dropped_turns: int
    summary: str
    summary_sentences: int
    before_tokens: int
    after_tokens: int
    facts_before: tuple[Fact, ...]
    facts_after: tuple[Fact, ...]
    summary_tokens: int = 0
    # none / fresh / extended / reused，「摘要从哪来的」必须能回答：
    # 增量延长的结果和整段重算的结果不一样，报告里不写清楚就成了不可解释的漂移。
    summary_source: str = "none"
    covered: int = 0
    covered_digest: str = ""

    @property
    def saved_tokens(self) -> int:
        return self.before_tokens - self.after_tokens

    @property
    def retention(self) -> float:
        return retention_ratio(list(self.facts_before), list(self.facts_after))

    @property
    def lost(self) -> list[Fact]:
        return missing_facts(list(self.facts_before), list(self.facts_after))

    def report(self) -> dict[str, Any]:
        """给 demo 与日志用的扁平报告。不含任何用户文本。"""
        kept = len(self.facts_before) - len(self.lost)
        return {
            "level": self.level,
            "kept_turns": self.kept_turns,
            "candidate_turns": self.candidate_turns,
            "dropped_turns": self.dropped_turns,
            "summary_sentences": self.summary_sentences,
            "summary_source": self.summary_source,
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "saved_tokens": self.saved_tokens,
            "facts_before": len(self.facts_before),
            "facts_kept": kept,
            "retention": round(self.retention, 3),
        }


@dataclass(frozen=True)
class Seed:
    """上一轮落盘的摘要。只带「覆盖到哪」，不带历史本身。

    `digest` 是**被摘要覆盖的那几轮**的指纹：历史一旦被改写（撤销、手改、换会话），
    长度照样对得上但内容已经不是同一段，只有指纹能发现。
    """

    text: str
    tokens: int
    covered: int
    digest: str
    sentences: int


@dataclass(frozen=True)
class _Picked:
    text: str
    tokens: int
    sentences: int
    candidates: int = 0
    source: str = "fresh"
    covered: int = 0


def digest_of(turns: Sequence[Sequence[Mapping[str, Any]]]) -> str:
    """一段历史的指纹，只认内容与顺序。`sort_keys` 让字段顺序不影响结果。"""
    payload = json.dumps([[dict(message) for message in turn] for turn in turns],
                         ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class _Candidate:
    order: int
    sentence: str
    tokens: int
    score: int
    facts: tuple[Fact, ...]


def _split_turns(history: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """按 user 消息切轮。首条不是 user 时归入第一轮，保证不产生孤立的 tool 消息。"""
    turns: list[list[Mapping[str, Any]]] = []
    for message in history:
        if message.get("role") == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text or "") if part and part.strip()]


def _facts_of(messages: Sequence[Mapping[str, Any]]) -> tuple[Fact, ...]:
    """逐条消息抽事实再合并，含 tool_calls 的 arguments。

    不把整段历史拼成一条文本再抽：`facts._scan` 的最长优先是**按文本**去重的，
    拼成一段后某处出现的「睡眠」会把别处的「睡」整个吞掉，于是压缩前后的口径
    都会失真（摘要里出现 before 里没有的事实）。逐条抽才和「按句抽取」的设计一致。

    工具参数里常有「120ml」这类被写入的数值，漏掉会让保留率虚高，所以要一起抽。
    """
    unique: dict[tuple[str, str], Fact] = {}
    for message in messages:
        texts = [str(message.get("content") or "")]
        for call in message.get("tool_calls") or ():
            texts.append(str((call.get("function") or {}).get("arguments") or ""))
        for text in texts:
            for fact in extract_facts(text):
                unique.setdefault(fact.key, fact)
    return tuple(unique.values())


def _candidates(middle: Sequence[Sequence[Mapping[str, Any]]]) -> list[_Candidate]:
    """从中间段的 user / assistant 正文里挑带事实的句子。"""
    candidates: list[_Candidate] = []
    order = 0
    for turn in middle:
        for message in turn:
            if message.get("role") not in ("user", "assistant"):
                continue    # 工具观测不进摘要：可按需重新取
            for sentence in _sentences(str(message.get("content") or "")):
                facts = tuple(extract_facts(sentence))
                if not facts:
                    continue    # 无事实的寒暄不占摘要额度
                tokens = estimate_text(sentence)
                if tokens > MAX_SENTENCE_TOKENS:
                    continue    # 整句跳过，不截半句
                score = sum(_FACT_WEIGHTS.get(fact.kind, 1) for fact in facts)
                candidates.append(_Candidate(order, sentence, tokens, score, facts))
                order += 1
    return candidates


def _select(candidates: list[_Candidate], limit: int, prefix_tokens: int) -> _Picked:
    """按事实密度贪心选句，同密度取较新，最后按原文顺序拼回。

    同密度取较新是刻意取舍：较新的上下文与当前输入更可能相关。极早期但关键的
    信息（过敏史这类）应该由 memory 模块负责长期留存，而不是靠上下文压缩兜底——
    那正是两个模块分开的理由。

    选句时跳过「事实已被前面选中句子全覆盖」的句子：助手常把用户的话复述一遍
    （「已记下：奶粉 120ml」），两条同事实的句子都塞进去等于同一份信息占两份额度。
    """
    budget = limit - prefix_tokens
    if budget <= 0:
        return _Picked("", 0, 0)

    chosen: list[tuple[int, str]] = []
    covered: set[tuple[str, str]] = set()
    used = 0
    for candidate in sorted(candidates, key=lambda item: (-item.score, -item.order)):
        fresh = [fact for fact in candidate.facts if fact.key not in covered]
        if not fresh:
            continue    # 纯复述，不带新事实
        if used + candidate.tokens > budget:
            continue
        chosen.append((candidate.order, candidate.sentence))
        covered.update(fact.key for fact in fresh)
        used += candidate.tokens
    text = "".join(sentence for _, sentence in sorted(chosen))
    return _Picked(text, used, len(chosen), len(candidates))


def _seed_matches(seed: Seed, middle: Sequence[Sequence[Mapping[str, Any]]]) -> bool:
    """落盘摘要还对得上当前历史吗：覆盖长度没越界，且那几轮的指纹没变。"""
    return 0 < seed.covered <= len(middle) and digest_of(middle[:seed.covered]) == seed.digest


def _pick_summary(middle: Sequence[Sequence[Mapping[str, Any]]], usable: int,
                  seed: Seed | None) -> _Picked:
    """决定摘要从哪来：沿用、增量延长、还是整段重算。

    增量延长只在「旧摘要 + 新增轮次」这条路走得通时才用。三条退出条件都要，
    少一条就会产出一种错误的摘要：

    - 指纹不匹配 → 历史被改写，旧摘要描述的是另一段历史；
    - 旧摘要本身就超过现在的额度 → 额度变小了（预算收紧或工具变多），带着它走会超；
    - 新轮次有事实但一句也塞不下 → 摘要区已饱和。这时候继续沿用会让摘要冻结在
      早期轮次上：「第 20 轮的摘要」陪着模型走到第 80 轮，比不稳定更糟。
    """
    if seed is not None and _seed_matches(seed, middle) and seed.tokens <= usable:
        delta = middle[seed.covered:]
        if not delta:
            return _Picked(seed.text, seed.tokens, seed.sentences, 0, "reused", seed.covered)
        more = _select(_candidates(delta), usable - seed.tokens, 0)
        if more.sentences:
            return _Picked(seed.text + more.text, seed.tokens + more.tokens,
                           seed.sentences + more.sentences, more.candidates, "extended", len(middle))
        if not more.candidates:
            # 新增轮次里没有可抽取的事实（寒暄、确认）：摘要不必为一个空增量重排。
            return _Picked(seed.text, seed.tokens, seed.sentences, 0, "reused", seed.covered)
    picked = _select(_candidates(middle), usable, 0)
    return _Picked(picked.text, picked.tokens, picked.sentences, picked.candidates,
                   "fresh", len(middle))


def compress(
    history: Sequence[Mapping[str, Any]],
    plan: Plan,
    *,
    keep_recent: int = KEEP_RECENT_TURNS,
    seed: Seed | None = None,
) -> Compression:
    """按 plan 压缩历史。只降级不升级，结果一定 ≤ plan.history_allowance。

    `seed` 是上一轮落盘的摘要（见 `store`）。给了就在它上面增量延长，省掉重算；
    但种子永远只是「候选」，指纹对不上或额度变了都会退回整段重算。
    """
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or keep_recent < 1:
        raise ValueError("keep_recent must be a positive integer")

    history = [dict(message) for message in history]
    before_tokens = estimate_messages(history)
    facts_before = _facts_of(history)
    turns = _split_turns(history)
    fits = before_tokens <= plan.history_allowance

    if plan.level == "full" or (plan.level != "minimal" and fits):
        # `fits` 这一条是防御：Plan 可能由外部构造，级别说是 compact 而实测装得下，
        # 就按实测走——多裁一刀是白丢信息，不是更安全。
        return Compression(
            messages=history, level="full", keep_recent=keep_recent,
            kept_turns=len(turns), candidate_turns=0, dropped_turns=0,
            summary="", summary_sentences=0,
            before_tokens=before_tokens, after_tokens=before_tokens,
            facts_before=facts_before, facts_after=facts_before,
        )

    if plan.level == "minimal":
        return Compression(
            messages=[], level="minimal", keep_recent=keep_recent,
            kept_turns=0, candidate_turns=0, dropped_turns=len(turns),
            summary="", summary_sentences=0,
            before_tokens=before_tokens, after_tokens=0,
            facts_before=facts_before, facts_after=(),
        )

    # 最近轮：整轮保留，装不下就少放一轮，不截断半轮。
    kept: list[list[Mapping[str, Any]]] = []
    used = 0
    for turn in reversed(turns[-keep_recent:]):
        cost = estimate_messages(turn)
        if used + cost > plan.history_allowance:
            break
        kept.insert(0, turn)
        used += cost

    middle = turns[: len(turns) - len(kept)]
    level = "recent_only"
    summary = ""
    sentences = 0
    summary_tokens = 0
    source = "none"
    covered = 0

    if plan.level == "compact" and middle:
        room = min(int(plan.history_allowance * SUMMARY_SHARE), plan.history_allowance - used)
        if room >= MIN_SUMMARY_TOKENS:
            # 前缀与消息本身的 4 token 开销都要扣：漏掉它会让摘要在边界上超 4 token，
            # 然后被出口复核整段丢掉——白白浪费一次抽取。
            overhead = estimate_text(SUMMARY_PREFIX) + MESSAGE_OVERHEAD
            picked = _pick_summary(middle, room - overhead, seed)
            if picked.text:
                summary, level = picked.text, "compact"
                sentences, summary_tokens, source, covered = (
                    picked.sentences, picked.tokens, picked.source, picked.covered)

    messages: list[dict[str, Any]] = []
    if summary:
        messages.append({"role": "system", "content": SUMMARY_PREFIX + summary})
    for turn in kept:
        messages.extend(dict(message) for message in turn)

    # 出口复核：摘要区算漏了前缀就让位，绝不为了摘要挤掉最近轮。
    if estimate_messages(messages) > plan.history_allowance:
        messages = [dict(message) for turn in kept for message in turn]
        summary, level, sentences = "", "recent_only", 0
        summary_tokens, source, covered = 0, "none", 0

    after_tokens = estimate_messages(messages)
    return Compression(
        messages=messages,
        level=level,
        keep_recent=keep_recent,
        kept_turns=len(kept),
        candidate_turns=covered,
        dropped_turns=len(turns) - len(kept) - covered,
        summary=summary,
        summary_sentences=sentences,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        facts_before=facts_before,
        facts_after=_facts_of(messages),
        summary_tokens=summary_tokens,
        summary_source=source,
        covered=covered,
        covered_digest=digest_of(middle[:covered]) if covered else "",
    )
