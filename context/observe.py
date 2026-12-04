"""观察遮蔽与工具返回截断：让模型看到「够用的观测」，而不是全部字节。

两条手段，两个时间点
------------------
- **截断**（`clip_payload`）发生在观测**产生时**：工具返回进上下文之前就封顶。防的是
  「一次调用把窗口吃掉」——工具可以返回任意长度（列 30 天记录、贴一整份指南）。
- **遮蔽**（`mask_observations`）发生在观测**变旧时**：把较早的 `tool` 消息换成占位符，
  最近 `KEEP_OBSERVATIONS` 条留原文。防的是「多轮工具循环把窗口填满」。

为什么这两条可以丢
----------------
工具观测与用户陈述的事实不等价：用户说过的不可重建，工具返回的重新调一次就能拿回来。
`compact` 已经按这条划了界（第 4 条不变量：工具观测不进摘要），本模块接着处理同一批观测
的另一半——不写进摘要，但也不许整段长期占着窗口。

两条代价，都认
------------
1. 截断只保首尾与定位，中间内容模型确实看不到，它可能因此重新调工具、多花一次调用。
   这比「一次返回把窗口顶爆、整轮失败」便宜。
2. 遮蔽不可逆：被遮蔽的观测在这次 run 里不会回来。所以默认**只在预算已经不够时**才遮蔽
   （调用点在 `harness/agent.py`），没有失败风险时不主动削——省 token 不是目的，跑通才是。

为什么「保首尾 + 留计数」
----------------------
长返回两头信息量最大：开头是结构（`{"ok":true,"count":30,…}`），结尾常是结论或落款。
掐掉中间并写明「少了 N 个字符」，模型知道这里缺东西，而不是以为自己看全了。

截断必须保住 JSON 能解析
----------------------
把 JSON 文本按字符切一半，模型拿到的是非法 JSON；数值字段被截成 `"total_ml": 1` 更是
把数据改错。所以这里按**结构**削：字符串字段保首尾，列表按条数丢，标量一个都不动。
"""

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .estimate import estimate_messages, estimate_text

# 单条工具返回进上下文的上限。320 token 约等于「20 行记录」或「两段指南摘录」，
# 够模型回答，又不至于让三条观测就把 4096 的额度吃掉一半。
OBSERVATION_TOKENS = 320
# 最近两条观测保原文：模型刚调过的工具结果往往就是它下一步推理的依据。
KEEP_OBSERVATIONS = 2
# 首尾分配：开头是结构，给多一点。
HEAD_SHARE = 0.6
# 再小就没有「首尾」可言了，属于配置错误。
MIN_CLIP_TOKENS = 16
# 追加的标记字段（truncated / omitted_chars / omitted_items）本身要占额度，先留出来，
# 否则「削到 320 再补标记」会变成 330。
FLAG_TOKENS = 24

_MARKER = '…[已省略 {n} 个字符]…'
MASK_PREFIX = '【已省略 '
_MASK = MASK_PREFIX + '{name} 的返回：{n} 个字符】需要时可用同一工具重新获取。'
_MINIMAL_NOTE = '工具返回过长，已整体省略；需要时重新调用该工具。'


def _check_tokens(max_tokens: int) -> int:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < MIN_CLIP_TOKENS:
        raise ValueError(f'max_tokens must be an integer >= {MIN_CLIP_TOKENS}')
    return max_tokens


def _longest_prefix(text: str, tokens: int) -> int:
    """最长前缀的字符数，使其估算 ≤ tokens。`estimate_text` 对前缀单调不减，可二分。"""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_text(text[:mid]) <= tokens:
            low = mid
        else:
            high = mid - 1
    return low


def _longest_suffix(text: str, tokens: int) -> int:
    """最长后缀的字符数。后缀不是前缀的镜像，单独二分一次。"""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_text(text[len(text) - mid:]) <= tokens:
            low = mid
        else:
            high = mid - 1
    return low


def clip_text(text: str, *, max_tokens: int = OBSERVATION_TOKENS) -> tuple[str, int]:
    """把一段文本封顶到 `max_tokens`，保首尾。返回 (文本, 省略字符数)。

    省略字符数为 0 表示没动过——调用方据此判断要不要记「发生过截断」。
    """
    limit = _check_tokens(max_tokens)
    if estimate_text(text) <= limit:
        return text, 0
    # 标记本身也占额度。先按「省略数最多有 len(text) 位」预留，实际位数只会更少，
    # 所以这个预留是上界，不会算漏。
    reserve = estimate_text(_MARKER.format(n=len(text)))
    room = limit - reserve
    if room <= 1:
        return '', len(text)
    head = _longest_prefix(text, int(room * HEAD_SHARE))
    tail = _longest_suffix(text, room - estimate_text(text[:head]))
    if tail == 0:
        result = text[:head] + _MARKER.format(n=len(text) - head)
    else:
        result = text[:head] + _MARKER.format(n=len(text) - head - tail) + text[len(text) - tail:]
    # 防御：估算是分段向上取整的，极端情况下拼接后可能多 1 token。宁可再让一个字。
    while estimate_text(result) > limit and head > 1:
        head -= 1
        tail = _longest_suffix(text, room - estimate_text(text[:head]))
        result = (text[:head] + _MARKER.format(n=len(text) - head)
                  if tail == 0 else text[:head] + _MARKER.format(n=len(text) - head - tail) + text[len(text) - tail:])
    return result, len(text) - head - tail


@dataclass(frozen=True)
class Clip:
    """一次截断的结果。`before/after` 是估算 token，省略量按字符与条数分别记。"""

    payload: dict[str, Any]
    before: int
    after: int
    omitted_chars: int = 0
    omitted_items: int = 0

    @property
    def clipped(self) -> bool:
        return self.omitted_chars > 0 or self.omitted_items > 0

    def report(self) -> dict[str, int]:
        return {'before_tokens': self.before, 'after_tokens': self.after,
                'omitted_chars': self.omitted_chars, 'omitted_items': self.omitted_items}


def _fit(value: Any, budget: int) -> tuple[Any, int, int]:
    """把一个 JSON 值塞进 `budget`，返回 (新值, 省略字符数, 省略条数)。

    逐字段用同一个 budget：单字段封顶。整体是否装得下由 `clip_payload` 的收紧循环负责，
    这里只做「每个叶子都不超」这件简单的事。
    """
    if isinstance(value, str):
        text, omitted = clip_text(value, max_tokens=max(MIN_CLIP_TOKENS, budget))
        return text, omitted, 0
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0, 0     # 标量一个都不动：把 120 改写成别的数字比丢掉更糟
    if isinstance(value, Mapping):
        result, chars, items = {}, 0, 0
        for key, item in value.items():
            fitted, dropped_chars, dropped_items = _fit(item, budget)
            result[key] = fitted
            chars += dropped_chars
            items += dropped_items
        return result, chars, items
    if isinstance(value, (list, tuple)):
        kept: list[Any] = []
        chars = items = used = 0
        for item in value:
            size = estimate_text(json.dumps(item, ensure_ascii=False, default=str))
            if used + size > budget:
                items += 1
                chars += size
                continue
            fitted, dropped_chars, dropped_items = _fit(item, budget)
            kept.append(fitted)
            used += size
            chars += dropped_chars
            items += dropped_items
        return kept, chars, items
    text, omitted = clip_text(str(value), max_tokens=max(MIN_CLIP_TOKENS, budget))
    return text, omitted, 0


def _minimal(payload: Mapping[str, Any], before: int) -> dict[str, Any]:
    """兜底：结构本身太大（字段太多）时只留 ok 与一句说明。恒定大小，一定装得下。"""
    result = {key: payload[key] for key in ('ok',) if key in payload}
    result.update({'truncated': True, 'omitted_chars': before, 'note': _MINIMAL_NOTE})
    return result


def clip_payload(payload: Mapping[str, Any], *, max_tokens: int = OBSERVATION_TOKENS) -> Clip:
    """按结构给一条工具观测封顶，并标记「截过」。

    宽松口径，依次收紧：先按整额削每个字段；不够就把每字段的额度减半再削。减到
    `MIN_CLIP_TOKENS` 还装不下，说明是字段数量过多而不是单个字段过长，走 `_minimal` 兜底。
    """
    limit = _check_tokens(max_tokens)
    original = dict(payload)
    before = estimate_text(json.dumps(original, ensure_ascii=False, default=str))
    if before <= limit:
        return Clip(original, before, before)

    room = limit - FLAG_TOKENS
    budget = max(MIN_CLIP_TOKENS, room)
    while True:
        fitted, chars, items = _fit(original, budget)
        result = dict(fitted)
        result.update({'truncated': True, 'omitted_chars': chars, 'omitted_items': items})
        after = estimate_text(json.dumps(result, ensure_ascii=False, default=str))
        if after <= limit:
            return Clip(result, before, after, chars, items)
        if budget <= MIN_CLIP_TOKENS:
            break
        # 按超标比例缩，而不是一刀减半：减半会让 320 的额度只用掉 169，白丢信息。
        # 同时保证至少缩 10%，否则「只超 1 token」会退化成逐 token 逼近。
        budget = max(MIN_CLIP_TOKENS, min(budget * limit // max(after, 1), budget * 9 // 10))
    fallback = _minimal(original, before)
    return Clip(fallback, before, estimate_text(json.dumps(fallback, ensure_ascii=False, default=str)),
                before, 0)


@dataclass(frozen=True)
class Masked:
    """一次遮蔽的结果。`saved` 为负说明占位符比原文还长——那就不该遮蔽。"""

    messages: list[dict[str, Any]]
    masked: int
    before: int
    after: int

    @property
    def saved(self) -> int:
        return self.before - self.after

    def report(self) -> dict[str, int]:
        return {'masked': self.masked, 'before_tokens': self.before,
                'after_tokens': self.after, 'saved_tokens': self.saved}


def _call_names(messages: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """`tool_call_id → 工具名`。占位符里写名字，模型才知道该重调哪个工具。"""
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get('tool_calls') or ():
            identifier = call.get('id')
            name = (call.get('function') or {}).get('name')
            if isinstance(identifier, str) and isinstance(name, str):
                names[identifier] = name
    return names


def mask_observations(messages: Sequence[Mapping[str, Any]], *, keep: int = KEEP_OBSERVATIONS) -> Masked:
    """把较早的工具观测换成占位符，最近 `keep` 条留原文。

    只改 `tool` 消息的 `content`，`role` 与 `tool_call_id` 原样保留：assistant 的
    `tool_calls` 还指着它，删消息或改 id 都会让请求结构不合法（服务端直接 400）。
    """
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 0:
        raise ValueError('keep must be a non-negative integer')
    items = [dict(message) for message in messages]
    indices = [index for index, message in enumerate(items) if message.get('role') == 'tool']
    stale = indices[:len(indices) - keep] if keep else indices
    before = estimate_messages(items)
    names = _call_names(items)
    masked = 0
    for index in stale:
        text = str(items[index].get('content') or '')
        if not text or text.startswith(MASK_PREFIX):
            continue    # 空观测没有可省的；已遮蔽的不再套一层（否则每轮都会重写长度）
        placeholder = _MASK.format(name=names.get(items[index].get('tool_call_id'), '工具'), n=len(text))
        # 占位符本身也是 CJK：一条 60 字符的工具返回换上去反而更长，那就别换。
        if estimate_text(placeholder) >= estimate_text(text):
            continue
        items[index]['content'] = placeholder
        masked += 1
    return Masked(items, masked, before, estimate_messages(items))
