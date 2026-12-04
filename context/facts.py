"""关键事实抽取：把「压缩有没有丢信息」变成可断言的比较。

不使用模型判分。定义四类可用正则与词表抽取的事实，压缩前后各抽一次，
按 (kind, value) 比对得到保留率：

- quantity：数量 + 单位（120ml、3次、半小时）。单位归一到系统枚举的缩写
  （mL / kg / cm 等），「120毫升」与「120mL」视为同一事实。
- time：相对日、时段、具体日期与时刻。
- category：记录类别词（与 propose_record 的 feeding / growth / diary 语义对齐，
  但只判断「提到了哪类记录」，不代替意图识别去决定 kind）。
- hedge：不确定性（好像、大概、不太确定）。丢失它等于把「可能 120ml」变成
  「120ml」，是事实扭曲，所以单独成类。
- negation：否定（没有、没、未）。它与 hedge 分开，因为「好像 120ml」和
  「没有 120ml」是相反的语义；合并会让保留率掩盖其中一类的丢失。

能力边界（刻意保守，宁可漏抽也不抽错）：
- 中文数字只认单字（一~十、两、半）；「十二」「二十」整体不抽，因为拼错了
  比不抽更糟。
- 不做语义等价：「半小时」与「30分钟」是两条事实，因为换算本身有损。
- 同义替换会被判为丢失（「睡觉」压成「睡眠」），这是刻意选择：宁可误报丢失，
  也不放过真丢失。
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    """一条可比较的事实。value 已归一化，可直接用于集合比对。"""

    kind: str    # quantity | time | category | hedge
    value: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.value)


# 单位归一到系统枚举（harness/tools.py 的 unit: mL / kg / cm）与常用计量。
_UNIT_ALIASES = {
    "毫升": "ml", "ml": "ml",
    "升": "l", "l": "l",
    "克": "g", "g": "g",
    "公斤": "kg", "千克": "kg", "kg": "kg",
    "斤": "斤",
    "厘米": "cm", "cm": "cm",
    "毫米": "mm", "mm": "mm",
    "度": "℃", "℃": "℃", "°c": "℃",
    "分钟": "min", "分": "min", "min": "min",
    "小时": "h", "h": "h",
    "次": "次", "片": "片", "勺": "勺", "滴": "滴", "包": "包", "袋": "袋",
    "天": "天",
}

# 长的单位优先，避免「毫升」被「升」、「公斤」被「斤」抢先匹配。
_UNITS_BY_LENGTH = sorted(_UNIT_ALIASES, key=len, reverse=True)
_UNIT_PATTERN = "|".join(re.escape(unit) for unit in _UNITS_BY_LENGTH)

_CN_DIGITS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "两": 2, "半": 0.5,
}
_CN_CLASS = "".join(_CN_DIGITS)

_ARABIC_QUANTITY = re.compile(r"(\d+(?:\.\d+)?)\s*(" + _UNIT_PATTERN + r")", re.IGNORECASE)
# 负向后视：数字前紧邻另一个中文数字时整体跳过（「三十天」不抽成「十天」）。
_CHINESE_QUANTITY = re.compile(
    r"(?<![" + _CN_CLASS + r"])([" + _CN_CLASS + r"])\s*(" + _UNIT_PATTERN + r")", re.IGNORECASE
)

_RELATIVE_DAYS = ("今天", "昨天", "前天", "明天", "后天", "今早", "今晨", "今晚", "昨晚", "昨早")
_DAY_PARTS = ("上午", "下午", "中午", "晚上", "凌晨", "早上", "傍晚", "夜间", "半夜")
_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/月]\d{1,2}日?")
_CLOCK = re.compile(r"\d{1,2}:\d{2}")

# 「喂」「睡」是口语里最常省略宾语的动词：真实语料是「喂了150ml」「睡了3小时」，
# 不是「喂奶」「睡觉」。最长优先保证「喂奶」出现时不再重复记「喂」。
_CATEGORIES = (
    "喂奶", "母乳", "奶粉", "辅食", "喝水", "喂",
    "身高", "体重", "头围",
    "睡眠", "睡觉", "睡", "换尿布", "大便", "小便", "洗澡", "哭闹",
)

# (模式, 规范值)：同一态度的不同说法归一，避免「不太确定」压成「不确定」时被判丢失。
# 「应该」不收：它更常出现在提问里（「应该喂多少」），不是不确定。
_HEDGE_PATTERNS = (
    (re.compile(r"不(?:太|是很|怎么)?确定"), "不确定"),
    (re.compile(r"不(?:太|是很|怎么)?清楚"), "不清楚"),
    (re.compile(r"记不清"), "记不清"),
    (re.compile(r"好像"), "好像"),
    (re.compile(r"大概"), "大概"),
    (re.compile(r"可能"), "可能"),
    (re.compile(r"也许"), "也许"),
    (re.compile(r"估计"), "估计"),
    (re.compile(r"差不多"), "差不多"),
    (re.compile(r"应该是"), "应该是"),
    (re.compile(r"疑似"), "疑似"),
)

# 否定保留原词：它们作用的宾语不同（「没有喂奶」vs「不是昨天」），归一化会抹掉差别。
_NEGATIONS = ("没有", "没", "未", "不是", "并未")


def _number(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def _unit(text: str) -> str:
    return _UNIT_ALIASES.get(text.lower(), text.lower())


def _date(text: str) -> str:
    return text.replace("/", "-").replace("月", "-").replace("日", "")


def _scan(text: str, words: tuple[str, ...]) -> list[str]:
    """最长优先命中：已有「没有」时不再重复记「没」。"""
    hits: list[str] = []
    for word in sorted(words, key=len, reverse=True):
        if word in text and not any(word in kept for kept in hits):
            hits.append(word)
    return hits


def extract_facts(text: str) -> list[Fact]:
    """抽取文本中的关键事实，按 (kind, value) 去重并保持首次出现顺序。"""
    if not text:
        return []

    found: list[Fact] = []
    for match in _ARABIC_QUANTITY.finditer(text):
        found.append(Fact("quantity", f"{_number(float(match.group(1)))}{_unit(match.group(2))}"))
    for match in _CHINESE_QUANTITY.finditer(text):
        found.append(Fact("quantity", f"{_number(_CN_DIGITS[match.group(1)])}{_unit(match.group(2))}"))

    found.extend(Fact("time", day) for day in _scan(text, _RELATIVE_DAYS))
    found.extend(Fact("time", part) for part in _scan(text, _DAY_PARTS))
    found.extend(Fact("time", _date(match.group(0))) for match in _DATE.finditer(text))
    found.extend(Fact("time", match.group(0)) for match in _CLOCK.finditer(text))

    found.extend(Fact("category", name) for name in _scan(text, _CATEGORIES))
    found.extend(Fact("hedge", value) for pattern, value in _HEDGE_PATTERNS if pattern.search(text))
    found.extend(Fact("negation", word) for word in _scan(text, _NEGATIONS))

    unique: dict[tuple[str, str], Fact] = {}
    for fact in found:
        unique.setdefault(fact.key, fact)
    return list(unique.values())


def retention(before: list[Fact], after: list[Fact]) -> tuple[int, int]:
    """返回 (保留条数, 压缩前总条数)。"""
    if not before:
        return (0, 0)
    kept = {fact.key for fact in after}
    return (sum(1 for fact in before if fact.key in kept), len(before))


def retention_ratio(before: list[Fact], after: list[Fact]) -> float:
    """保留率。压缩前没有事实时记 1.0：没东西可丢不算失败。"""
    kept, total = retention(before, after)
    return 1.0 if total == 0 else kept / total


def missing(before: list[Fact], after: list[Fact]) -> list[Fact]:
    """丢失的事实明细，供 demo 与调试展示，不参与判定。"""
    kept = {fact.key for fact in after}
    return [fact for fact in before if fact.key not in kept]
