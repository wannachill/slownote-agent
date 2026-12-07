"""按路由注入工具子集：模型本轮只看可能用到的工具，省下 schema 的 token。

为什么值得做
------------
5 个模型可见工具的 schema 合计 435 token（旧 4 个工具为 369，增加 66），其中约 160
是 JSON 骨架税——每个工具都
要交一遍 `type / function / name / description / parameters` 这套结构。固定开销
（system + schema）里 schema 约占 75%，所以省 token 的第一杠杆不是压缩历史，是少给工具。

为什么只收窄可见性，不收窄执行权
--------------------------------
权限由 `kind` 决定（read / proposal 可给模型，commit / undo 不可），那是安全边界；
子集只是 token 优化。如果把执行权也按路由收窄，模型一旦调用了被裁掉的工具，预检会
整批拒绝且不重试——那是拿产品体验换 token。所以窄视图只影响「模型看不看得见」，
不改变「能不能执行」。

规则为什么这么保守
------------------
判断不出发全量。漏召回（该给的工具没给）的代价是这一轮做不成事，多给一个工具的代价
是几十 token；两者不对称，所以宁可多给。命中超过两类也发全量——那说明这句话本身是
复合意图，靠关键词分不干净。

能力边界（写清楚，不美化）
------------------------
这是**关键词规则**，不是意图识别。同义改写、否定、指代都会漏：说「又来一瓶」不含数量
单位，判不成记录意图，只能落到全量兜底。它是 token 优化手段，不能当路由能力讲。
"""

import re
from dataclasses import dataclass

# 与 ToolRegistry 注册顺序一致：模型看到的工具顺序稳定，前缀才好复用。
ALL_TOOLS = ('query_records', 'list_guide_pages', 'read_guide_page', 'weekly_report', 'propose_record')

_WRITE_VERBS = ('记一下', '记录一下', '帮我记', '记下来', '添加一条', '录入', '登记', '存一下')
# 数量 + 单位是「在陈述一件事」的强信号；带疑问语气时不算（「120ml 够吗」是在问）。
_QUANTITY = re.compile(r'\d+(?:\.\d+)?\s*(?:ml|毫升|克|kg|公斤|cm|厘米|小时|分钟|次|片|勺)', re.IGNORECASE)
_QUESTION = ('吗', '呢', '?', '？')

_READ = ('多少', '几次', '几天', '多久', '最近', '上周', '这周', '统计', '查一下', '查询', '查记录',
         '回顾', '趋势', '情况', '汇总')
_REPORT = ('周报', '一周', '七天', '这七天')
_GUIDE = ('怎么', '为什么', '能不能', '可以吗', '正常吗', '要不要', '需要担心', '是不是',
          '能吃', '可以吃', '怎么办', '好不好', '辅食', '奶瓶', '指南', '天气', '疫苗', '发烧', '发热', '吃什么药')


# trace 里的 code 只用固定类别名：观测层按白名单脱敏，未知值会被记成 unknown。
# 不把工具名拼进 code，是为了让 span 里永远只出现可枚举的值。
CODE_WRITE = 'scope_write'
CODE_READ = 'scope_read'
CODE_REPORT = 'scope_report'
CODE_GUIDE = 'scope_guide'
CODE_MULTI = 'scope_multi'
CODE_OPEN = 'scope_open'
_CODES = {
    'propose_record': CODE_WRITE,
    'query_records': CODE_READ,
    'weekly_report': CODE_REPORT,
    'list_guide_pages': CODE_GUIDE,
    'read_guide_page': CODE_GUIDE,
}


@dataclass(frozen=True)
class Scope:
    """本轮模型可见的工具名。`code` 是可枚举的类别名，不含用户文本。"""

    names: tuple[str, ...]
    code: str

    @property
    def narrowed(self) -> bool:
        return len(self.names) < len(ALL_TOOLS)


def scope_for(text: str) -> Scope:
    """把一句话映射成工具子集。判不干净就返回全量。"""
    text = (text or '').strip()
    if not text:
        return Scope(ALL_TOOLS, CODE_OPEN)

    hits: set[str] = set()
    intents: set[str] = set()
    stated = (any(word in text for word in _WRITE_VERBS)
              or (bool(_QUANTITY.search(text)) and not any(mark in text for mark in _QUESTION)))
    if stated:
        intents.add('write')
        hits.add('propose_record')
    if any(word in text for word in _READ):
        intents.add('read')
        hits.add('query_records')
    if any(word in text for word in _REPORT):
        intents.add('report')
        hits.add('weekly_report')
    if any(word in text for word in _GUIDE):
        intents.add('guide')
        hits.update(('list_guide_pages', 'read_guide_page'))

    if not hits:
        return Scope(ALL_TOOLS, CODE_OPEN)
    if len(intents) > 2:
        # 三类以上同时命中，说明关键词分不干净，交给全量而不是赌一个子集。
        return Scope(ALL_TOOLS, CODE_OPEN)

    names = tuple(name for name in ALL_TOOLS if name in hits)
    code = CODE_MULTI if len(intents) > 1 else _CODES[names[0]]
    return Scope(names, code)
