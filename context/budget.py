"""上下文预算：先分额度，再交给压缩；超限时报错，不静默截断。

三个不可裁的硬约束（裁掉任何一个都不是"省 token"，而是换了个产品）：

- system 规则：安全边界与"不能替工具宣称成功"这类约束就在里面。
- 工具契约：模型不知道有哪些工具、参数长什么样，就无法正确调用。
- 当前输入：截断用户这句话，等于替他改问题。

只有历史可裁，且从远到近裁。所以本模块只回答两件事：这段历史最多能用多少
token、降到哪一级还能装下。**具体怎么裁是 compact 的事，本模块不碰文本。**

出口复核：拼装完再用 `enforce()` 实测一次。不信任上游算的数，是因为
"估一次、拼一次"之间还可能插入别的内容，而预算一旦被击穿就是请求失败。

分级语义（compact 按此执行，不会越级）：

| level | 含义 | 触发条件 |
|---|---|---|
| full | 历史原样装得下 | history ≤ 可用额度 |
| compact | 允许把中间段转摘要 | 额度 ≥ MIN_HISTORY_TOKENS |
| recent_only | 只保留最近轮，中间段丢弃 | 额度 > 0 |
| minimal | 一点历史都不放 | 额度 = 0 |

额度 < 0 说明硬约束本身已超，此时抛 BudgetExceeded：缩减规则或工具数量
是产品决策，不能由压缩层偷偷决定。
"""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .estimate import estimate_messages, estimate_tool_schemas

DEFAULT_TOTAL = 4096
DEFAULT_RESERVE_OUTPUT = 512
# 低于这个额度，一条摘要句加标签都放不下，做摘要不如直接只留最近轮。
MIN_HISTORY_TOKENS = 64
# 再小就没有对话余地了，属于配置错误而不是"预算很紧"。
MIN_TOTAL = 512

LEVELS = ("full", "compact", "recent_only", "minimal")


class BudgetExceeded(ValueError):
    """预算被击穿。消息只含整数，不含任何文本内容。"""

    def __init__(self, *, limit: int, used: int, reason: str) -> None:
        super().__init__(f"context budget exceeded: {reason} ({used} > {limit})")
        self.limit = limit
        self.used = used
        self.reason = reason   # fixed_and_current | assembled


def _require_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class Plan:
    """一次预算分配的结果。字段都是整数，可直接进日志。"""

    total: int
    reserved_output: int
    fixed: int
    current: int
    history: int
    history_allowance: int
    level: str

    @property
    def headroom(self) -> int:
        """只剩 full 级别有真实余量；其余级别把额度让给了压缩，记 0 而不是假装有富余。"""
        return max(0, self.history_allowance - self.history) if self.level == "full" else 0


@dataclass(frozen=True)
class Budget:
    total: int = DEFAULT_TOTAL
    reserve_output: int = DEFAULT_RESERVE_OUTPUT

    def __post_init__(self) -> None:
        _require_count("total", self.total)
        _require_count("reserve_output", self.reserve_output)
        if self.total < MIN_TOTAL:
            raise ValueError(f"total must be at least {MIN_TOTAL}")
        if not 0 < self.reserve_output < self.total:
            raise ValueError("reserve_output must be positive and smaller than total")

    @property
    def input_ceiling(self) -> int:
        """输入部分的上限：总额度减去给模型回复预留的空间。"""
        return self.total - self.reserve_output

    def plan(self, *, fixed: int, current: int, history: int) -> Plan:
        """分配额度。fixed 是 system 与工具契约的合计，current 是本次输入。"""
        for name, value in (("fixed", fixed), ("current", current), ("history", history)):
            _require_count(name, value)

        allowance = self.input_ceiling - fixed - current
        if allowance < 0:
            # 硬约束就装不下：该缩减规则或工具，而不是裁历史。
            raise BudgetExceeded(limit=self.input_ceiling, used=fixed + current,
                                 reason="fixed_and_current")

        if history <= allowance:
            level = "full"
        elif allowance >= MIN_HISTORY_TOKENS:
            level = "compact"
        elif allowance > 0:
            level = "recent_only"
        else:
            level = "minimal"

        return Plan(total=self.total, reserved_output=self.reserve_output, fixed=fixed,
                    current=current, history=history, history_allowance=allowance,
                    level=level)

    def enforce(self, messages: Sequence[Mapping[str, Any]], *,
                tools: Sequence[Mapping[str, Any]] = ()) -> int:
        """出口复核，返回本次发送的消息与工具 schema 的估算总量。"""
        used = estimate_messages(messages) + estimate_tool_schemas(tools)
        if used > self.input_ceiling:
            raise BudgetExceeded(limit=self.input_ceiling, used=used, reason="assembled")
        return used
