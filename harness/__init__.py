"""自主 Agent Harness：模型决定调用哪个工具、何时结束，循环执行而非硬编码工作流。

与旧 src/graph 的关系：
- 旧图是「确定性安全执行层」：确认、版本校验、幂等写入已在其中验证。
- harness 在其上包一层自主决策循环：模型看到用户输入 + 工具清单，自行选工具、传参、
  读结果、再决定是否继续；写操作仍走提案→审计→确认令牌，不把数据库凭证交给模型。

面试要点：
1. agent loop 与工作流的分界：控制流由模型在运行时决定，不在代码里写死。
2. 工具分级：读工具可任意调用；写工具只产出提案，落库需确认令牌。
3. 可撤销审计：每次写入记录 before/after，一键回滚，支撑「自主执行 + 可撤销」。
"""

from .audit import AuditLog, AuditEntry, UndoResult
from .tools import ToolRegistry, ToolResult, build_default_registry
from .agent import AutonomousAgent, AgentResult, AgentStep
from .runtime import open_harness

__all__ = [
    "AuditLog", "AuditEntry", "UndoResult",
    "ToolRegistry", "ToolResult", "build_default_registry",
    "AutonomousAgent", "AgentResult", "AgentStep", "open_harness",
]
