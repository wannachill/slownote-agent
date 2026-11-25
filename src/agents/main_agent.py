"""主入口：统一文字与转写后的输入，并绑定可信的会话 ID。"""

from typing import Protocol

from src.graph.state import ConfirmationDecision, TurnInput, TurnResult


class MainAgent(Protocol):
    def handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult:
        """服务端提供 thread_id；拒绝越过待确认草稿启动写入。"""
        ...

    def resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult:
        """同会话恢复，校验原草稿；修改后必须重新回显确认。"""
        ...
