"""管理一轮输入与确认恢复；阶段 2 不把会话或待确认草稿持久化。"""

from threading import Lock
from typing import Protocol
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import tracing_context

from src.graph.services import RuntimeServices
from src.graph.state import ConfirmationDecision, PendingConfirmation, TurnInput, TurnResult
from src.graph.workflow import build_graph


class MainAgent(Protocol):
    def handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult: ...
    def resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult: ...


def _waiting(pending: PendingConfirmation) -> TurnResult:
    return {"status": "needs_confirmation", "text": pending["preview"], "confirmation": dict(pending)}


class TextAgent:
    """每条新输入使用独立 checkpoint，防止上轮草稿或确认遗留到本轮。"""

    def __init__(self, services: RuntimeServices) -> None:
        self._services = services
        self._saver = InMemorySaver()
        self._graph = build_graph().compile(checkpointer=self._saver)
        self._pending: dict[str, tuple[str, PendingConfirmation]] = {}
        self._lock = Lock()  # 本地单进程；同一待确认草稿不能同时被批准两次。

    def handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult:
        with self._lock, tracing_context(enabled=False):
            if thread_id in self._pending:
                return _waiting(self._pending[thread_id][1])
            checkpoint_id = uuid4().hex
            try:
                state = self._graph.invoke({"turn": turn}, {"configurable": {"thread_id": checkpoint_id}}, context=self._services)
                if state.get("__interrupt__"):
                    pending: PendingConfirmation = state["__interrupt__"][0].value
                    self._pending[thread_id] = (checkpoint_id, dict(pending))
                    return _waiting(pending)
                return state["result"]
            finally:
                if thread_id not in self._pending:
                    self._saver.delete_thread(checkpoint_id)

    def resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult:
        with self._lock, tracing_context(enabled=False):
            saved = self._pending.get(thread_id)
            if saved is None:
                return {"status": "needs_clarification", "text": "当前会话没有待确认草稿，未写入。"}
            checkpoint_id, pending = saved
            if set(decision) != {"action", "draft_version"} or decision["action"] not in ("approve", "revise", "cancel") or decision["draft_version"] != pending["draft_version"]:
                return _waiting(pending)
            try:
                state = self._graph.invoke(
                    Command(resume=dict(decision)), {"configurable": {"thread_id": checkpoint_id}}, context=self._services,
                )
                return state["result"]
            finally:
                self._pending.pop(thread_id)
                self._saver.delete_thread(checkpoint_id)
