"""同一会话恢复待确认草稿；新一轮先清空已完成的 checkpoint。"""

from threading import RLock
from typing import Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import tracing_context

from src.graph.services import RuntimeServices
from src.graph.state import ConfirmationDecision, PendingConfirmation, TurnInput, TurnResult
from src.graph.workflow import build_graph
from src.observability.ledger import span, status_from_result

_LOCK = RLock()  # 本地单进程：多个 Streamlit 浏览器会话也不能并发消费同一草稿。


class MainAgent(Protocol):
    def handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult: ...
    def resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult: ...


def _waiting(pending: PendingConfirmation) -> TurnResult:
    return {"status": "needs_confirmation", "text": pending["preview"], "confirmation": dict(pending)}


class TextAgent:
    def __init__(self, services: RuntimeServices, *, saver: BaseCheckpointSaver | None = None) -> None:
        self._services = services
        self._saver = saver if saver is not None else InMemorySaver()
        self._graph = build_graph().compile(checkpointer=self._saver)

    @staticmethod
    def _config(thread_id: str):
        return {"configurable": {"thread_id": thread_id}}

    def pending(self, *, thread_id: str) -> PendingConfirmation | None:
        with _LOCK, tracing_context(enabled=False):
            snapshot = self._graph.get_state(self._config(thread_id))
            for task in snapshot.tasks:
                if task.name == "confirm_draft" and task.interrupts:
                    return dict(task.interrupts[0].value)
        return None

    def handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult:
        with span("handle_turn", "entry") as event:
            result = self._handle_turn(thread_id=thread_id, turn=turn)
            event.status(status_from_result(result))
            return result

    def _handle_turn(self, *, thread_id: str, turn: TurnInput) -> TurnResult:
        with _LOCK, tracing_context(enabled=False):
            pending = self.pending(thread_id=thread_id)
            if pending:
                return _waiting(pending)
            # 一个会话仅保留等待确认的短期状态，不把上轮草稿混入这一轮。
            self._saver.delete_thread(thread_id)
            state = self._graph.invoke({"turn": turn}, self._config(thread_id), context=self._services)
            if state.get("__interrupt__"):
                return _waiting(state["__interrupt__"][0].value)
            self._saver.delete_thread(thread_id)
            return state["result"]

    def resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult:
        with span("resume_confirmation", "entry") as event:
            result = self._resume_confirmation(thread_id=thread_id, decision=decision)
            event.status(status_from_result(result))
            return result

    def _resume_confirmation(self, *, thread_id: str, decision: ConfirmationDecision) -> TurnResult:
        with _LOCK, tracing_context(enabled=False):
            pending = self.pending(thread_id=thread_id)
            if pending is None:
                return {"status": "needs_clarification", "text": "当前会话没有待确认草稿，未写入。"}
            if set(decision) != {"action", "draft_version"} or decision["action"] not in ("approve", "revise", "cancel") or decision["draft_version"] != pending["draft_version"]:
                return _waiting(pending)
            state = self._graph.invoke(Command(resume=dict(decision)), self._config(thread_id), context=self._services)
            self._saver.delete_thread(thread_id)
            return state["result"]
