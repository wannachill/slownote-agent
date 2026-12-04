"""可编译的 LangGraph 拓扑；运行时注入模型与本地工具，不把凭证放入状态。"""

from inspect import signature
from typing import Literal

from langgraph.runtime import Runtime

from src.observability.ledger import observe_update, span, status_from_result

from langgraph.graph import END, START, StateGraph

from . import nodes
from .services import RuntimeServices
from .state import GraphState, InputState, Route


def _after_plan(state: GraphState) -> Route:
    return state.get("route", "clarify")


def _after_review(state: GraphState) -> Literal["preview", "reply"]:
    review = state.get("review")
    return "preview" if review and review["status"] == "pass" else "reply"


def _after_confirmation(state: GraphState) -> Literal["write", "reply"]:
    pending = state.get("pending_confirmation")
    decision = state.get("confirmation")
    turn = state.get("turn")
    if (
        pending and decision and turn
        and decision["action"] == "approve"
        and decision["draft_version"] == pending["draft_version"]
        and pending["baby_id"] == turn["baby_id"]
        and pending["turn_id"] == turn["turn_id"]
    ):
        return "write"
    return "reply"


def _after_retrieval(state: GraphState) -> Literal["advisor", "refuse", "reply"]:
    if "result" in state:
        return "reply"
    return "advisor" if state.get("evidence") else "refuse"


def _instrument(node):
    needs_runtime = "runtime" in signature(node).parameters

    def execute(state: GraphState, runtime: Runtime[RuntimeServices]) -> GraphState:
        with span(node.__name__, "graph") as event:
            update = node(state, runtime) if needs_runtime else node(state)
            observe_update(node.__name__, update)
            if "result" in update:
                event.status(status_from_result(update["result"]))
            return update

    return execute


def build_graph() -> StateGraph[GraphState]:
    """组装五层接口；在调用方注入 checkpointer，避免导入时创建 SQLite。"""
    graph = StateGraph(GraphState, input_schema=InputState, context_schema=RuntimeServices)
    for node in (
        nodes.accept_input, nodes.load_context, nodes.classify_intent, nodes.plan_route,
        nodes.propose_record, nodes.review_draft, nodes.confirm_draft, nodes.persist_record,
        nodes.query_records, nodes.generate_weekly_report, nodes.retrieve_guidance,
        nodes.consult_health_advisor, nodes.refuse_without_evidence, nodes.compose_reply,
        nodes.emit_run_summary,
    ):
        graph.add_node(node.__name__, _instrument(node))

    graph.add_edge(START, "accept_input")
    graph.add_edge("accept_input", "load_context")
    graph.add_edge("load_context", "classify_intent")
    graph.add_edge("classify_intent", "plan_route")
    graph.add_conditional_edges("plan_route", _after_plan, {
        "clarify": "compose_reply", "write_record": "propose_record",
        "query_records": "query_records", "weekly_report": "generate_weekly_report",
        "health_advisor": "retrieve_guidance",
    })
    graph.add_edge("propose_record", "review_draft")
    graph.add_conditional_edges("review_draft", _after_review, {
        "preview": "confirm_draft", "reply": "compose_reply",
    })
    graph.add_conditional_edges("confirm_draft", _after_confirmation, {
        "write": "persist_record", "reply": "compose_reply",
    })
    graph.add_conditional_edges("retrieve_guidance", _after_retrieval, {
        "advisor": "consult_health_advisor", "refuse": "refuse_without_evidence", "reply": "compose_reply",
    })
    for node_name in (
        "persist_record", "query_records", "generate_weekly_report",
        "consult_health_advisor", "refuse_without_evidence",
    ):
        graph.add_edge(node_name, "compose_reply")
    graph.add_edge("compose_reply", "emit_run_summary")
    graph.add_edge("emit_run_summary", END)
    return graph
