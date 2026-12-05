"""健康顾问子图：只选择已有证据，不让自由生成的医疗结论进入输出。"""

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from src.graph.state import Evidence, TurnResult
from src.observability.ledger import span

SYSTEM_PROMPT = (
    '你是只读育儿指南顾问。输入是问题和审核过的指南摘要。只选择能够直接支持回答的证据。'
    '不得做诊断、给药、推荐个体化方案或调用工具。优先匹配 chunk_id，没有时用 source_id；输出 JSON {"source_ids":["匹配的ID"]}，不适用则返回空列表。'
)
REFUSAL = "本地指南没有足够依据回答这条问题。我不会根据记录推断健康情况或给出诊断。"


class AdvisorState(TypedDict, total=False):
    question: str
    evidence: list[Evidence]
    result: TurnResult


class HealthAdvisor:
    def __init__(self, *, select: Callable[[str, str], object] | None = None) -> None:
        # 顾问只处理调用方提供的已审核指南证据，不持有记录库或写入工具。
        self._select = select
        graph = StateGraph(AdvisorState)
        graph.add_node("select_citations", self._select_citations)
        graph.add_edge(START, "select_citations")
        graph.add_edge("select_citations", END)
        self._graph = graph.compile()

    def answer(self, question: str, evidence: list[Evidence]) -> TurnResult:
        return self._graph.invoke({"question": question, "evidence": evidence})["result"]

    def _select_citations(self, state: AdvisorState) -> AdvisorState:
        evidence = state["evidence"]
        # 少量证据直接透传，省一次往返；准入仍由调用方的检索门槛决定。
        if len(evidence) > 2 and self._select is not None:
            evidence = self._filter_citations(state["question"], evidence, self._select)
        if not evidence:
            return {"result": {"status": "refused", "text": REFUSAL}}
        answer = "\n\n".join(f"{item['excerpt']} [{i}]" for i, item in enumerate(evidence, 1))
        return {"result": {"status": "done", "text": f"{answer}\n\n仅为一般指南信息，不作个体化健康判断。", "evidence": evidence}}

    @staticmethod
    def _filter_citations(question: str, evidence: list[Evidence],
                          select: Callable[[str, str], object]) -> list[Evidence]:
        import json

        payload = json.dumps({"question": question, "sources": evidence}, ensure_ascii=False)
        with span("advisor_selection", "graph") as event:
            # 筛选是优化，不是准入：检索已通过门槛，选择器故障只回退原候选。
            try:
                picked = select(SYSTEM_PROMPT, payload)
            except Exception:
                event.code("advisor_fallback")
                return evidence
            ids = picked.get("source_ids") if isinstance(picked, dict) and picked.keys() == {"source_ids"} else None
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                event.code("advisor_fallback")
                return evidence
            allowed_ids = {item.get("chunk_id", item["source_id"]) for item in evidence}
            selected = set(ids)
            # 合法空选择和越界 ID 沿用拒答契约；它们不是选择器故障。
            if not selected or not selected <= allowed_ids:
                event.status("refused")
                return []
            return [item for item in evidence if item.get("chunk_id", item["source_id"]) in selected]
