"""健康顾问子图：只选择已有证据，不让自由生成的医疗结论进入输出。"""

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from src.graph.state import Evidence, TurnResult
from src.models.deepseek import ModelResponseError
from src.tools.contracts import ReadRecordTools

SYSTEM_PROMPT = (
    '你是只读育儿指南顾问。输入是问题和审核过的指南摘要。只选择能够直接支持回答的证据。'
    '不得做诊断、给药、推荐个体化方案或调用工具。输出 JSON {"source_ids":["匹配的ID"]}；不适用时返回空列表。'
)
REFUSAL = "本地指南没有足够依据回答这条问题。我不会根据记录推断健康情况或给出诊断。"


class AdvisorState(TypedDict, total=False):
    question: str
    evidence: list[Evidence]
    result: TurnResult


class HealthAdvisor:
    def __init__(self, *, readonly: ReadRecordTools, select: Callable[[str, str], dict] | None = None) -> None:
        # 只注入读能力；普通指南问答不调用宝宝数据库，也不把记录交给 LLM。
        self.readonly = readonly
        self._select = select
        graph = StateGraph(AdvisorState)
        graph.add_node("select_citations", self._select_citations)
        graph.add_edge(START, "select_citations")
        graph.add_edge("select_citations", END)
        self._graph = graph.compile()

    def answer(self, question: str, evidence: list[Evidence]) -> TurnResult:
        return self._graph.invoke({"question": question, "evidence": evidence})["result"]

    def _select_citations(self, state: AdvisorState) -> AdvisorState:
        import json

        evidence = state["evidence"]
        if evidence and self._select:
            payload = json.dumps({"question": state["question"], "sources": evidence}, ensure_ascii=False)
            try:
                picked = self._select(SYSTEM_PROMPT, payload)
                ids = picked.get("source_ids")
                if set(picked) != {"source_ids"} or not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                    evidence = []
                else:
                    evidence = [item for item in evidence if item["source_id"] in ids]
            except ModelResponseError:
                evidence = []
        if not evidence:
            return {"result": {"status": "refused", "text": REFUSAL}}
        answer = "\n\n".join(f"{item['excerpt']} [{i}]" for i, item in enumerate(evidence, 1))
        return {"result": {"status": "done", "text": f"{answer}\n\n仅为一般指南信息，不作个体化健康判断。", "evidence": evidence}}
