"""DeepSeek OpenAI 兼容 API：意图用 JSON，喂养用单一无副作用的提案 schema。"""

import json
from typing import Protocol

from openai import OpenAI, OpenAIError
from openai.types.chat import ChatCompletion, ChatCompletionFunctionToolParam, ChatCompletionMessage

from src.graph.state import IntentDecision
from src.guardrails.policy import explicit_amount
from src.observability.ledger import Span, span


class ModelResponseError(Exception):
    """API 不可用或响应不合约；不把 SDK 错误中的请求/响应展示给用户。"""


class TurnModel(Protocol):
    def classify(self, text: str) -> IntentDecision | None: ...
    def propose_feeding(self, text: str) -> dict[str, object]: ...


TOOL_NAME = "propose_feeding"
FEEDING_TOOL: ChatCompletionFunctionToolParam = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "提取用户明确给出的一次喂养奶量。仅提议参数，不写记录。",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "amount_ml": {"type": "integer", "description": "原话中的整数毫升数，不换算、不猜测"},
            },
            "required": ["amount_ml"],
        },
    },
}


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError("duplicate JSON field")
        parsed[key] = value
    return parsed


def _json_object(raw: str | None) -> dict[str, object]:
    try:
        data = json.loads(raw or "", object_pairs_hook=_unique_fields)
    except (ValueError, TypeError, RecursionError):
        raise ModelResponseError("invalid model JSON") from None
    if not isinstance(data, dict):
        raise ModelResponseError("expected model JSON object")
    return data


class DeepSeekTurnModel:
    def __init__(self, client: OpenAI, model: str) -> None:
        self._client, self._model = client, model

    def _ask(self, text: str, system: str, *, tool: bool) -> ChatCompletionMessage:
        with span("deepseek_tool_proposal" if tool else "deepseek_json", "model") as event:
            return self._request(text, system, tool=tool, event=event)

    def _request(self, text: str, system: str, *, tool: bool, event: Span) -> ChatCompletionMessage:
        try:
            args = {
                "model": self._model, "max_tokens": 256, "temperature": 0,
                "extra_body": {"thinking": {"type": "disabled"}},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            }
            response = (
                self._client.chat.completions.create(**args, tools=[FEEDING_TOOL], tool_choice={"type": "function", "function": {"name": TOOL_NAME}}) if tool
                else self._client.chat.completions.create(**args, response_format={"type": "json_object"})
            )
        except OpenAIError:
            raise ModelResponseError("provider request failed") from None
        if isinstance(response, ChatCompletion):
            event.usage(response.usage)
        if not isinstance(response, ChatCompletion) or not response.choices or len(response.choices) != 1:
            raise ModelResponseError("expected one completion")
        choice = response.choices[0]
        if (tool and choice.finish_reason != "tool_calls") or (not tool and choice.finish_reason != "stop"):
            raise ModelResponseError("incomplete or missing model result")
        if choice.message is None:
            raise ModelResponseError("missing model message")
        return choice.message

    def json_decision(self, system: str, text: str) -> dict[str, object]:
        return _json_object(self._ask(text, system, tool=False).content)

    def classify(self, text: str) -> IntentDecision:
        response = self._ask(text, (
            '只分类，不回答。JSON 例：{"intent":"query","confidence":0.92}。'
            'record=用户想新增一条记录；query=查看已有记录或统计；qa=问一般知识或建议；'
            '不明确、否定尚未发生或多个意图用 null。置信度为 0 到 1 的数字。'
            '区分“喝了奶”与“喝了多少奶”；只返回 intent 和 confidence。'
        ), tool=False)
        parsed = _json_object(response.content)
        if set(parsed) != {"intent", "confidence"}:
            raise ModelResponseError("classification keys mismatch")
        intent, score = parsed["intent"], parsed["confidence"]
        if intent not in (None, "record", "query", "qa") or type(score) not in (int, float) or not 0 <= score <= 1:
            raise ModelResponseError("invalid classification")
        return {"intent": intent, "confidence": float(score), "source": "llm"}

    def propose_feeding(self, text: str) -> dict[str, object]:
        response = self._ask(text, "只用 propose_feeding 提取原话明确给出的奶量，不执行、不编造。", tool=True)
        calls = response.tool_calls or []
        if len(calls) != 1 or calls[0].type != "function" or calls[0].function.name != TOOL_NAME:
            raise ModelResponseError("unexpected tool proposal")
        # 参数交给应用层与原话比对；模型从未收到 save_record 工具。
        return _json_object(calls[0].function.arguments)


class OfflineTurnModel:
    """明确标识的本地演示：只用白名单规则，不把 mock 冒充真实 Function calling。"""

    def classify(self, text: str) -> None:
        return None

    def propose_feeding(self, text: str) -> dict[str, object]:
        amount = explicit_amount(text)
        if amount is None:
            raise ModelResponseError("not an offline feeding utterance")
        return {"amount_ml": amount}
