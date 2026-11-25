"""节点接口与业务边界。阶段 1 一律失败关闭，避免误执行。"""

from .state import GraphState


def _not_ready(node: str) -> GraphState:
    raise NotImplementedError(f"阶段 1 仅有图契约，尚未实现节点：{node}")


def accept_input(state: GraphState) -> GraphState:
    """交互：检查空输入、归属和时间戳；ASR 在图外，文字不依赖语音供应商。"""
    return _not_ready("accept_input")


def load_context(state: GraphState) -> GraphState:
    """知识：读取当前宝宝的已确认画像；没有上下文就澄清‘老样子’，不猜。"""
    return _not_ready("load_context")


def classify_intent(state: GraphState) -> GraphState:
    """认知：输出记录/查询/问答及置信度；规则兜底不能把歧义升级为写入。"""
    return _not_ready("classify_intent")


def plan_route(state: GraphState) -> GraphState:
    """认知：低置信度先问；常规统计查本地记录，只有指南问答才检索。"""
    return _not_ready("plan_route")


def propose_record(state: GraphState) -> GraphState:
    """能力：Function calling 只负责提出结构化草稿，不调用写工具。"""
    return _not_ready("propose_record")


def review_draft(state: GraphState) -> GraphState:
    """认知：先做确定性校验，再让 LLM 自检语义；模型不能覆盖硬校验。"""
    return _not_ready("review_draft")


def confirm_draft(state: GraphState) -> GraphState:
    """交互：未来使用 interrupt 回显原草稿，恢复时验证同会话和草稿版本。"""
    return _not_ready("confirm_draft")


def persist_record(state: GraphState) -> GraphState:
    """能力：服务端重新验证授权和草稿，以幂等键避免重复确认产生重复记录。"""
    return _not_ready("persist_record")


def query_records(state: GraphState) -> GraphState:
    """能力：查询与统计只读，使用固定接口，简单查询不需要 RAG。"""
    return _not_ready("query_records")


def generate_weekly_report(state: GraphState) -> GraphState:
    """能力：本地数据读取、聚合、撰写作为一个只读技能，不在图中重复实现。"""
    return _not_ready("generate_weekly_report")


def retrieve_guidance(state: GraphState) -> GraphState:
    """知识：检索可引用的指南证据，证据为空时不调用健康顾问。"""
    return _not_ready("retrieve_guidance")


def consult_health_advisor(state: GraphState) -> GraphState:
    """能力：健康顾问受限于指南证据和只读白名单，不做诊断，不提供写工具。"""
    return _not_ready("consult_health_advisor")


def refuse_without_evidence(state: GraphState) -> GraphState:
    """交互：明确说明缺少依据，不编造出处，也不把数据趋势当成医学结论。"""
    return _not_ready("refuse_without_evidence")


def compose_reply(state: GraphState) -> GraphState:
    """交互：复用结构化结果；取消、待澄清、已写入必须有不同文案。"""
    return _not_ready("compose_reply")


def emit_run_summary(state: GraphState) -> GraphState:
    """评估：结束时记录脱敏摘要；异常和中断由运行入口记录，不依赖此节点。"""
    return _not_ready("emit_run_summary")
