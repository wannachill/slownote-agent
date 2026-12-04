"""RAG 控制台：检索诊断、门槛分析、语料切片与索引状态。

只读：不读喂养记录、不写业务库。除用户自己输入的问题外不展示任何用户数据，
也不把问题原文写入日志或结果对象。
"""

import math
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import KnowledgeInvoker
from rag.rerank import DEFAULT_LEXICAL_THRESHOLD, LexicalReranker
from rag.retrieval import tokenize
from src.paths import ROOT, project_path, validate_runtime_path

st.set_page_config(page_title="SlowNote · RAG 控制台", layout="wide")

STAGES = ("BM25", "向量", "RRF", "精排")
STAGE_COLORS = ("#94a3b8", "#0ea5e9", "#8b5cf6", "#f97316")
STATUS_LABELS = {"grounded": "有据 · grounded", "no_evidence": "无据 · no_evidence",
                 "unavailable": "不可用 · unavailable"}
EXAMPLES = ("什么时候添加辅食？", "火星上有水吗", "今天天气怎么样")


def configured_threshold() -> tuple[float, str]:
    """非法环境值降级为默认值并说明，不把配置错误伪装成检索无据。"""
    raw = os.environ.get("SLOWNOTE_RAG_LEXICAL_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_LEXICAL_THRESHOLD, "默认"
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_LEXICAL_THRESHOLD, "环境值非法，已回退默认"
    if not math.isfinite(value):
        return DEFAULT_LEXICAL_THRESHOLD, "环境值非法，已回退默认"
    if not 0 <= value <= 1:
        return DEFAULT_LEXICAL_THRESHOLD, "环境值越界，已回退默认"
    return value, "来自环境变量"


def lab_chroma_dir() -> Path:
    """实验室索引与业务 Chroma 隔离；命名空间只允许 ASCII 短横线/下划线。"""
    namespace = os.environ.get("SLOWNOTE_RAG_LAB_NAMESPACE", "rag-lab").strip() or "rag-lab"
    if not namespace.isascii() or not namespace.replace("-", "").replace("_", "").isalnum():
        raise ValueError("RAG 控制台命名空间不合法")
    return validate_runtime_path(f"data/runtime/{namespace}/chroma-rag-lab")


@st.cache_resource(show_spinner=False)
def lab_invoker() -> KnowledgeInvoker:
    """索引只建一次；调阈值时只替换精排器，不重建 Chroma 集合。"""
    invoker = KnowledgeInvoker(corpus_dir=project_path("data/guides"), chroma_dir=lab_chroma_dir(),
                               reranker=LexicalReranker(DEFAULT_LEXICAL_THRESHOLD))
    invoker.index()
    return invoker


def with_threshold(invoker: KnowledgeInvoker, threshold: float) -> KnowledgeInvoker:
    """只换准入门槛。Local 单会话演示，索引与语料不随阈值变化。"""
    invoker.reranker = LexicalReranker(threshold)
    return invoker


def stage_chart(result) -> alt.Chart | None:
    """四阶段得分按候选分面展示；每个阶段量纲不同，各自独立坐标轴。"""
    if not result.candidates:
        return None
    order = [candidate.citation for candidate in result.candidates]
    rows = [{"候选": candidate.citation, "阶段": stage, "得分": score}
            for candidate in result.candidates
            for stage, score in zip(STAGES, (candidate.bm25_score, candidate.vector_score,
                                             candidate.rrf_score, candidate.rerank_score))]
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar()
        .encode(
            x=alt.X("得分:Q", title=None),
            y=alt.Y("候选:N", sort=order, title=None),
            color=alt.Color("阶段:N", legend=None, scale=alt.Scale(domain=list(STAGES), range=list(STAGE_COLORS))),
            tooltip=["候选:N", "阶段:N", alt.Tooltip("得分:Q", format=".4f")],
        )
        .properties(height=max(90, 30 * len(order)))
        .facet(column=alt.Column("阶段:N", sort=list(STAGES), title=None))
        .resolve_scale(x="independent")
    )
    return chart


def admission_chart(result) -> alt.Chart | None:
    """精排得分与准入门槛的重叠视图：低于红线的候选不会被当作证据。"""
    if not result.candidates:
        return None
    order = [candidate.citation for candidate in result.candidates]
    rows = [{"候选": candidate.citation, "精排得分": candidate.rerank_score,
             "判定": "准入" if candidate.accepted else "未准入"} for candidate in result.candidates]
    bars = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(size=14)
        .encode(
            x=alt.X("精排得分:Q", scale=alt.Scale(domain=[0, 1]), title="精排得分 / 准入门槛"),
            y=alt.Y("候选:N", sort=order, title=None),
            color=alt.Color("判定:N", title=None, scale=alt.Scale(domain=["准入", "未准入"], range=["#16a34a", "#94a3b8"])),
            tooltip=["候选:N", alt.Tooltip("精排得分:Q", format=".4f"), "判定:N"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"门槛": [result.threshold]}))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#dc2626")
        .encode(x="门槛:Q")
    )
    return (bars + rule).properties(height=max(80, 26 * len(order)))


def funnel_chart(result, top_n: int) -> alt.Chart:
    """召回漏斗：库里有多少切片、有多少进粗排、有多少过门槛、最后剩几条证据。"""
    admitted = sum(1 for candidate in result.candidates if candidate.accepted)
    rows = [
        {"环节": "① 语料切片", "数量": result.chunk_count},
        {"环节": f"② 粗排候选 · top {len(result.candidates)}", "数量": len(result.candidates)},
        {"环节": "③ 过准入门槛", "数量": admitted},
        {"环节": f"④ 最终证据 · top {top_n}", "数量": min(admitted, top_n)},
    ]
    order = [row["环节"] for row in rows]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        y=alt.Y("环节:N", sort=order, title=None),
        x=alt.X("数量:Q", title=None, axis=alt.Axis(tickMinStep=1)),
    )
    bars = base.mark_bar(size=22, color="#0ea5e9")
    labels = base.mark_text(align="left", dx=5, color="#475569").encode(text="数量:Q")
    return (bars + labels).properties(height=180)


def sweep_points(result) -> pd.DataFrame:
    """在当前粗排候选内扫阈值：同一批分数，只是“放行线”在移动。"""
    scores = [candidate.rerank_score for candidate in result.candidates]
    return pd.DataFrame([
        {"阈值": step / 100, "准入候选数": sum(1 for score in scores if score > 0 and score >= step / 100)}
        for step in range(0, 101)
    ])


def sweep_chart(result) -> alt.Chart | None:
    if not result.candidates:
        return None
    line = (
        alt.Chart(sweep_points(result))
        .mark_line(interpolate="step-after", color="#0ea5e9", strokeWidth=2)
        .encode(
            x=alt.X("阈值:Q", scale=alt.Scale(domain=[0, 1]), title="精排准入门槛"),
            y=alt.Y("准入候选数:Q", title="本次粗排候选内准入数", axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("阈值:Q", format=".2f"), "准入候选数:Q"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"当前门槛": [result.threshold]}))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#dc2626")
        .encode(x="当前门槛:Q")
    )
    return (line + rule).properties(height=260)


def candidate_table(result) -> pd.DataFrame:
    """精确数值走表格，图表只负责趋势；两者用同一份检索结果。"""
    return pd.DataFrame([
        {"出处": candidate.citation, "定位": candidate.locator, "BM25": candidate.bm25_score,
         "向量": candidate.vector_score, "RRF": candidate.rrf_score, "精排": candidate.rerank_score,
         "最终分": candidate.final_score, "判定": "准入" if candidate.accepted else "未准入"}
        for candidate in result.candidates
    ])


def coverage_terms(question: str, chunk) -> dict:
    """复刻 LexicalReranker 的字面覆盖规则，用于逐词解释。

    规则与 `rag.rerank.LexicalReranker.score` 保持一致：双字权重 3、单字权重 1，
    且必须命中至少一个双字锚点才计分。返回的是解释用的明细，分数仍以检索结果为权威。
    """
    query = set(tokenize(question))
    weights = {term: 3 if term.startswith("2:") else 1 for term in query}
    total = sum(weights.values()) or 1
    if sum(1 for term in query if term.startswith("1:")) < 3:
        return {"score": 0.0, "label": "问题过短，不进入计分", "hit_weight": 0,
                "total_weight": total, "bigrams": [], "unigrams": []}
    candidates = [("标题 + 正文", f"{chunk.heading}\n{chunk.text}")]
    candidates += [(f"关键词「{keyword}」", keyword) for keyword in chunk.keywords]
    best = (0.0, set(), "无命中")
    for label, text in candidates:
        shared = query & set(tokenize(text))
        if not any(term.startswith("2:") for term in shared):
            continue
        score = sum(weights[term] for term in shared) / total
        if score > best[0]:
            best = (score, shared, label)
    score, shared, label = best
    return {
        "score": score,
        "label": label,
        "hit_weight": sum(weights[term] for term in shared),
        "total_weight": total,
        "bigrams": sorted(term[2:] for term in shared if term.startswith("2:")),
        "unigrams": sorted(term[2:] for term in shared if term.startswith("1:")),
    }


def corpus_frame(chunks: list) -> pd.DataFrame:
    """按文档汇总切片：这里是召回基数的分母。"""
    rows: dict[str, dict] = {}
    for chunk in chunks:
        item = rows.setdefault(chunk.source_id, {
            "文档": chunk.source_id, "标题": chunk.title, "类型": chunk.kind,
            "切片数": 0, "字数": 0,
        })
        item["切片数"] += 1
        item["字数"] += len(chunk.text)
    return pd.DataFrame(rows.values())


def chunk_frame(chunks: list, source_id: str) -> pd.DataFrame:
    return pd.DataFrame([
        {"出处": chunk.citation, "定位": chunk.locator, "字数": len(chunk.text),
         "关键词": "、".join(chunk.keywords) or "—",
         "摘要": chunk.text[:60] + ("…" if len(chunk.text) > 60 else "")}
        for chunk in chunks if chunk.source_id == source_id
    ])


def index_summary(invoker: KnowledgeInvoker, chroma_dir: Path) -> pd.DataFrame:
    size = sum(path.stat().st_size for path in chroma_dir.rglob("*") if path.is_file()) \
        if chroma_dir.exists() else 0
    try:
        shown = chroma_dir.relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(chroma_dir)
    return pd.DataFrame([
        {"项": "向量后端", "值": invoker.backend.name},
        {"项": "精排器", "值": invoker.reranker.name},
        {"项": "切片数", "值": str(len(invoker.chunks))},
        {"项": "语料指纹", "值": invoker.store.corpus_fingerprint(invoker.chunks)[:12]},
        {"项": "粗排 top-k", "值": str(invoker.coarse_k)},
        {"项": "最终 top-n", "值": str(invoker.top_n)},
        {"项": "索引目录", "值": shown},
        {"项": "索引占用", "值": f"{size / 1024:.0f} KB"},
    ])


def render_diagnosis(result, asked_question: str, chunks: list, top_n: int) -> None:
    st.subheader("召回漏斗")
    st.caption("四步分母逐级收窄：库里的切片不会都进粗排，进粗排的候选也不会都成为证据。")
    st.altair_chart(funnel_chart(result, top_n), width="stretch")

    if not result.candidates:
        st.caption("没有进入粗排的候选。")
    else:
        st.subheader("逐级打分")
        st.caption("四阶段量纲不同，各自独立坐标轴；这里看的是同一批候选在被逐级打分。")
        st.altair_chart(stage_chart(result), width="stretch")

        st.subheader("准入判定")
        st.caption(f"红色虚线是当前准入门槛 {result.threshold:.2f}；低于它的候选只用于解释为什么拒答。")
        st.altair_chart(admission_chart(result), width="stretch")
        st.dataframe(candidate_table(result), width="stretch", hide_index=True,
                     column_config={"最终分": st.column_config.NumberColumn(format="%.4f"),
                                    "精排": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                          format="%.4f")})

        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        with st.expander("候选切片原文与命中词分解"):
            st.caption("精排是字面覆盖率：双字锚点权重 3、单字权重 1，无锚点不计分。下面是同一规则下的逐词明细。")
            for i, candidate in enumerate(result.candidates, 1):
                marker = "准入" if candidate.accepted else "未准入"
                st.markdown(f"**{i} · {candidate.citation} · {marker}**")
                st.caption(f"chunk_id {candidate.chunk_id} · {candidate.locator}")
                st.write(candidate.excerpt)
                chunk = by_id.get(candidate.chunk_id)
                if chunk is not None:
                    terms = coverage_terms(asked_question, chunk)
                    bigrams = "、".join(terms["bigrams"]) or "无"
                    unigrams = "、".join(terms["unigrams"]) or "无"
                    st.caption(f"覆盖率 {terms['score']:.3f} = 命中权重 "
                               f"{terms['hit_weight']}/{terms['total_weight']} · 来源 {terms['label']}")
                    st.caption(f"双字锚点：{bigrams} ｜ 单字：{unigrams}")

    st.subheader("证据与结论")
    if result.status == "grounded":
        st.success("答案只能由下列出处改写；无出处不生成。")
        for candidate in [c for c in result.candidates if c.accepted]:
            with st.container(border=True):
                st.caption(f"出处 {candidate.citation} · {candidate.locator}")
                st.write(candidate.excerpt)
                st.caption(f"相关度 {candidate.rerank_score:.4f} · 门槛 {result.threshold:.2f}")
    elif result.status == "no_evidence":
        best = max((c.rerank_score for c in result.candidates), default=0.0)
        st.warning(f"候选最高精排分 {best:.4f}，未达门槛 {result.threshold:.2f}，拒绝生成答案。")


def render_gate(result) -> None:
    st.subheader("门槛扫描")
    st.caption("同一批候选分数，只移动放行线：横轴是门槛，纵轴是本次粗排候选里能过线的数量。")
    if not result.candidates:
        st.caption("没有候选可扫描。")
        return
    st.altair_chart(sweep_chart(result), width="stretch")
    st.caption(f"红线是当前门槛 {result.threshold:.2f}。曲线是阶梯状，因为门槛只在候选分数附近才有意义；"
               "扫描范围只覆盖本次粗排的候选，不代表全库。")

    st.subheader("每个候选的门槛余量")
    table = pd.DataFrame([
        {"出处": c.citation, "精排得分": c.rerank_score,
         "距门槛": round(c.rerank_score - result.threshold, 4),
         "判定": "准入" if c.accepted else "未准入"}
        for c in result.candidates
    ]).sort_values("精排得分", ascending=False)
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config={"精排得分": st.column_config.ProgressColumn(
                     min_value=0.0, max_value=1.0, format="%.4f")})
    st.caption("「距门槛」为正表示过线；为负说明差多少。拒答不是模型判断，是这道算术。")


def render_corpus(chunks: list) -> None:
    st.subheader("语料文档")
    st.caption("「类型」区分 JSON 原文（raw）与导入的 Markdown（wiki）；两者走同一套切片与检索。")
    st.dataframe(corpus_frame(chunks), width="stretch", hide_index=True)

    source_ids = sorted({chunk.source_id for chunk in chunks})
    if not source_ids:
        return
    picked = st.selectbox("查看某篇文档的切片", source_ids, key="lab-corpus-doc")
    st.dataframe(chunk_frame(chunks, picked), width="stretch", hide_index=True)
    with st.expander("切片正文"):
        for chunk in chunks:
            if chunk.source_id != picked:
                continue
            st.markdown(f"**{chunk.citation} · {chunk.locator}**")
            st.caption(f"{len(chunk.text)} 字 · chunk_id {chunk.chunk_id}")
            st.write(chunk.text)


def render_index(invoker: KnowledgeInvoker) -> None:
    st.subheader("索引状态")
    st.caption("索引指纹由切片内容与后端名共同决定；语料改一个字，指纹就变，旧集合不会被误用。")
    st.dataframe(index_summary(invoker, lab_chroma_dir()), width="stretch", hide_index=True)
    st.caption("半成品索引不会被标记为可用；加载失败按 unavailable 处理，不降级成「没有依据」。")


def view() -> None:
    st.title("RAG 控制台")
    st.caption("同一检索链路的只读视图：切片 → 粗排 → 精排 → 准入 → 证据 · 不读喂养记录 · 不写业务库")

    env_threshold, threshold_source = configured_threshold()
    with st.sidebar:
        st.header("查询")
        threshold = st.slider("精排准入门槛", min_value=0.0, max_value=1.0,
                              value=env_threshold, step=0.01, key="lab-threshold")
        st.caption(f"来源：{threshold_source}。阈值越高越保守；低于门槛的候选不会被当作证据。")
        st.divider()
        st.caption("示例问题")
        for text in EXAMPLES:
            if st.button(text, width="stretch"):
                st.session_state["lab-question"] = text
                st.session_state["lab-run"] = True

    question = st.text_input("输入一个育儿指南问题", key="lab-question", placeholder="例如：什么时候添加辅食？")
    clicked = st.button("检索", type="primary")
    queued = bool(st.session_state.pop("lab-run", False))

    invoker = with_threshold(lab_invoker(), float(threshold))
    chunks = invoker.chunks

    if not (clicked or queued) or not question.strip():
        st.info("输入问题后，这里会展示召回漏斗、逐级打分、门槛扫描、语料切片与索引状态。")
        st.subheader("语料概览")
        st.caption("先看分母：这个库目前只有这些切片，任何召回都从这里开始。")
        st.dataframe(corpus_frame(chunks), width="stretch", hide_index=True)
        return

    asked = question.strip()
    with st.spinner("正在检索本地指南…"):
        result = invoker.inspect(asked)

    status_col, config_col = st.columns([0.8, 2.2], gap="large", vertical_alignment="center")
    with status_col:
        st.metric("结论", STATUS_LABELS[result.status])
    with config_col:
        st.caption(f"向量后端：{result.embedding_backend} · 精排器：{result.reranker} · "
                   f"门槛：{result.threshold:.2f} · 语料切片：{result.chunk_count} · "
                   f"语料指纹：{result.corpus_fingerprint}")

    tab_diag, tab_gate, tab_corpus, tab_index = st.tabs(["检索诊断", "门槛分析", "语料与切片", "索引状态"])

    with tab_diag:
        if result.status == "unavailable":
            st.error("本地检索暂不可用。这是基础设施状态，不代表指南没有依据。")
        else:
            render_diagnosis(result, asked, chunks, invoker.top_n)

    with tab_gate:
        if result.status == "unavailable":
            st.error("检索不可用，无法扫描门槛。")
        else:
            render_gate(result)

    with tab_corpus:
        render_corpus(chunks)

    with tab_index:
        render_index(invoker)

    st.caption("本页只展示语料切片与分数，不读取喂养记录、不写入数据库。")


try:
    view()
except (ValueError, OSError) as error:
    st.error(str(error))
