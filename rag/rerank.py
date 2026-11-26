"""精排：Cross-Encoder 对 (query, chunk) 联合打分，默认轻量 fallback。

业务锚点：粗排快但粗，Top-8 里常混入「标题相关、内容无关」的切片。
Cross-Encoder 让 query 与候选文本互相 attention，精度显著高（面试高频考点）。
硬件约束：8GB 显存可跑 bge-reranker-v2-m3（约 2.2GB fp16），但不能与生成模型同时驻留，
因此做按需加载 + 显式阈值；无依赖时回退到加权词法覆盖，保证链路完整可跑。
"""

import math
import unicodedata
from typing import Protocol, Sequence

from .retrieval import tokenize
from .types import RetrievalHit

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


class Reranker(Protocol):
    name: str
    min_score: float   # 低于此分视为不相关，防止「任何问题都有命中」

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LexicalReranker:
    """零依赖精排：查询词覆盖率 + 位置加权，明确不冒充语义模型。"""

    name = "lexical-coverage"
    min_score = 0.12   # 查询词覆盖率门槛；冒烟测试调出，过低会误杀、过高会拒答

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(texts)
        out = []
        for text in texts:
            tokens = tokenize(text)
            doc = set(tokens)
            overlap = len(q & doc) / len(q)
            # 查询词在文首出现视为更相关（标题/结论前置）
            early = sum(1 for t in set(tokens[: max(1, len(tokens) // 3)]) if t in q) / len(q)
            out.append(0.7 * overlap + 0.3 * early)
        return out


class CrossEncoderReranker:
    """可选精排：bge-reranker-v2-m3，需 FlagEmbedding + 权重。"""

    name = "bge-reranker-v2-m3"
    min_score = 0.0    # Cross-Encoder logits 需按实测校准；0 为保守起点

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        from FlagEmbedding import FlagReranker  # type: ignore

        self._model = FlagReranker(model_name, use_fp16=False)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        pairs = [[query, t] for t in texts]
        return [float(v) for v in self._model.compute_score(pairs)]


def get_reranker(prefer: str = "auto") -> Reranker:
    if prefer == "lexical":
        return LexicalReranker()
    if prefer == "cross":
        return CrossEncoderReranker()
    if prefer != "auto":
        raise ValueError("reranker must be auto | lexical | cross")
    try:
        import importlib.util
        if importlib.util.find_spec("FlagEmbedding") is not None:
            return CrossEncoderReranker()
    except Exception:
        pass
    return LexicalReranker()


def rerank(
    query: str,
    hits: list[RetrievalHit],
    *,
    reranker: Reranker | None = None,
    top_n: int = 4,
    w_model: float = 0.6,
    w_rrf: float = 0.4,
) -> list[RetrievalHit]:
    """对粗排 Top-K 精排，输出按 final_score 降序的 Top-N。"""
    if not hits:
        return []
    reranker = reranker or get_reranker()
    # 把语料自带的「用户问法」keywords 并入精排文本：这正是召回的语义桥，
    # 例如摘要写「六个月引入固体」，keywords 写「什么时候添加辅食」。
    texts = [
        f"{h.chunk.heading} {' '.join(h.chunk.keywords)} {h.chunk.text}"
        for h in hits
    ]
    scores = reranker.score(query, texts)

    def norm(values: Sequence[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if math.isclose(hi, lo):
            # 全相等：若本身为 0 说明无相关性，不能归一化成 1
            return [1.0] * len(values) if hi > 0 else [0.0] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    model_n = norm(scores)
    rrf_n = norm([h.rrf_score for h in hits])
    out = []
    for hit, raw, m, r in zip(hits, scores, model_n, rrf_n):
        # 相关性门槛：精排原始分低于阈值直接丢弃，保证无关问题返回空证据
        if float(raw) < getattr(reranker, "min_score", 0.0):
            continue
        out.append(RetrievalHit(
            chunk=hit.chunk,
            bm25_score=hit.bm25_score,
            vector_score=hit.vector_score,
            rrf_score=hit.rrf_score,
            rerank_score=float(raw),
            final_score=w_model * m + w_rrf * r,
        ))
    out.sort(key=lambda h: -h.final_score)
    return out[:top_n]
