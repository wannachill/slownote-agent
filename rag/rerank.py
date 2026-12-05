"""精排与证据门槛：绝对相关性负责准入，相对分值只负责已准入证据的排序。"""

import math
import unicodedata
from pathlib import Path
from typing import Protocol, Sequence

from .embedding import local_model_path
from .retrieval import tokenize
from .types import Chunk, RetrievalHit

DEFAULT_LEXICAL_THRESHOLD = 0.68
_SHORT_GUIDE_TOPICS = frozenset({"辅食", "奶瓶"})


def is_short_guide_topic(query: str) -> bool:
    return unicodedata.normalize("NFKC", query).strip() in _SHORT_GUIDE_TOPICS


def lexical_fields(query: str, terms: set[str], chunk: Chunk) -> list[tuple[str, str]]:
    """检索和解释页共用准入字段；泛词出现在预置问法里不代表能独立回答。"""
    if sum(term.startswith("1:") for term in terms) < 3:
        if not is_short_guide_topic(query):
            return []
        # 两字入口是显式支持的主题；正文顺带提到该词不算出处。
        fields = [("章节标题", chunk.heading)]
    else:
        fields = [("标题 + 正文", f"{chunk.heading}\n{chunk.text}")]
    fields.extend((f"关键词「{keyword}」", keyword) for keyword in chunk.keywords)
    return fields


class Reranker(Protocol):
    name: str
    min_score: float

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]: ...


class LexicalReranker:
    """字面覆盖，非语义置信度。每种问法独立匹配，不能拼接零散词凑门槛。"""

    name = "lexical-coverage"

    def __init__(self, min_score: float = DEFAULT_LEXICAL_THRESHOLD) -> None:
        if not 0 <= min_score <= 1:
            raise ValueError("lexical threshold must be in [0, 1]")
        self.min_score = min_score

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        q = set(tokenize(query))
        # 双字锚点比散落的单字可靠（如「辅食」和「喝奶」）；没有锚点就拒答。
        weights = {term: 3 if term.startswith("2:") else 1 for term in q}
        total = sum(weights.values())

        def coverage(text: str) -> float:
            shared = q.intersection(tokenize(text))
            if not any(t.startswith("2:") for t in shared):
                return 0.0
            return sum(weights[t] for t in shared) / total

        return [max((coverage(text) for _, text in lexical_fields(query, q, chunk)), default=0.0)
                for chunk in chunks]


class CrossEncoderReranker:
    """可选本地交叉编码器；绝对 logits 门槛须按所选权重显式校准。"""

    name = "bge-reranker-v2-m3"

    def __init__(self, model_path: Path | None, *, min_score: float) -> None:
        if not math.isfinite(min_score) or not 0 < min_score <= 1:
            raise ValueError("cross-encoder threshold must be finite and in (0, 1]")
        path = local_model_path(model_path)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.min_score = min_score
        self._torch = torch
        options = {"local_files_only": True, "trust_remote_code": False}
        self._tokenizer = AutoTokenizer.from_pretrained(str(path), **options)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(path), use_safetensors=True, **options,
        ).eval()

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        with self._torch.inference_mode():
            inputs = self._tokenizer([(query, f"{c.heading}\n{c.text}") for c in chunks],
                                     padding=True, truncation=True, max_length=512, return_tensors="pt")
            logits = self._model(**inputs).logits
            if logits.shape != (len(chunks), 1):
                raise ValueError("cross-encoder must emit one logit per candidate")
            return logits[:, 0].tolist()


def get_reranker(prefer: str = "lexical", *, min_score: float | None = None,
                 model_path: Path | None = None) -> Reranker:
    if prefer == "lexical":
        return LexicalReranker(DEFAULT_LEXICAL_THRESHOLD if min_score is None else min_score)
    if prefer == "cross" and min_score is not None:
        return CrossEncoderReranker(model_path, min_score=min_score)
    raise ValueError("select lexical or cross (with local weights and an explicit threshold)")


def rerank(
    query: str,
    hits: list[RetrievalHit],
    *,
    reranker: Reranker | None = None,
    top_n: int = 4,
    w_model: float = 0.6,
    w_rrf: float = 0.4,
) -> list[RetrievalHit]:
    if not hits:
        return []
    reranker = reranker or get_reranker()
    scores = reranker.score(query, [h.chunk for h in hits])
    if len(scores) != len(hits) or not all(map(math.isfinite, scores)) or not math.isfinite(reranker.min_score):
        raise ValueError("invalid reranking scores or threshold")
    # 即使配置 0，零重合（没有可用证据）也不是准入分数。
    accepted = [(hit, score) for hit, score in zip(hits, scores) if score > 0 and score >= reranker.min_score]
    if not accepted:
        return []

    def norm(values: Sequence[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if math.isclose(hi, lo):
            return [1.0] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    model_n = norm([raw for _, raw in accepted])
    rrf_n = norm([hit.rrf_score for hit, _ in accepted])
    out = [RetrievalHit(chunk=hit.chunk, bm25_score=hit.bm25_score, vector_score=hit.vector_score,
                        rrf_score=hit.rrf_score, rerank_score=raw, final_score=w_model * m + w_rrf * r)
           for (hit, raw), m, r in zip(accepted, model_n, rrf_n)]
    out.sort(key=lambda h: (-h.final_score, h.chunk.chunk_id))
    return out[:top_n]
