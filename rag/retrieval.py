"""混合粗排：BM25 + 向量双路召回，RRF 融合。

业务锚点：育儿指南里「辅食」「六个月」这类关键词必须精确命中（BM25 强项），
而「宝宝多大能吃固体」这类口语问法需要语义近似（语义向量强项；默认哈希仅近似字面）。单路都会漏。
RRF 只看排名不看分数绝对值，避免 BM25 与余弦分数不可比的问题。
"""

import math
import re
import unicodedata
from collections import Counter
from typing import Sequence

from .embedding import cosine
from .types import Chunk, RetrievalHit

RRF_K = 60          # 常见取值，抑制头部极端排名差异
BM25_K1 = 1.5
BM25_B = 0.75


# 疑问词/语气词/通用量词：对中文短问句几乎无区分度，却会造成「今天天气怎么样」误命中
_STOP_CHARS = set("的吗呢啊吧呀么怎啥哪哪能可把给被和与及或了着是很就都也还要有在对我你他这那个些请帮一下")
_STOP_BIGRAMS = {"怎么", "什么", "多少", "可以", "是否", "如何", "一下", "这个", "那个", "多少", "怎样", "多大"}


def tokenize(text: str) -> list[str]:
    """中文按字+双字并过滤停用词；无需分词依赖，可复现。"""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower())
    tokens = []
    for word in words:
        tokens.extend(f"1:{c}" for c in word if c not in _STOP_CHARS)
        tokens.extend(
            f"2:{a}{b}" for a, b in zip(word, word[1:])
            if a + b not in _STOP_BIGRAMS and a not in _STOP_CHARS and b not in _STOP_CHARS
        )
    return tokens


class BM25Index:
    """轻量 BM25：纯 Python 实现，小语料足够，避免引入 rank-bm25 依赖。"""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.docs = [tokenize(f"{c.title} {c.heading} {' '.join(c.keywords)} {c.text}") for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.lengths = [len(d) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 1.0
        df: Counter = Counter()
        for doc in self.docs:
            df.update(set(doc))
        self.idf = {t: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tf, self.lengths):
            score = 0.0
            for term in q:
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + BM25_K1 * (1 - BM25_B + BM25_B * length / self.avgdl)
                score += idf * f * (BM25_K1 + 1) / denom if denom else 0.0
            out.append(score)
        return out


def _rrf(rank_lists: list[list[int]], size: int) -> list[float]:
    """Reciprocal Rank Fusion：score = Σ 1/(k+rank)，只看名次。"""
    fused = [0.0] * size
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks, start=1):
            fused[idx] += 1.0 / (RRF_K + rank)
    return fused


def hybrid_search(
    query: str,
    chunks: Sequence[Chunk],
    *,
    query_vec: Sequence[float],
    chunk_vecs: Sequence[Sequence[float]],
    top_k: int = 8,
) -> list[RetrievalHit]:
    """返回按 RRF 粗排的 top_k 命中；向量分数来自调用方，避免重复计算。"""
    if len(chunks) != len(chunk_vecs):
        raise ValueError("embedding count does not match chunks")
    if not chunks:
        return []
    bm25 = BM25Index(chunks)
    bm_scores = bm25.scores(query)
    vec_scores = [cosine(query_vec, v) for v in chunk_vecs]

    bm_ranks = [i for i, _ in sorted(enumerate(bm_scores), key=lambda x: -x[1]) if bm_scores[i] > 0]
    vec_ranks = [i for i, _ in sorted(enumerate(vec_scores), key=lambda x: -x[1]) if vec_scores[i] > 0]
    rrf = _rrf([bm_ranks, vec_ranks], len(chunks))

    hits = [
        RetrievalHit(
            chunk=chunks[i],
            bm25_score=bm_scores[i],
            vector_score=vec_scores[i],
            rrf_score=rrf[i],
            final_score=rrf[i],
        )
        for i in range(len(chunks))
        if rrf[i] > 0
    ]
    hits.sort(key=lambda h: -h.rrf_score)
    return hits[:top_k]
