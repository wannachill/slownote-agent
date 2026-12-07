"""知识召唤：证据、空召回与故障分开，不能把故障解释成「指南没有依据」。"""

import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from .chunking import chunk_document, load_json_dir, load_markdown
from .embedding import EmbeddingBackend, embed_query, get_embedding_backend
from .rerank import Reranker, get_reranker, rerank
from .retrieval import hybrid_search
from .store import RAGStore
from .types import Chunk, RetrievalHit
from .wiki import parse_index

LOGGER = logging.getLogger(__name__)
InvocationStatus = Literal["grounded", "no_evidence", "unavailable"]


@dataclass
class InvocationResult:
    """只保存通过绝对门槛的证据；不将用户原文放入结果或日志。"""

    status: InvocationStatus
    hits: list[RetrievalHit] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return self.status == "grounded" and bool(self.hits)

    def evidence(self) -> list[dict]:
        if not self.has_evidence:
            return []
        out = []
        for hit in self.hits:
            c = hit.chunk
            item = {"source_id": c.source_id, "citation": c.citation, "chunk_id": c.chunk_id,
                    "title": c.title, "locator": c.locator, "excerpt": c.text, "kind": c.kind,
                    "relevance_score": round(hit.rerank_score, 4), "ranking_score": round(hit.final_score, 4)}
            if c.url:
                item["url"] = c.url
            out.append(item)
        return out

    def trace(self) -> list[str]:
        return [h.summary() for h in self.hits]


@dataclass(frozen=True)
class CandidateView:
    """给可视化页的只读候选：只有分数和出处，没有用户原文或业务数值。"""

    chunk_id: str
    source_id: str
    citation: str
    locator: str
    excerpt: str
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float
    final_score: float | None
    accepted: bool


@dataclass(frozen=True)
class InspectionResult:
    """检视结果：保留被门槛拒绝的候选，便于展示「为什么拒答」。不含问题原文。"""

    status: InvocationStatus
    candidates: list[CandidateView] = field(default_factory=list)
    embedding_backend: str = ""
    reranker: str = ""
    threshold: float = 0.0
    chunk_count: int = 0
    corpus_fingerprint: str = ""


class KnowledgeInvoker:
    """加载 → 建索引 → BM25/向量/RRF → 精排准入；从不生成答案。"""

    def __init__(
        self,
        *,
        corpus_dir: Path,
        chroma_dir: Path,
        backend: EmbeddingBackend | None = None,
        reranker: Reranker | None = None,
        coarse_k: int = 8,
        top_n: int = 1,  # 演示语料按单问题单章节设计，优先少给而非旁支堆叠。
    ) -> None:
        if not 1 <= top_n <= coarse_k:
            raise ValueError("expected 1 <= top_n <= coarse_k")
        self.corpus_dir = Path(corpus_dir)
        self.store = RAGStore(chroma_dir)
        self.backend = backend or get_embedding_backend()
        self.reranker = reranker or get_reranker()
        self.coarse_k = coarse_k
        self.top_n = top_n
        self._chunks: list[Chunk] | None = None
        self._vecs: list[list[float]] | None = None

    @property
    def chunks(self) -> list[Chunk]:
        if self._chunks is None:
            if not self.corpus_dir.is_dir():
                raise ValueError("guide corpus directory missing")
            chunks = [c for doc in load_json_dir(self.corpus_dir) for c in chunk_document(doc)]
            wiki_dir = self.corpus_dir / "wiki"
            index_path = wiki_dir / "index.md"
            managed_pages = ({entry.path for entry in parse_index(index_path.read_text(encoding="utf-8"))}
                             if index_path.is_file() else set())
            for path in sorted(wiki_dir.rglob("*.md")):
                relative_path = path.relative_to(wiki_dir).as_posix()
                if relative_path in {"index.md", "log.md"} or relative_path in managed_pages:
                    continue
                sid = f"wiki:{path.relative_to(wiki_dir).with_suffix('').as_posix()}"
                for doc in load_markdown(path, source_id=sid):
                    chunks.extend(chunk_document(doc, kind="wiki"))
            self._chunks = chunks
        return self._chunks

    @property
    def vectors(self) -> list[list[float]]:
        if self._vecs is None:
            self._vecs = self.store.load(self.chunks, self.backend)
        return self._vecs

    def index(self) -> int:
        """构建或复用精确版本；失败抛给装配层，不能标记半成品为可用。"""
        self._chunks = self._vecs = None
        count, self._vecs = self.store.rebuild_and_load(self.chunks, self.backend)
        return count

    def invoke(self, question: str) -> InvocationResult:
        stage = "load_index"
        try:
            vectors = self.vectors
            if not vectors or not question.strip():
                return InvocationResult("no_evidence")
            stage = "embed_query"
            qvec = embed_query(question, self.backend)
            stage = "hybrid_search"
            coarse = hybrid_search(question, self.chunks, query_vec=qvec, chunk_vecs=vectors, top_k=self.coarse_k)
            stage = "rerank"
            hits = rerank(question, coarse, reranker=self.reranker, top_n=self.top_n)
        except Exception:
            # 阶段只来自固定集合；不记录原始问题、异常正文、路径或业务值。
            LOGGER.warning("rag.retrieval_unavailable stage=%s", stage)
            return InvocationResult("unavailable")
        return InvocationResult("grounded" if hits else "no_evidence", hits)

    def inspect(self, question: str) -> InspectionResult:
        """同一检索管线的只读视图：粗排候选 + 精排分数 + 准入判定。

        与 invoke() 共用后端、语料和 reranker；不生成答案、不写库、不把问题写入结果。
        失败时返回 unavailable，不泄漏异常正文。
        """
        base = InspectionResult(
            status="no_evidence", embedding_backend=self.backend.name,
            reranker=self.reranker.name, threshold=float(self.reranker.min_score),
            chunk_count=len(self.chunks),
            corpus_fingerprint=self.store.corpus_fingerprint(self.chunks)[:8],
        )
        if not question.strip():
            return base
        try:
            vectors = self.vectors
            if not vectors:
                return base
            qvec = embed_query(question, self.backend)
            coarse = hybrid_search(question, self.chunks, query_vec=qvec,
                                   chunk_vecs=vectors, top_k=self.coarse_k)
            scores = self.reranker.score(question, [h.chunk for h in coarse])
            if len(scores) != len(coarse) or not all(math.isfinite(s) for s in scores):
                raise ValueError("invalid reranking scores")
            admitted = rerank(question, coarse, reranker=self.reranker, top_n=self.top_n)
        except Exception:
            LOGGER.warning("rag.inspect_unavailable")
            return replace(base, status="unavailable")
        finals = {hit.chunk.chunk_id: hit.final_score for hit in admitted}
        candidates = []
        for hit, score in zip(coarse, scores):
            accepted = score > 0 and score >= float(self.reranker.min_score)
            candidates.append(CandidateView(
                chunk_id=hit.chunk.chunk_id, source_id=hit.chunk.source_id, citation=hit.chunk.citation,
                locator=hit.chunk.locator, excerpt=hit.chunk.text[:120],
                bm25_score=round(hit.bm25_score, 4), vector_score=round(hit.vector_score, 4),
                rrf_score=round(hit.rrf_score, 4), rerank_score=round(score, 4),
                final_score=round(finals[hit.chunk.chunk_id], 4)
                if hit.chunk.chunk_id in finals else None,
                accepted=accepted,
            ))
        return replace(base, status="grounded" if admitted else "no_evidence", candidates=candidates)

    def close(self) -> None:
        try:
            self.store.close()
        except Exception:
            LOGGER.warning("rag.close_failed")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
