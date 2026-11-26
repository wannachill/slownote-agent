"""知识召唤（Knowledge Invocation）：编排检索全链路并输出带出处的证据。

业务锚点：agent 问「6 个月怎么加辅食」时，不是让模型自由回答，
而是先召唤出可核查的指南片段；无证据时返回空列表，由上层拒答。
这是 RAG 与「空泛问答工具」的分界线。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .chunking import load_json_dir, chunk_document
from .embedding import EmbeddingBackend, embed_query, get_embedding_backend
from .rerank import rerank
from .retrieval import hybrid_search
from .store import RAGStore
from .types import Chunk, RetrievalHit


@dataclass
class InvocationResult:
    """一次知识召唤的完整结果：证据 + 可展示的排序轨迹。"""

    question: str
    hits: list[RetrievalHit] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return bool(self.hits)

    def evidence(self, min_score: float = 0.0) -> list[dict]:
        """转成与 src.graph.state.Evidence 兼容的字典；只保留过阈值者。"""
        out = []
        for hit in self.hits:
            if hit.final_score < min_score:
                continue
            c = hit.chunk
            item = {
                "source_id": c.source_id,
                "title": c.title,
                "locator": c.locator,
                "excerpt": c.text,
                "kind": c.kind,
                "score": round(hit.final_score, 4),
            }
            if c.url:
                item["url"] = c.url
            out.append(item)
        return out

    def trace(self) -> list[str]:
        return [h.summary() for h in self.hits]


class KnowledgeInvoker:
    """端到端检索器：加载 → 建索引 → 混合粗排 → 精排 → 证据。"""

    def __init__(
        self,
        *,
        corpus_dir: Path,
        chroma_dir: Path,
        backend: EmbeddingBackend | None = None,
        coarse_k: int = 8,
        top_n: int = 4,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.store = RAGStore(Path(chroma_dir))
        self.backend = backend or get_embedding_backend()
        self.coarse_k = coarse_k
        self.top_n = top_n
        self._chunks: list[Chunk] | None = None
        self._vecs: list[list[float]] | None = None

    @property
    def chunks(self) -> list[Chunk]:
        if self._chunks is None:
            self._chunks = [c for doc in load_json_dir(self.corpus_dir) for c in chunk_document(doc)]
            # 兼容 wiki 编译产物（Markdown），作为增强语料一起索引
            wiki_dir = self.corpus_dir / "wiki"
            if wiki_dir.is_dir():
                from .chunking import load_markdown
                for path in wiki_dir.rglob("*.md"):
                    for doc in load_markdown(path, source_id=f"wiki:{path.stem}"):
                        self._chunks.extend(chunk_document(doc, kind="wiki"))
        return self._chunks

    @property
    def vectors(self) -> list[list[float]]:
        if self._vecs is None:
            self._vecs = self.store.load(self.chunks)
        return self._vecs

    def index(self) -> int:
        """显式重建索引；返回切片数。"""
        self._chunks = None
        self._vecs = None
        count = self.store.rebuild(self.chunks, self.backend)
        self._vecs = self.store.load(self.chunks)
        return count

    def invoke(self, question: str, *, min_score: float = 0.0) -> InvocationResult:
        """执行完整召回链路；任何失败都返回空结果，不编造证据。"""
        try:
            if not self.vectors:
                return InvocationResult(question=question)
            qvec = embed_query(question, self.backend)
            coarse = hybrid_search(
                question,
                self.chunks,
                query_vec=qvec,
                chunk_vecs=self.vectors,
                top_k=self.coarse_k,
            )
            ranked = rerank(question, coarse, top_n=self.top_n)
            return InvocationResult(question=question, hits=ranked)
        except Exception:
            return InvocationResult(question=question)

    def evidence(self, question: str, *, min_score: float = 0.0) -> list[dict]:
        return self.invoke(question).evidence(min_score=min_score)

    def close(self) -> None:
        """释放 Chroma 文件句柄（Windows 下临时目录清理必需）。"""
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
