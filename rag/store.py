"""索引持久化：Chroma 向量库 + 切片的确定性重建。

业务锚点：语料是可版本化的资产，索引必须能从 raw 原文确定性重建，
而不是把向量库当成唯一真相；这样换 embedding 后端或升级切片策略时可无损重建。
"""

import hashlib
import json
from pathlib import Path
from typing import Sequence

from .chunking import Chunk
from .embedding import EmbeddingBackend, embed_chunks


class RAGStore:
    """本地 Chroma 索引；get_or_create + 全量重建，保证幂等。"""

    COLLECTION = "baby_guides_v1"

    def __init__(self, chroma_dir: Path) -> None:
        self.chroma_dir = Path(chroma_dir)
        self._client = None   # 复用客户端，避免每次调用泄漏文件句柄

    def _get_client(self):
        import chromadb
        from chromadb.config import Settings

        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=str(self.chroma_dir),
                settings=Settings(anonymized_telemetry=False),
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()   # type: ignore[attr-defined]
            except Exception:
                pass
            self._client = None

    @staticmethod
    def corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
        raw = "".join(c.chunk_id + c.text for c in sorted(chunks, key=lambda c: c.chunk_id))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def rebuild(self, chunks: Sequence[Chunk], backend: EmbeddingBackend) -> int:
        """全量重建索引；返回写入切片数。"""
        if not chunks:
            return 0
        vectors = embed_chunks(chunks, backend)
        collection = self._get_client().get_or_create_collection(
            self.COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        ids = [c.chunk_id for c in chunks]
        collection.delete(ids=ids)  # 幂等：先删再写，避免重复
        metas = [
            {
                "source_id": c.source_id,
                "title": c.title,
                "heading": c.heading,
                "url": c.url,
                "kind": c.kind,
                "keywords": json.dumps(list(c.keywords), ensure_ascii=False),
                "locator": c.locator,
            }
            for c in chunks
        ]
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=metas,
        )
        return len(chunks)

    def load(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        """按 chunk_id 顺序读取向量；若数量不匹配抛错提示重建。"""
        collection = self._get_client().get_or_create_collection(
            self.COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        if collection.count() == 0:
            return []
        ids = [c.chunk_id for c in chunks]
        got = collection.get(ids=ids, include=["embeddings"])
        embeddings = got.get("embeddings") if got else None
        if embeddings is None or len(embeddings) == 0:
            raise RuntimeError("索引与切片不匹配，请重建 RAG 索引。")
        order = {cid: i for i, cid in enumerate(got["ids"])}
        vecs: list[list[float] | None] = [None] * len(chunks)
        for cid, vec in zip(got["ids"], got["embeddings"]):
            if cid in order:
                vecs[order[cid]] = list(map(float, vec))
        if any(v is None for v in vecs):
            raise RuntimeError("索引缺少部分切片，请重建 RAG 索引。")
        return [v for v in vecs if v is not None]  # type: ignore[misc]
