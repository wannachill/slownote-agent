"""极小、可审计的本地向量库：按指南小节切片，不依赖远程 embedding。"""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, Sequence

import chromadb
from chromadb.config import Settings

from src.graph.state import Evidence

_DIM = 512
_COLLECTION = "guides_v1"


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class LocalHashEmbedder:
    """中文字/双字片段哈希；适合这四个已知主题，不宣称通用语义检索。"""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            compact = "".join(re.findall(r"\w", unicodedata.normalize("NFKC", text).lower()))
            tokens = [f"1:{char}" for char in compact] + [f"2:{compact[i:i+2]}" for i in range(len(compact)-1)]
            vector = [0.0] * _DIM
            for token, count in Counter(tokens).items():
                index = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big") % _DIM
                vector[index] += (1.5 if token.startswith("2:") else 0.5) * math.sqrt(count)
            norm = math.sqrt(sum(n*n for n in vector)) or 1
            vectors.append([n/norm for n in vector])
        return vectors


@contextmanager
def _collection(path: Path):
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    try:
        yield client.get_or_create_collection(_COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
    finally:
        client.close()


def index_guides(source_dir: Path, chroma_dir: Path, *, embedder: Embedder) -> int:
    """小节切块；查询同义句单独向量化。同小节命中只引用一次。"""
    with _collection(chroma_dir) as collection:
        records = {}
        for path in sorted(source_dir.glob("*.json")):
            for guide in json.loads(path.read_text(encoding="utf-8")):
                for section_index, section in enumerate(guide["sections"]):
                    source_id = f"{guide['id']}-{section_index+1}"
                    for n, phrase in enumerate(section["queries"]):
                        key = f"{source_id}-{n}"
                        records[key] = (phrase, section["summary"], {"source_id": source_id, "title": guide["title"],
                                                                   "locator": section["heading"], "url": guide["url"]})
        if records:
            collection.upsert(ids=list(records), embeddings=embedder.embed([v[0] for v in records.values()]),
                              documents=[v[1] for v in records.values()], metadatas=[v[2] for v in records.values()])
        stale = set(collection.get(include=[])["ids"]) - records.keys()
        if stale:
            collection.delete(ids=sorted(stale))
        return len({v[2]["source_id"] for v in records.values()})


def retrieve(question: str, *, chroma_dir: Path, embedder: Embedder, limit: int = 3) -> list[Evidence]:
    """固定小语料采取保守阈值，不够接近就返回空。"""
    if limit < 1 or not question.strip():
        return []
    with _collection(chroma_dir) as collection:
        count = collection.count()
        if not count:
            return []
        result = collection.query(query_embeddings=embedder.embed([question]), n_results=min(count, 8),
                                  include=["distances", "documents", "metadatas"])
        found = {}
        for distance, text, meta in zip(result["distances"][0], result["documents"][0], result["metadatas"][0]):
            if distance <= 0.36:
                found.setdefault(meta["source_id"], {**meta, "excerpt": text})
        return list(found.values())[:limit]


class LocalGuides:
    def __init__(self, path: Path, sources: Path) -> None:
        self.path, self.sources, self.embedder = path, sources, LocalHashEmbedder()
        self._ready = False

    def search(self, question: str) -> list[Evidence]:
        if not self._ready:
            index_guides(self.sources, self.path, embedder=self.embedder)
            self._ready = True
        return retrieve(question, chroma_dir=self.path, embedder=self.embedder)
