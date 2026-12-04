"""Chroma 本地持久化。小样本召回在 Python 扫描已持久化的向量，不走 ANN。

业务锚点：语料或向量后端更新时，不能把新指南说明配上旧向量，或读到只写一半的索引。
"""

import errno
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep
from typing import BinaryIO, Sequence

from .embedding import EmbeddingBackend, embed_chunks, validate_vectors
from .types import Chunk


class ChromaInitLockTimeout(TimeoutError):
    """等待同目录的 Chroma 初始化锁超时，可在下一轮重试。"""


def is_chroma_sharing_error(error: BaseException) -> bool:
    # Windows 的共享冲突有两种表现：ERROR_SHARING_VIOLATION(32) 或 EACCES(13)。
    return isinstance(error, OSError) and (error.errno == errno.EACCES or getattr(error, "winerror", None) == 32)


def _open_init_lock(path: Path) -> BinaryIO:
    # 两个进程同时创建同一个尚不存在的锁文件时，open 会短暂报共享冲突；退避重试到约 2 秒。
    deadline = monotonic() + 2.0
    delay = 0.05
    while True:
        try:
            return path.open("a+b")
        except OSError as error:
            if not is_chroma_sharing_error(error):
                raise
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ChromaInitLockTimeout("Chroma initialization lock file open timed out") from error
            sleep(min(delay, remaining))
            delay = min(delay * 2, 0.2)


class RAGStore:
    def __init__(self, chroma_dir: Path) -> None:
        self.chroma_dir = Path(chroma_dir)
        self._client = None

    def _get_client(self):
        import chromadb
        from chromadb.config import Settings

        if self._client is None:
            index_dir = self.chroma_dir.resolve()
            index_dir.mkdir(parents=True, exist_ok=True)
            # PersistentClient 首开会迁移 SQLite。同一目录的 CLI 和页面必须串行打开。
            # 关闭文件句柄即释放锁。保留锁文件，避免等待者和后来者锁到不同的文件。
            with _open_init_lock(index_dir / ".init.lock") as lock:
                if os.name == "nt":
                    import msvcrt

                    lock.seek(0)
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                    except OSError as error:
                        if error.errno != errno.EDEADLK:
                            raise
                        # Windows LK_LOCK 重试耗尽时报 EDEADLK。
                        raise ChromaInitLockTimeout("Chroma initialization lock timed out") from error
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                if self._client is None:
                    self._client = chromadb.PersistentClient(
                        path=str(self.chroma_dir), settings=Settings(anonymized_telemetry=False),
                    )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            client.close()

    @staticmethod
    def corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
        raw = json.dumps([asdict(c) for c in sorted(chunks, key=lambda c: c.chunk_id)],
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _version(self, chunks: Sequence[Chunk], backend: EmbeddingBackend) -> tuple[str, str]:
        # v2 同时版本化索引布局和 embed_chunks 文本模板。
        full = hashlib.sha256(f"v2:{backend.index_key}:{self.corpus_fingerprint(chunks)}".encode()).hexdigest()
        return f"baby_guides_v2_{full[:40]}", full

    @staticmethod
    def _ids(chunks: Sequence[Chunk]) -> list[str]:
        ids = [c.chunk_id for c in chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate input chunk ID")
        return ids

    @staticmethod
    def _read_vectors(collection, ids: list[str], *, dimension: int) -> list[list[float]]:
        if collection.count() != len(ids):
            raise ValueError("index chunk count does not match")
        got = collection.get(ids=ids, include=["embeddings"])
        returned_ids, embeddings = got["ids"], got["embeddings"]
        if (len(returned_ids) != len(ids) or set(returned_ids) != set(ids) or embeddings is None):
            raise ValueError("index chunk IDs do not match")
        vecs = validate_vectors(embeddings, len(ids))
        if not dimension or len(vecs[0]) != dimension:
            raise ValueError("index embedding dimension does not match")
        by_id = dict(zip(returned_ids, vecs, strict=True))
        return [by_id[cid] for cid in ids]  # Chroma 不保证按传入的 ID 顺序返回。

    def rebuild(self, chunks: Sequence[Chunk], backend: EmbeddingBackend) -> int:
        """确保此版本就绪；完整版本可重用，失败版本没有 ready 标记。"""
        if not chunks:
            return 0
        ids = self._ids(chunks)
        name, version = self._version(chunks, backend)
        collection = self._get_client().get_or_create_collection(name, embedding_function=None)
        metadata = collection.metadata or {}
        if metadata.get("ready") is True:
            if metadata.get("version") != version:
                raise ValueError("index version mismatch")
            return len(ids)  # index() 随后 load() 会复查 ID 和向量完整性。
        vectors = validate_vectors(embed_chunks(chunks, backend), len(ids))
        collection.upsert(ids=ids, embeddings=vectors, documents=[c.text for c in chunks],
                          metadatas=[{"source_id": c.source_id, "locator": c.locator} for c in chunks])
        self._read_vectors(collection, ids, dimension=len(vectors[0]))
        collection.modify(metadata={"version": version, "dimension": len(vectors[0]), "ready": True})
        return len(ids)

    def load(self, chunks: Sequence[Chunk], backend: EmbeddingBackend) -> list[list[float]]:
        """只加载期望版本；不存在、写入中或维度错误时失败，而非回退到旧语料。"""
        if not chunks:
            return []
        ids = self._ids(chunks)
        name, version = self._version(chunks, backend)
        collection = self._get_client().get_collection(name, embedding_function=None)
        metadata = collection.metadata or {}
        dimension = metadata.get("dimension")
        if metadata.get("ready") is not True or metadata.get("version") != version or type(dimension) is not int:
            raise ValueError("index version is not ready")
        return self._read_vectors(collection, ids, dimension=dimension)
