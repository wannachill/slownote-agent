"""可插拔向量化后端：默认哈希向量零依赖，可选 BGE-M3 升级。

业务锚点：作品集必须在面试官机器上 clone 后就能跑，不能因缺 torch/模型权重打不开；
因此默认后端用字符+n-gram 哈希（对比旧版只查四个固定主题，这里支持任意新增语料），
检测到 BAAI/bge-m3 与 flagembedding 时自动切换为真正的语义向量。
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from typing import Protocol, Sequence

DIM = 512
BGE_MODEL = "BAAI/bge-m3"


class EmbeddingBackend(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashEmbedding:
    """零依赖后端：字符与双字哈希 + L2 归一化。

    对中文短句有效，但不宣称通用语义能力；面试时如实说明边界，
    并演示切换到 BGE-M3 后召回质量的变化。
    """

    name = "hash-512"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            compact = "".join(re.findall(r"\w", unicodedata.normalize("NFKC", text).lower()))
            tokens = [f"1:{c}" for c in compact] + [f"2:{compact[i:i+2]}" for i in range(len(compact) - 1)]
            vec = [0.0] * DIM
            for token, count in Counter(tokens).items():
                idx = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big") % DIM
                vec[idx] += (1.5 if token.startswith("2:") else 0.5) * math.sqrt(count)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class BgeEmbedding:
    """可选语义后端：BGE-M3，需 pip install FlagEmbedding 且已下载权重。"""

    name = f"bge-m3"

    def __init__(self, model_name: str = BGE_MODEL) -> None:
        from FlagEmbedding import BGEM3FlagModel  # type: ignore

        self._model = BGEM3FlagModel(model_name, use_fp16=False)
        self._dim = 1024

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = self._model.encode(list(texts), batch_size=16, max_length=512)["dense_vecs"]
        return [list(map(float, v)) for v in out]


def get_embedding_backend(prefer: str = "auto") -> EmbeddingBackend:
    """auto：能用 BGE 就用，否则回退哈希；显式 hash/bge 可强制。"""
    if prefer == "hash":
        return HashEmbedding()
    if prefer == "bge":
        return BgeEmbedding()
    if prefer != "auto":
        raise ValueError("embedding backend must be auto | hash | bge")
    try:
        import importlib.util
        if importlib.util.find_spec("FlagEmbedding") is not None:
            return BgeEmbedding()
    except Exception:
        pass
    return HashEmbedding()


def embed_chunks(chunks: Sequence, backend: EmbeddingBackend | None = None) -> list[list[float]]:
    backend = backend or get_embedding_backend()
    texts = [f"{c.title} {c.heading} {' '.join(c.keywords)} {c.text}" for c in chunks]
    return backend.embed(texts)


def embed_query(query: str, backend: EmbeddingBackend | None = None) -> list[float]:
    backend = backend or get_embedding_backend()
    return backend.embed([query])[0]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
