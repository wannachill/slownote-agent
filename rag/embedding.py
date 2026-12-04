"""可插拔向量化：默认字符哈希，可显式选本地 BGE-M3。

业务锚点：面试官离线也能跑指南召回。哈希只近似字面，不声称理解语义。
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Protocol, Sequence

from .types import Chunk

DIM = 512


class EmbeddingBackend(Protocol):
    name: str
    index_key: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashEmbedding:
    """零依赖后端：字符与双字哈希 + L2 归一化。"""

    name = "hash-512"
    index_key = "hash-512:blake2s-char-bigram:v1"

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


def local_model_path(model_path: Path | None) -> Path:
    """不接受模型仓库 ID，也不因安装了可选库就加载权重。"""
    if model_path is None:
        raise ValueError("必须显式指定已有的本地模型目录。")
    path = Path(model_path).resolve()
    if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
        raise ValueError("本地模型目录缺少 config.json 或 safetensors 权重。")
    return path


class BgeEmbedding:
    """可选 BGE-M3 稠密向量（CLS + L2），不等同于 M3 的稀疏/多向量分支。"""

    name = "bge-m3"

    def __init__(self, model_path: Path | None, *, revision: str) -> None:
        path = local_model_path(model_path)
        if not revision.strip():
            raise ValueError("BGE-M3 需要本地快照版本；更换权重或 tokenizer 时必须变更版本。")
        # 快照目录与调用者指定的不可变版本共同标识向量空间；不将模型路径写入索引。
        snapshot = hashlib.sha256(f"{path}\0{revision}".encode("utf-8")).hexdigest()
        import json
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        hidden_size = config.get('hidden_size')
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError('BGE-M3 config.json requires a positive hidden_size')
        self.index_key = f"bge-m3:dense-cls-l2:{hidden_size}:v1:{snapshot}"
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        options = {"local_files_only": True, "trust_remote_code": False}
        self._tokenizer = AutoTokenizer.from_pretrained(str(path), **options)
        self._model = AutoModel.from_pretrained(str(path), use_safetensors=True, **options).eval()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with self._torch.inference_mode():
            for i in range(0, len(texts), 16):
                inputs = self._tokenizer(list(texts[i:i + 16]), padding=True, truncation=True,
                                         max_length=512, return_tensors="pt")
                cls = self._model(**inputs).last_hidden_state[:, 0]
                vectors.extend(self._torch.nn.functional.normalize(cls, p=2, dim=1).tolist())
        return vectors


def get_embedding_backend(prefer: str = "hash", *, model_path: Path | None = None,
                          revision: str = "") -> EmbeddingBackend:
    if prefer == "hash":
        return HashEmbedding()
    if prefer == "bge":
        return BgeEmbedding(model_path, revision=revision)
    raise ValueError("embedding backend must be hash | bge")


def embed_chunks(chunks: Sequence[Chunk], backend: EmbeddingBackend | None = None) -> list[list[float]]:
    backend = backend or get_embedding_backend()
    texts = [f"{c.title} {c.heading} {' '.join(c.keywords)} {c.text}" for c in chunks]
    return backend.embed(texts)


def embed_query(query: str, backend: EmbeddingBackend | None = None) -> list[float]:
    backend = backend or get_embedding_backend()
    return validate_vectors(backend.embed([query]), 1)[0]


def validate_vectors(vectors: Sequence[Sequence[float]], count: int) -> list[list[float]]:
    """拒绝空向量、断批、混合维度或非有限值，不能给错误向量空间计算余弦。"""
    if len(vectors) != count:
        raise ValueError("unexpected embedding count")
    result = [list(map(float, vector)) for vector in vectors]
    if result:
        dim = len(result[0])
        if not dim or any(len(v) != dim or not all(map(math.isfinite, v)) for v in result):
            raise ValueError("invalid embedding dimensions or values")
    return result


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embedding dimensions do not match")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0
