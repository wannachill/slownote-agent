"""阶段 3：可审计的切片、离线向量化和本地 Chroma 检索。"""

from pathlib import Path
from typing import Protocol, Sequence

from src.graph.state import Evidence


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """对语料和查询使用同一版本的本地模型，不发送宝宝记录。"""
        ...


def index_guides(source_dir: Path, chroma_dir: Path, *, embedder: Embedder) -> int:
    """只索引审核过的指南；切片保留来源与章节，返回入库片段数。"""
    raise NotImplementedError("文档切片与索引在阶段 3 实现")


def retrieve(question: str, *, chroma_dir: Path, embedder: Embedder, limit: int = 3) -> list[Evidence]:
    """应用相关性过滤；无可靠命中返回空，由图路由到拒答。"""
    raise NotImplementedError("指南检索在阶段 3 实现")
