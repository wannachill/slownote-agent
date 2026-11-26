"""RAG 内部数据契约：与 src.graph.state.Evidence 解耦，边界处再转换。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """一个可检索的最小知识单元。

    source_id 标识原始文档；locator 定位到章节标题，使答案可回溯。
    kind 区分 raw（原文切片）与 wiki（编译沉淀），便于排序时给不同权重。
    """

    chunk_id: str
    source_id: str
    title: str
    heading: str
    text: str
    url: str = ""
    kind: str = "raw"          # raw | wiki
    keywords: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def locator(self) -> str:
        return f"{self.title} · {self.heading}" if self.heading else self.title


@dataclass(frozen=True)
class RetrievalHit:
    """一次检索命中：携带各阶段分数，便于面试展示粗排/精排如何叠加。"""

    chunk: Chunk
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0

    def summary(self) -> str:
        return (
            f"{self.chunk.locator} | RRF={self.rrf_score:.4f} "
            f"| rerank={self.rerank_score:.4f} | final={self.final_score:.4f}"
        )
