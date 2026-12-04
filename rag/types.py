"""RAG 内部数据契约：与 src.graph.state.Evidence 解耦，边界处再转换。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """一个可检索的最小知识单元。

    source_id 标识原始文档；locator 定位到章节标题，使答案可回溯。
    kind 区分 raw（直接导入的语料）与 wiki（已有 Markdown 导入），用于展示来源类型。
    """

    chunk_id: str
    source_id: str
    title: str
    heading: str
    text: str
    url: str = ""
    kind: str = "raw"          # raw | wiki
    section_index: int = 0     # 文档内章节序号，用于生成可读、位置稳定的引用标识
    keywords: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def locator(self) -> str:
        return f"{self.title} · {self.heading}" if self.heading else self.title

    @property
    def citation(self) -> str:
        """人类可读的出处标识：文档 ID + 章节序号（从 1 起）。

        与 chunk_id 的分工：chunk_id 是内容哈希，改一个字就变，适合做索引身份；
        citation 依赖位置，适合对外展示与回归断言。两者都不含用户数据。
        """
        return f"{self.source_id}-{self.section_index + 1}"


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
