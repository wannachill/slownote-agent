"""独立 RAG 子系统：切片 → 向量化 → 混合粗排 → 精排 → 知识召唤。

设计原则（面试可讲）：
1. 每个阶段可独立替换：embedding/rerank 都有可插拔后端，轻量后端零依赖开箱即跑。
2. 全过程可追溯：每个 chunk 带 source_id / locator / heading，答案必须回扣出处。
3. 不把「生成」塞进检索层：本模块只负责召回与排序，是否作答由上层 agent 决定。
4. 来源分层而不做生成：raw（不可变 JSON 原文）与 wiki（已有 Markdown 导入）两种 kind，
   都走同一套切片与检索；本模块不编译、不生成知识页。

业务锚点：育儿指南问答必须基于真实来源，模型凭记忆答育儿知识会过时或编造，
这是不可接受的错误；因此检索为空时返回空证据，由上层拒答。
"""

from .types import Chunk, RetrievalHit
from .chunking import chunk_document, chunk_text
from .embedding import embed_query, embed_chunks, EmbeddingBackend, get_embedding_backend
from .retrieval import hybrid_search
from .rerank import rerank, get_reranker
from .invoke import KnowledgeInvoker, InvocationResult
from .store import RAGStore

__all__ = [
    "Chunk", "RetrievalHit", "chunk_document", "chunk_text",
    "embed_query", "embed_chunks", "EmbeddingBackend", "get_embedding_backend",
    "hybrid_search", "rerank", "get_reranker",
    "KnowledgeInvoker", "InvocationResult", "RAGStore",
]
