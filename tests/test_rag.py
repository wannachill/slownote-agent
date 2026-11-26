"""RAG 全链路测试：切片 → 向量 → 混合粗排 → 精排 → 知识召唤/拒答。"""

import tempfile
import unittest
from pathlib import Path

from rag import (
    KnowledgeInvoker,
    chunk_document,
    chunk_text,
    embed_query,
    get_embedding_backend,
    get_reranker,
    hybrid_search,
    rerank,
)
from rag.embedding import HashEmbedding, cosine
from rag.retrieval import BM25Index, tokenize


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parent.parent
        cls.backend = HashEmbedding()

    def test_chunking_keeps_metadata_and_overlap(self) -> None:
        long_text = "宝宝六个月开始添加辅食。先从少量米粉开始观察反应。" * 20
        chunks = chunk_text(long_text, source_id="s1", title="指南", heading="辅食", keywords=("什么时候加辅食",))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.source_id == "s1" and c.heading == "辅食" for c in chunks))
        self.assertTrue(all(c.kind == "raw" for c in chunks))
        self.assertIn("什么时候加辅食", chunks[0].keywords)

    def test_bm25_exact_keyword_beats_irrelevant(self) -> None:
        a = chunk_text("六个月开始添加辅食米粉", source_id="a", title="辅食", heading="时间")
        b = chunk_text("奶瓶喂养保持半直立姿势", source_id="b", title="奶瓶", heading="姿势")
        index = BM25Index(a + b)
        scores = index.scores("添加辅食")
        self.assertGreater(scores[0], scores[1])

    def test_hybrid_rrf_fuses_both_signals(self) -> None:
        docs = [
            chunk_text("什么时候添加辅食？六个月开始", source_id="a", title="辅食", heading="时间", keywords=("什么时候添加辅食",))[0],
            chunk_text("奶瓶喂养姿势半直立", source_id="b", title="奶瓶", heading="姿势")[0],
        ]
        chunks = [d for group in docs for d in ([group] if isinstance(group, object) else group)]
        vecs = self.backend.embed(["什么时候添加辅食", "奶瓶喂养姿势"])
        hits = hybrid_search("什么时候添加辅食", chunks, query_vec=embed_query("什么时候添加辅食", self.backend),
                             chunk_vecs=vecs, top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertTrue(any(h.bm25_score > 0 or h.vector_score > 0 for h in hits))

    def test_reranker_filters_irrelevant(self) -> None:
        relevant = chunk_text("什么时候添加辅食？NHS 建议约六个月", source_id="a", title="辅食",
                              heading="时间", keywords=("什么时候添加辅食",))[0]
        irrelevant = chunk_text("奶瓶喂养姿势半直立", source_id="b", title="奶瓶", heading="姿势")[0]
        vecs = self.backend.embed(["什么时候加辅食", "奶瓶姿势"])
        coarse = hybrid_search("什么时候添加辅食", [relevant, irrelevant],
                               query_vec=embed_query("什么时候添加辅食", self.backend),
                               chunk_vecs=vecs, top_k=2)
        ranked = rerank("什么时候添加辅食", coarse, reranker=get_reranker("lexical"), top_n=2)
        self.assertGreaterEqual(len(ranked), 1)
        self.assertEqual(ranked[0].chunk.source_id, "a")

    def test_full_pipeline_recall_and_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KnowledgeInvoker(corpus_dir=self.root / "data" / "guides",
                                  chroma_dir=Path(tmp) / "chroma") as inv:
                count = inv.index()
                self.assertGreater(count, 0)
                hit = inv.invoke("什么时候添加辅食")
                self.assertTrue(hit.has_evidence)
                self.assertIn("六个月", hit.evidence()[0]["excerpt"])
                self.assertEqual(inv.invoke("火星上有水吗").hits, [])
                self.assertEqual(inv.invoke("今天天气怎么样").hits, [])

    def test_stopwords_prevent_false_hits(self) -> None:
        tokens = tokenize("今天天气怎么样")
        self.assertFalse(any(t == "1:怎" for t in tokens))
        self.assertFalse(any("怎么" in t for t in tokens))


if __name__ == "__main__":
    unittest.main()
