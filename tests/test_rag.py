"""离线回归：能召回、能拒答、出处正确，且索引失败不会冒充无证据。"""

import logging
import tempfile
from types import SimpleNamespace
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from rag import (
    KnowledgeInvoker, RAGStore, chunk_document, chunk_text,
    get_embedding_backend, get_reranker, hybrid_search,
)
from rag.embedding import HashEmbedding, embed_chunks
from rag.retrieval import BM25Index, tokenize

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace


class RagTests(unittest.TestCase):
    corpus = Path(__file__).resolve().parent.parent / "data" / "guides"

    def setUp(self) -> None:
        self.backend = HashEmbedding()
        # 这里仍然由实例属性持有：`TempNamespace` 没有 __del__，即使被 GC 也不会提前
        # 删掉正在用的 Chroma 段；显式持有只是让 addCleanup 的对象活得比测试体久。
        self._tmpdir = temp_namespace('rag-', root=Path(tempfile.gettempdir()))
        self.addCleanup(self._tmpdir.cleanup)
        self.chroma_dir = Path(self._tmpdir.name) / "chroma"

    def invoker(self, **options) -> KnowledgeInvoker:
        return self.enterContext(KnowledgeInvoker(corpus_dir=self.corpus, chroma_dir=self.chroma_dir, **options))

    def test_chunking_caps_long_sentences_and_keeps_overlap_metadata_and_ids(self) -> None:
        text = "先切这一句。" * 5 + "宝宝六个月开始添加辅食" * 45 + "。最后一句也需要被完整保留。"
        args = dict(source_id="s1", title="指南", heading="辅食", keywords=("什么时候加辅食",), max_chars=50)
        chunks = chunk_text(text, **args)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(12 <= len(c.text) <= 50 for c in chunks))
        self.assertTrue(all(a.text[-16:] == b.text[:16] for a, b in zip(chunks, chunks[1:])))
        self.assertTrue(chunks[-1].text.endswith("最后一句也需要被完整保留。"))
        self.assertTrue(all(c.source_id == "s1" and c.locator == "指南 · 辅食" and c.kind == "raw" for c in chunks))
        self.assertEqual(chunks[0].keywords, ("什么时候加辅食",))
        self.assertEqual(chunks, chunk_text(text, **args))
        section = {"heading": "辅食", "summary": text}
        repeated = chunk_document({"id": "s1", "title": "指南", "sections": [section, section]})
        self.assertEqual(len(repeated), len({c.chunk_id for c in repeated}))

    def chunks(self):
        return [chunk_text("六个月开始添加辅食米粉。", source_id="a", title="辅食", heading="时间")[0],
                chunk_text("奶瓶喂养保持半直立姿势。", source_id="b", title="奶瓶", heading="姿势")[0]]

    def test_hybrid_rrf_preserves_both_signals(self) -> None:
        chunks = self.chunks()
        scores = BM25Index(chunks).scores("添加辅食")
        self.assertGreater(scores[0], scores[1])
        hits = hybrid_search("添加辅食", chunks, query_vec=[1, 0], chunk_vecs=[[0, 1], [1, 0]], top_k=2)
        self.assertEqual(len(hits), 2)
        by_source = {h.chunk.source_id: h for h in hits}
        self.assertGreater(by_source["a"].bm25_score, 0)
        self.assertEqual(by_source["b"].vector_score, 1)
        self.assertTrue(all(h.rrf_score > 0 for h in hits))

    def test_full_pipeline_cites_expected_section_and_refuses_weak_matches(self) -> None:
        inv = self.invoker(top_n=4)  # 防止只靠 top_n=1 掩盖弱相关切片。
        self.assertEqual(inv.index(), 4)
        matrix = [
            ("什么时候添加辅食", "nhs-first-foods", "When to start introducing solid foods", "六个月"),
            ("宝宝什么时候添加辅食", "nhs-first-foods", "When to start introducing solid foods", "六个月"),
            ("怎么看宝宝准备好辅食了", "nhs-first-foods", "Signs your baby is ready for solid foods", "准备信号"),
            ("奶瓶喂养用什么姿势", "nhs-bottle", "How to bottle feed your baby", "半直立"),
            ("喝剩的奶还能再喂吗", "nhs-bottle", "Throw away unused milk", "倒掉"),
        ]
        by_id = {c.chunk_id: c for c in inv.chunks}
        for query, source, heading, excerpt in matrix:
            with self.subTest(query=query):
                result = inv.invoke(query)
                self.assertEqual(result.status, "grounded")
                self.assertTrue(result.has_evidence)
                item, = result.evidence()
                self.assertEqual(item["source_id"], source)
                self.assertTrue(item["locator"].endswith(heading))
                self.assertIn(excerpt, item["excerpt"])
                self.assertEqual(by_id[item["chunk_id"]].text, item["excerpt"])
                self.assertTrue(item["url"].startswith("https://www.nhs.uk/"))
        for query in ("火星上有水吗", "今天天气怎么样", "辅食", "奶瓶怎么消毒", "辅食过敏了怎么办",
                      "宝宝什么时候能吃蜂蜜", "辅食什么时候加盐", "什么时候添加辅食以及如何退烧"):
            with self.subTest(query=query):
                result = inv.invoke(query)
                self.assertEqual(result.status, "no_evidence")
                self.assertFalse(result.has_evidence)
                self.assertEqual(result.evidence(), [])

    def test_absolute_threshold_is_configurable_not_candidate_normalization(self) -> None:
        query = "宝宝什么时候添加辅食"
        inv = self.invoker(reranker=get_reranker(min_score=1.0))
        inv.index()
        self.assertEqual(inv.invoke(query).status, "no_evidence")  # Best of one 也不自动成为证据。
        self.assertEqual(inv.invoke("什么时候添加辅食").status, "grounded")
        with self.assertRaises(ValueError):
            get_reranker(min_score=float("nan"))

    def test_index_is_id_aligned_and_isolated_by_metadata_content_and_backend(self) -> None:
        store = RAGStore(self.chroma_dir)
        self.addCleanup(store.close)
        chunks = self.chunks()
        stage = "rebuild_original"
        try:
            self.assertEqual(store.rebuild(chunks, self.backend), 2)
            stage = "read_original"
            vecs = store.load(chunks, self.backend)
            stage = "check_original_vectors"
            expected = embed_chunks(chunks, self.backend)
            for vector, source in zip(vecs, expected):
                self.assertAlmostEqual(sum(a * b for a, b in zip(vector, source)), 1, places=5)
            stage = "read_reversed_ids"
            self.assertEqual(store.load(chunks[::-1], self.backend), vecs[::-1])
            for field, value in (("url", "https://example.test/new"), ("text", "更新后的指南文字不应沿用旧向量。")):
                stage = f"rebuild_{field}_variant"
                changed = [replace(chunks[0], **{field: value}), chunks[1]]
                store.rebuild(changed, self.backend)
                self.assertNotEqual(store._version(changed, self.backend), store._version(chunks, self.backend))
            stage = "rebuild_other_backend"
            other = Mock(index_key="other:model:v2")
            other.embed.return_value = [[1, 0], [0, 1]]
            store.rebuild(chunks, other)
            stage = "read_other_backend"
            self.assertEqual(store.load(chunks, other), [[1, 0], [0, 1]])
            stage = "read_original_after_variants"
            self.assertEqual(store.load(chunks, self.backend), vecs)
            stage = "reuse_original"
            with patch.object(self.backend, "embed", side_effect=AssertionError("must reuse ready version")):
                self.assertEqual(store.rebuild(chunks, self.backend), 2)
        except Exception as error:
            # 保留原异常与断言，在测试输出里标明首次失败的索引阶段。
            error.add_note(f"Chroma index stage: {stage}")
            raise

    def test_index_rejects_duplicate_missing_foreign_or_invalid_vectors(self) -> None:
        ids = ["first", "second"]
        collection = Mock()
        collection.count.return_value = 2
        collection.get.return_value = {"ids": ids[::-1], "embeddings": [[0, 1], [1, 0]]}
        self.assertEqual(RAGStore._read_vectors(collection, ids, dimension=2), [[1, 0], [0, 1]])
        for returned_ids, vecs in ((["first"], [[1, 0]]), (["first", "first"], [[1, 0]] * 2),
                                   (["first", "third"], [[1, 0]] * 2), (ids, [[1, 0]]),
                                   (ids, [[1], [0, 1]]), (ids, [[float("nan"), 1]] * 2), (ids, [[1], [1]])):
            with self.subTest(returned_ids=returned_ids, vectors=vecs):
                collection.get.return_value = {"ids": returned_ids, "embeddings": vecs}
                with self.assertRaises(ValueError):
                    RAGStore._read_vectors(collection, ids, dimension=2)
        # 一次性 store 必须关闭，否则 Chroma client 持有已删除临时目录的段缓存，
        # 会偶发污染后续测试的 hnsw 段读取。
        orphan = RAGStore(self.chroma_dir)
        try:
            with self.assertRaises(ValueError):
                orphan.rebuild([self.chunks()[0]] * 2, self.backend)
        finally:
            orphan.close()

    def test_half_built_version_is_unavailable_until_successful_retry(self) -> None:
        store = RAGStore(self.chroma_dir)
        self.addCleanup(store.close)
        chunks = self.chunks()
        store.rebuild(chunks, self.backend)
        changed = chunks[:1]
        with patch.object(store, "_read_vectors", side_effect=RuntimeError("before publish")):
            with self.assertRaises(RuntimeError):
                store.rebuild(changed, self.backend)
        with self.assertRaisesRegex(ValueError, "not ready"):
            store.load(changed, self.backend)
        self.assertEqual(len(store.load(chunks, self.backend)), 2)
        store.rebuild(changed, self.backend)
        self.assertEqual(len(store.load(changed, self.backend)), 1)

    def test_missing_index_and_retrieval_errors_are_sanitized(self) -> None:
        inv = self.invoker()
        with self.assertLogs("rag.invoke", level=logging.WARNING) as logs:
            self.assertEqual(inv.invoke("private-query").status, "unavailable")
        self.assertEqual(logs.output, ["WARNING:rag.invoke:rag.retrieval_unavailable stage=load_index"])
        inv.index()
        for component in ("hybrid_search", "rerank"):
            with self.subTest(stage=component), patch(f"rag.invoke.{component}", side_effect=ValueError("sensitive 120")):
                with self.assertLogs("rag.invoke", level=logging.WARNING) as logs:
                    self.assertEqual(inv.invoke("private-query").status, "unavailable")
                self.assertEqual(logs.output, [f"WARNING:rag.invoke:rag.retrieval_unavailable stage={component}"])
        with patch.object(inv.backend, "embed", return_value=[[1.0, 0.0]]):
            with self.assertLogs("rag.invoke", level=logging.WARNING):
                self.assertEqual(inv.invoke("辅食").status, "unavailable")

    def test_defaults_do_not_load_optional_models_and_local_weights_are_required(self) -> None:
        self.assertEqual(get_embedding_backend().name, "hash-512")
        self.assertEqual(get_reranker().name, "lexical-coverage")
        with self.assertRaises(ValueError):
            get_embedding_backend("bge", model_path=self.chroma_dir, revision="x")
        with self.assertRaises(ValueError):
            get_reranker("cross", model_path=self.chroma_dir)  # 没有显式校准阈值

    def test_cross_encoder_rejects_invalid_threshold_with_weight_files_present(self) -> None:
        local = self.chroma_dir.parent / 'fake-cross'
        local.mkdir()
        (local / 'config.json').write_text('{}', encoding='utf-8')
        (local / 'model.safetensors').touch()
        for score in (0.0, -0.01, float('nan'), 1.01):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, 'cross-encoder threshold'):
                get_reranker('cross', model_path=local, min_score=score)

    def test_bge_index_key_uses_snapshot_hidden_size_not_hash_dimension(self) -> None:
        local = self.chroma_dir.parent / 'fake-bge'
        local.mkdir()
        (local / 'config.json').write_text('{"hidden_size": 1024}', encoding='utf-8')
        (local / 'model.safetensors').touch()
        modules = {'torch': SimpleNamespace(), 'transformers': SimpleNamespace(AutoModel=Mock(), AutoTokenizer=Mock())}
        with patch.dict('sys.modules', modules):
            model = get_embedding_backend('bge', model_path=local, revision='fixture')
        self.assertTrue(model.index_key.startswith('bge-m3:dense-cls-l2:1024:'))
        self.assertNotEqual(model.index_key, self.backend.index_key)
        self.assertTrue(modules['transformers'].AutoModel.from_pretrained.call_args.kwargs['local_files_only'])

    def test_no_bigrams_across_boundaries_or_stopwords(self) -> None:
        self.assertNotIn("2:奶瓶", tokenize("奶。瓶"))
        self.assertNotIn("1:怎", tokenize("今天天气怎么样"))


if __name__ == "__main__":
    unittest.main()
