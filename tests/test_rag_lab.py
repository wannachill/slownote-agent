"""RAG 控制台：检视接口、可解释明细与只读页面的证据边界。"""

import json
import os
import unittest
from dataclasses import asdict
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.rag_lab import configured_threshold, coverage_terms, lab_chroma_dir, sweep_points
from rag import KnowledgeInvoker
from rag.invoke import InspectionResult
from rag.rerank import DEFAULT_LEXICAL_THRESHOLD, LexicalReranker
from src.paths import ROOT, project_path


class RagInspectTests(unittest.TestCase):
    def setUp(self):
        # 固定隔离目录：Chroma 持有文件句柄时不做批量删除，运行产物留在 gitignore 内。
        self.chroma = ROOT / "data" / "runtime" / "rag-lab-tests" / "chroma"
        self.chroma.mkdir(parents=True, exist_ok=True)

    def invoker(self, threshold=DEFAULT_LEXICAL_THRESHOLD):
        stack = self.enterContext(__import__('contextlib').ExitStack())
        invoker = stack.enter_context(KnowledgeInvoker(
            corpus_dir=project_path("data/guides"), chroma_dir=self.chroma,
            reranker=LexicalReranker(threshold)))
        invoker.index()
        return invoker

    def test_inspect_exposes_stages_and_admission(self):
        result = self.invoker().inspect("什么时候添加辅食？")
        self.assertIsInstance(result, InspectionResult)
        self.assertEqual(result.status, "grounded")
        self.assertTrue(result.candidates)
        self.assertEqual(result.embedding_backend, "hash-512")
        self.assertEqual(result.reranker, "lexical-coverage")
        self.assertEqual(result.threshold, DEFAULT_LEXICAL_THRESHOLD)
        self.assertTrue(result.corpus_fingerprint)
        admitted = [c for c in result.candidates if c.accepted]
        self.assertTrue(admitted)
        for candidate in admitted:
            self.assertGreaterEqual(candidate.rerank_score, result.threshold)
            self.assertIsNotNone(candidate.final_score)
            self.assertTrue(candidate.source_id)
            self.assertTrue(candidate.locator)

    def test_no_evidence_keeps_rejected_candidates_for_explanation(self):
        result = self.invoker().inspect("火星上有水吗")
        self.assertEqual(result.status, "no_evidence")
        self.assertTrue(result.candidates)
        self.assertFalse(any(c.accepted for c in result.candidates))
        self.assertTrue(all(c.final_score is None for c in result.candidates))

    def test_empty_and_unavailable_are_distinct(self):
        invoker = self.invoker()
        self.assertEqual(invoker.inspect("").status, "no_evidence")
        with patch("rag.invoke.hybrid_search", side_effect=RuntimeError("private query payload")):
            failed = invoker.inspect("什么时候添加辅食？")
        self.assertEqual(failed.status, "unavailable")
        self.assertNotIn("private query payload", json.dumps(asdict(failed), ensure_ascii=False))

    def test_threshold_controls_admission_without_changing_corpus(self):
        question = "宝宝多大能吃固体食物"
        strict = self.invoker(0.68).inspect(question)
        loose = self.invoker(0.01).inspect(question)
        self.assertEqual(strict.status, "no_evidence")
        self.assertEqual(loose.status, "grounded")
        self.assertEqual(strict.corpus_fingerprint, loose.corpus_fingerprint)

    def test_question_text_is_not_stored_in_result(self):
        question = "什么时候添加辅食？"
        result = self.invoker().inspect(question)
        self.assertNotIn(question, json.dumps(asdict(result), ensure_ascii=False))


class CoverageExplanationTests(unittest.TestCase):
    """页面上的逐词分解必须与真实精排同源，否则解释会漂移成编造。"""

    def setUp(self):
        chroma = ROOT / "data" / "runtime" / "rag-lab-tests" / "chroma"
        chroma.mkdir(parents=True, exist_ok=True)
        stack = self.enterContext(__import__('contextlib').ExitStack())
        self.invoker = stack.enter_context(KnowledgeInvoker(
            corpus_dir=project_path("data/guides"), chroma_dir=chroma,
            reranker=LexicalReranker(0.0)))
        self.invoker.index()

    def test_explanation_matches_reranker_scores(self):
        reranker = LexicalReranker(0.0)
        for question in ("辅食", "奶瓶", "宝宝", "什么时候添加辅食？", "宝宝多大能吃固体食物",
                         "火星上有水吗", "今天天气怎么样"):
            with self.subTest(question=question):
                for chunk in self.invoker.chunks:
                    mine = coverage_terms(question, chunk)["score"]
                    theirs = reranker.score(question, [chunk])[0]
                    self.assertAlmostEqual(mine, theirs, places=9)

    def test_short_topic_explanation_shows_supported_anchor_only(self):
        chunk = next(c for c in self.invoker.chunks if c.source_id == "nhs-first-foods")
        terms = coverage_terms("辅食", chunk)
        self.assertEqual((terms["score"], terms["bigrams"]), (1.0, ["辅食"]), "保留真实的主题锚点")
        self.assertNotEqual(terms["label"], "标题 + 正文", "短主题不按正文计分")
        unsupported = coverage_terms("宝宝", chunk)
        self.assertEqual((unsupported["score"], unsupported["bigrams"]), (0.0, []), "泛词不可冒充主题锚点")

    def test_explanation_lists_matched_anchors(self):
        chunk = next(c for c in self.invoker.chunks if c.source_id == "nhs-first-foods")
        terms = coverage_terms("什么时候添加辅食？", chunk)
        self.assertGreater(terms["score"], 0.0)
        self.assertTrue(terms["bigrams"])
        self.assertTrue(all(isinstance(term, str) and term for term in terms["bigrams"]))


class SweepTests(unittest.TestCase):
    def test_sweep_is_monotonic_and_bounded(self):
        class Row:
            def __init__(self, score):
                self.rerank_score = score

        class Fake:
            candidates = [Row(0.9), Row(0.7), Row(0.2), Row(0.0)]

        frame = sweep_points(Fake())
        self.assertEqual(len(frame), 101)
        counts = frame["准入候选数"].tolist()
        self.assertEqual(counts[0], 3)          # 0.0 分不算准入
        self.assertEqual(counts[-1], 0)         # 门槛 1.0 无人过线
        self.assertEqual(counts, sorted(counts, reverse=True))


class RagLabPageTests(unittest.TestCase):
    def setUp(self):
        self.namespace = "rag-lab-tests"
        (ROOT / "data" / "runtime" / self.namespace).mkdir(parents=True, exist_ok=True)
        self.enterContext(patch.dict(os.environ, {"SLOWNOTE_RAG_LAB_NAMESPACE": self.namespace}))

    def app(self):
        app = AppTest.from_file(ROOT / "app" / "rag_lab.py", default_timeout=30)
        app.run()
        self.assertFalse(app.exception)
        return app

    def ask(self, app, label):
        """按标签点按钮，不依赖元素索引。"""
        for button in app.button:
            if button.label == label:
                return button.click().run()
        self.fail(f"找不到按钮：{label}")

    def test_idle_page_shows_corpus_baseline(self):
        app = self.app()
        self.assertFalse([m for m in app.metric])
        self.assertEqual(len(app.dataframe), 1)
        self.assertIn("切片数", app.dataframe[0].value.columns)

    def test_grounded_page_has_funnel_and_evidence(self):
        app = self.app()
        self.ask(app, "什么时候添加辅食？")
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["有据 · grounded"])
        self.assertEqual(len(app.tabs), 4)
        self.assertTrue(any("出处" in s.value for s in app.success))
        tables = [df.value.to_string() for df in app.dataframe]
        self.assertTrue(any("准入" in table for table in tables))
        self.assertTrue(any("语料指纹" in table for table in tables))

    def test_no_evidence_page_explains_the_gap(self):
        app = self.app()
        self.ask(app, "火星上有水吗")
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["无据 · no_evidence"])
        self.assertTrue(any("拒绝生成答案" in w.value for w in app.warning))

    def test_corpus_tab_lists_documents_and_chunks(self):
        app = self.app()
        self.ask(app, "什么时候添加辅食？")
        self.assertFalse(app.exception)
        self.assertTrue(app.selectbox, "语料页签应有文档选择器")
        options = list(app.selectbox[0].options)
        self.assertIn("nhs-first-foods", options)
        self.assertIn("nhs-first-foods-1", app.dataframe[0].value.to_string() + str(options))

    def test_config_and_chroma_are_isolated(self):
        self.assertEqual(configured_threshold()[0], DEFAULT_LEXICAL_THRESHOLD)
        with patch.dict(os.environ, {"SLOWNOTE_RAG_LEXICAL_THRESHOLD": "nan"}):
            threshold, source = configured_threshold()
        self.assertEqual(threshold, DEFAULT_LEXICAL_THRESHOLD)
        self.assertIn("非法", source)
        chroma = lab_chroma_dir()
        self.assertEqual(chroma.parent.name, self.namespace)
        self.assertEqual(chroma.name, "chroma-rag-lab")

    def test_invalid_namespace_is_rejected(self):
        with patch.dict(os.environ, {"SLOWNOTE_RAG_LAB_NAMESPACE": "../escape"}):
            with self.assertRaisesRegex(ValueError, "命名空间"):
                lab_chroma_dir()


if __name__ == "__main__":
    unittest.main()
