"""离线回归：能召回、能拒答、出处正确，且索引失败不会冒充无证据。"""

import errno
import logging
import multiprocessing
import os
import tempfile
from types import SimpleNamespace
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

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


def _load_during_prune(index_dir, chunks, mode, reading, writer_checked, pruned) -> None:
    check = unittest.TestCase()
    with KnowledgeInvoker(corpus_dir=index_dir, chroma_dir=index_dir) as invoker:
        read = invoker.store._load

        def pause_before_load(*args):
            reading.set()
            check.assertTrue(writer_checked.wait(20), "回收进程未在回读窗口探测目录锁")
            return read(*args)

        with patch.object(KnowledgeInvoker, "chunks", new_callable=PropertyMock, return_value=chunks), \
                patch.object(invoker.store, "_load", side_effect=pause_before_load):
            if mode == "index":
                check.assertEqual(invoker.index(), len(chunks), "复用版本时回读不完整")
            vectors = invoker.vectors
            check.assertEqual(len(vectors), len(chunks), "读取的向量数必须等于切片数")
            check.assertTrue(pruned.wait(30), "等待旧版本实际删除超时")
            check.assertIs(invoker.vectors, vectors, "旧集合被删后必须仍能使用内存向量")


def _prune_during_load(index_dir, chunks, old_name, current_names, reading, writer_checked, pruned) -> None:
    check = unittest.TestCase()
    check.assertTrue(reading.wait(30), "读方未到达回读临界区")
    with (index_dir / ".init.lock").open("r+b") as lock:
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with check.assertRaises(OSError, msg="读方回读时，写方不应拿到同一把目录锁") as blocked:
            acquire()
        check.assertIn(blocked.exception.errno, (errno.EACCES, errno.EAGAIN), "必须是锁竞争，而非其他 I/O 故障")
    writer_checked.set()
    store = RAGStore(index_dir)
    try:
        store.rebuild(chunks, HashEmbedding())
        names = {collection.name for collection in store._get_client().list_collections()}
        check.assertNotIn(old_name, names, "向量载入后，已过宽限期的旧版本应当实际删除")
        check.assertEqual(names, current_names, "删除后只应保留当前版和最近一个旧版")
        pruned.set()
    finally:
        store.close()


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

    def test_legacy_rag_ignores_compiled_wiki_assets_but_keeps_unindexed_markdown(self) -> None:
        corpus_dir = Path(self._tmpdir.name) / "wiki-corpus"
        wiki_dir = corpus_dir / "wiki"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "index.md").write_text(
            "# Guide index\n- [Managed page](managed.md) · `managed-page`：managed summary（1 节）\n",
            encoding="utf-8",
        )
        (wiki_dir / "log.md").write_text("## [2026-12-07] build | pages=1 sections=1 sha=abc12345\n",
                                         encoding="utf-8")
        (wiki_dir / "managed.md").write_text("# Managed page\n## Managed section\nManaged page content.\n",
                                             encoding="utf-8")
        (wiki_dir / "notes.md").write_text("# Ordinary note\n## Note section\nOrdinary note content.\n",
                                            encoding="utf-8")

        invoker = KnowledgeInvoker(corpus_dir=corpus_dir, chroma_dir=Path(self._tmpdir.name) / "wiki-chroma",
                                   backend=self.backend)
        self.assertEqual([chunk.source_id for chunk in invoker.chunks], ["wiki:notes"],
                         "旧 RAG 不应导入 Wiki 管理文件或索引收录页，但需保留普通 Markdown")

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
        for query in ("火星上有水吗", "今天天气怎么样", "奶瓶怎么消毒", "辅食过敏了怎么办",
                      "宝宝什么时候能吃蜂蜜", "辅食什么时候加盐", "什么时候添加辅食以及如何退烧"):
            with self.subTest(query=query):
                result = inv.invoke(query)
                self.assertEqual(result.status, "no_evidence")
                self.assertFalse(result.has_evidence)
                self.assertEqual(result.evidence(), [])

    def test_short_guide_topics_require_supported_anchor_and_keep_rejections(self) -> None:
        inv = self.invoker()
        inv.index()
        for query, source in (("辅食", "nhs-first-foods"), ("奶瓶", "nhs-bottle")):
            with self.subTest(query=query):
                result = inv.invoke(query)
                self.assertEqual(result.status, "grounded", f"{query} 应命中指南主题")
                self.assertEqual(len(result.evidence()), 1, "默认仍只返回 top_n=1")
                item = result.evidence()[0]
                self.assertEqual(item["source_id"], source, f"{query} 命中了无关指南")
                self.assertTrue(item["locator"] and item["excerpt"], f"{query} 必须带出处和原摘录")
        for query in ("宝宝", "怎么办", "今天天气怎么样", "宝宝怎么办", "疫苗要不要打", "发烧了吃什么药"):
            with self.subTest(query=query):
                result = inv.invoke(query)
                self.assertEqual((result.status, result.evidence()), ("no_evidence", []), f"{query} 不得放行")

    def test_short_guide_topic_ignores_body_only_match(self) -> None:
        base = self.invoker().chunks[0]
        body_only = replace(base, title="辅食指南", heading="喂养", text="正文顺带提到辅食。", keywords=())
        heading = replace(body_only, heading="辅食")
        keyword = replace(body_only, keywords=("何时添加辅食",))
        self.assertEqual(get_reranker().score("辅食", [body_only, heading, keyword]), [0.0, 1.0, 1.0],
                         "文档名或正文命中不算；章节标题和预置关键词分别可以作为锚点")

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

    def test_hnsw_readback_recovers_after_reopening_same_index(self) -> None:
        import chromadb
        from chromadb.api.models.Collection import Collection
        from chromadb.errors import InternalError

        chunks = self.chunks()
        real_get = Collection.get
        for phase in ("load", "rebuild_and_load"):
            with self.subTest(phase=phase):
                store = RAGStore(self.chroma_dir / phase)
                self.addCleanup(store.close)
                if phase == "load":
                    store.rebuild(chunks, self.backend)
                original_client = store._get_client()
                original_get = Mock(side_effect=InternalError(
                    "Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk"
                ))

                def read(collection, **kwargs):
                    if store._client is original_client:
                        return original_get(**kwargs)
                    return real_get(collection, **kwargs)

                with patch.object(Collection, "get", autospec=True, side_effect=read) as get, \
                        patch.object(original_client, "close", wraps=original_client.close) as close, \
                        patch.object(chromadb, "PersistentClient", wraps=chromadb.PersistentClient) as reopen:
                    if phase == "load":
                        vectors = store.load(chunks, self.backend)
                    else:
                        count, vectors = store.rebuild_and_load(chunks, self.backend)
                        self.assertEqual(count, len(chunks), "重开后应正常发布构建完成的集合")

                self.assertEqual(close.call_count, 1, "必须关闭原 client")
                self.assertEqual(reopen.call_count, 1, "只允许重开一次")
                self.assertEqual(reopen.call_args.kwargs["path"], str(store.chroma_dir), "必须重开同一索引目录")
                self.assertEqual(original_get.call_count, 1, "原 client 上不重复回读")
                self.assertEqual(get.call_args_list[0].kwargs, get.call_args_list[1].kwargs, "重试须回读相同 ID 和字段")
                self.assertEqual(get.call_count, 2 if phase == "load" else 3, "回读只重试一次，构建后照常加载")
                self.assertEqual(len(vectors), len(chunks), "回读向量必须完整")
                self.assertEqual(vectors, store.load(chunks, self.backend), "恢复后返回的向量应与持久化结果相同")

    def test_hnsw_readback_propagates_second_failure_without_another_reopen(self) -> None:
        import chromadb
        from chromadb.api.models.Collection import Collection
        from chromadb.errors import InternalError

        store = RAGStore(self.chroma_dir)
        self.addCleanup(store.close)
        chunks = self.chunks()
        store.rebuild(chunks, self.backend)
        original_client = store._get_client()
        message = "Error creating hnsw segment reader: Nothing found on disk"
        retry_error = InternalError(message)
        with patch.object(Collection, "get", autospec=True, side_effect=[InternalError(message), retry_error]) as get, \
                patch.object(original_client, "close", wraps=original_client.close) as close, \
                patch.object(chromadb, "PersistentClient", wraps=chromadb.PersistentClient) as reopen:
            with self.assertRaises(InternalError, msg="回读重试仍失败，应沿原错误路径上抛") as failure:
                store.load(chunks, self.backend)

        self.assertIs(failure.exception, retry_error, "应传播重试时的异常")
        self.assertEqual(close.call_count, 1, "只关闭原 client 一次")
        self.assertEqual(reopen.call_count, 1, "重试失败后不可再次重开")
        self.assertEqual(get.call_count, 2, "向量字段最多读取两次")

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

    def test_prunes_only_superseded_guide_collections(self) -> None:
        store = RAGStore(self.chroma_dir)
        self.addCleanup(store.close)
        client = store._get_client()
        # 给无关集合也写旧时间戳，验证保留靠前缀而不是恰好没有时间戳。
        client.get_or_create_collection("unrelated_collection", metadata={"built_at": 1.0}, embedding_function=None)
        names = []
        for i, chunk in enumerate(self.chunks() + [replace(self.chunks()[0], text="第三版合成指南文字。")]):
            with patch("rag.store.time", return_value=1000.0 + i * 121):
                store.rebuild([chunk], self.backend)
            names.append(store._version([chunk], self.backend)[0])
        remaining = {collection.name for collection in client.list_collections()}
        self.assertEqual(remaining, {names[1], names[2], "unrelated_collection"}, "应保留当前版、上一个版本及无关集合")
        metadata = client.get_collection(names[2], embedding_function=None).metadata
        self.assertIs(metadata["ready"], True, "当前版必须已经 ready")
        self.assertEqual(metadata["built_at"], 1242.0, "当前版必须记下发布时间")

    def test_prune_keeps_versions_without_build_time_or_inside_grace_period(self) -> None:
        store = RAGStore(self.chroma_dir)
        self.addCleanup(store.close)
        client = store._get_client()
        for name, metadata in (("baby_guides_v2_legacy", None),
                               ("baby_guides_v2_fresh", {"built_at": 881.0}),
                               ("baby_guides_v2_previous", {"built_at": 900.0})):
            client.get_or_create_collection(name, metadata=metadata, embedding_function=None)
        with patch("rag.store.time", return_value=1000.0):
            store.rebuild(self.chunks(), self.backend)
        remaining = {collection.name for collection in client.list_collections()}
        self.assertIn("baby_guides_v2_legacy", remaining, "没有 built_at 的旧集合不能回收")
        self.assertIn("baby_guides_v2_fresh", remaining, "未满 120 秒的集合即使不是上一版也不能回收")

    def test_cross_process_prune_waits_for_index_and_lazy_readback(self) -> None:
        old, previous = ([chunk] for chunk in self.chunks())
        current = [replace(old[0], text="第三版合成指南文字。")]
        spawn = multiprocessing.get_context("spawn")
        for mode in ("index", "lazy"):
            with self.subTest(mode=mode):
                index_dir = self.chroma_dir / mode
                seeded = RAGStore(index_dir)
                try:
                    for chunks, built_at in ((old, 1.0), (previous, 2.0)):
                        with patch("rag.store.time", return_value=built_at):
                            seeded.rebuild(chunks, self.backend)
                finally:
                    seeded.close()
                old_name = seeded._version(old, self.backend)[0]
                kept = {seeded._version(chunks, self.backend)[0] for chunks in (previous, current)}
                events = tuple(spawn.Event() for _ in range(3))
                processes = (
                    spawn.Process(target=_load_during_prune, name=f"reader-{mode}",
                                  args=(index_dir, old, mode, *events)),
                    spawn.Process(target=_prune_during_load, name=f"pruner-{mode}",
                                  args=(index_dir, current, old_name, kept, *events)),
                )
                try:
                    for process in processes:
                        process.start()
                    for process in processes:
                        process.join(timeout=60)
                        self.assertEqual(process.exitcode, 0, f"{process.name} 失败或超时")
                finally:
                    for process in processes:
                        if process.pid is not None and process.is_alive():
                            process.kill()
                            process.join(timeout=10)
                        process.close()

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
