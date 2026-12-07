"""本地 Wiki 编译、加载和体检回归。"""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile

from rag.wiki import WikiGuide, load_pages, parse_frontmatter, section_evidence
from scripts.build_wiki import build, main as build_main, render_outputs
from scripts.lint_wiki import lint

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace


ROOT = Path(__file__).resolve().parents[1]


class WikiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = temp_namespace("probe-", root=Path(tempfile.gettempdir()))
        self.addCleanup(self.temp.cleanup)
        self.corpus_dir = Path(self.temp.name) / "corpus"
        self.corpus_dir.mkdir()
        copyfile(ROOT / "data" / "guides" / "nhs.json", self.corpus_dir / "nhs.json")

    def test_loaded_pages_match_raw_count_order_headings_and_text(self) -> None:
        build(self.corpus_dir)
        raw = json.loads((self.corpus_dir / "nhs.json").read_text(encoding="utf-8"))
        pages = load_pages(self.corpus_dir)
        self.assertEqual(len(pages), 2, "Wiki 页面数必须与原始语料一致")
        self.assertEqual(sum(len(page.sections) for page in pages), 4, "Wiki 节数必须与原始语料一致")
        for page, document in zip(pages, raw, strict=True):
            self.assertEqual(page.id, document["id"], "页面 id 必须沿用原始文档 id")
            self.assertEqual([section.heading for section in page.sections],
                             [section["heading"] for section in document["sections"]],
                             "英文 heading 与原始顺序必须保持不变")
            self.assertEqual([section.text for section in page.sections],
                             [section["summary"] for section in document["sections"]],
                             "页面正文必须保留原始 summary")

    def test_compiler_is_deterministic_and_check_detects_one_byte_change(self) -> None:
        first, _ = render_outputs(self.corpus_dir)
        second, _ = render_outputs(self.corpus_dir)
        self.assertEqual(first, second, "相同输入必须生成逐字节相同的页面和索引")
        build(self.corpus_dir)
        generated_before = {path.name: path.read_bytes() for path in (self.corpus_dir / "wiki").glob("*.md")
                            if path.name != "log.md"}
        build(self.corpus_dir)
        generated_after = {path.name: path.read_bytes() for path in (self.corpus_dir / "wiki").glob("*.md")
                           if path.name != "log.md"}
        self.assertEqual(generated_before, generated_after, "重复构建不能改变相同输入的页面字节")
        log_lines = (self.corpus_dir / "wiki" / "log.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(log_lines), 2, "每次构建都必须向 append-only 日志追加一行")
        self.assertRegex(log_lines[0], r"^## \[\d{4}-\d{2}-\d{2}\] build \| pages=2 sections=4 sha=[0-9a-f]{8}$",
                         "构建日志格式必须可 grep 且携带内容哈希")
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(build_main(["--check"], corpus_dir=self.corpus_dir), 0,
                             "刚生成的产物应通过 --check")
        index_path = self.corpus_dir / "wiki" / "index.md"
        content = index_path.read_bytes()
        index_path.write_bytes(content.replace(b"generated", b"Generated", 1))
        with redirect_stdout(StringIO()):
            self.assertEqual(build_main(["--check"], corpus_dir=self.corpus_dir), 1,
                             "索引发生一字节变化后 --check 必须非零退出")

    def test_evidence_identity_and_locator_are_stable(self) -> None:
        build(self.corpus_dir)
        page = load_pages(self.corpus_dir)[0]
        evidence = section_evidence(page, page.sections[0])
        self.assertEqual(evidence["chunk_id"], "8dd8fc4e88c51406", "chunk_id 算法需固定为 page_id + heading 的 SHA-256")
        self.assertEqual(evidence["citation"], "nhs-first-foods-1", "citation 必须使用原文档 id 和节序号")
        self.assertEqual(evidence["locator"], "NHS · Your baby's first solid foods · When to start introducing solid foods",
                         "locator 必须保留原文标题和英文 heading")

    def test_leftover_milk_next_feed_question_uses_original_evidence(self) -> None:
        build(self.corpus_dir)
        guide = WikiGuide(self.corpus_dir)
        page = next(page for page in guide.load() if page.id == "nhs-bottle")
        section = page.sections[0]
        for question in ("喝剩的奶还能留到下次吗？", "喝剩的奶还能留到下次吗", " 剩奶还能留到下次吗? "):
            with self.subTest(question=question):
                self.assertTrue(guide.supports(question, page, (section,)), "受限同义问法必须获得原节支持")
                result = guide.search(question)
                self.assertEqual(result.status, "grounded", "剩奶留到下次的问题不应误拒答")
                self.assertEqual(result.evidence(), [section_evidence(page, section)],
                                 "只返回原剩奶处理节，不生成保存期限或其他建议")

    def test_leftover_milk_qualifiers_still_require_evidence(self) -> None:
        build(self.corpus_dir)
        guide = WikiGuide(self.corpus_dir)
        page = next(page for page in guide.load() if page.id == "nhs-bottle")
        for question in ("喝剩的奶冷藏后还能留到下次吗？", "喝剩的奶还能留到下次吗，要放冰箱吗？",
                         "喝剩的奶还能留到明天吗？", "喝剩的奶能保存几小时？",
                         "喝剩的奶复热后还能留到下次吗？", "喝剩的奶加药还能留到下次吗？",
                         "喝剩的奶还能留到下次吗，发烧怎么办？"):
            with self.subTest(question=question):
                self.assertFalse(guide.supports(question, page, page.sections),
                                 "额外限定不能被同义问法归一化吞掉")
                result = guide.search(question)
                self.assertEqual((result.status, result.evidence()), ("no_evidence", []),
                                 "语料未支持的保存、用药或复合问题仍须无据拒答")

    def test_frontmatter_rejects_missing_field_and_preserves_colons_and_extra_scalars(self) -> None:
        missing = '---\nid: p\ntitle: T\nsummary: S\nsource: NHS\n---\n'
        with self.assertRaisesRegex(ValueError, "missing"):
            parse_frontmatter(missing)
        markdown = ('---\nid: p\ntitle: T\nsummary: S\nsource: NHS\n'
                    'url: https://example.test/page:part\nextra: retained\n---\nbody\n')
        fields, body = parse_frontmatter(markdown)
        self.assertEqual(fields["url"], "https://example.test/page:part", "冒号后的 URL 内容必须完整保留")
        self.assertEqual(fields["extra"], "retained", "额外标量字段应可解析")
        self.assertEqual(body, "body\n", "frontmatter 后正文必须完整保留")

    def test_lint_reports_an_index_that_omits_a_page(self) -> None:
        build(self.corpus_dir)
        index_path = self.corpus_dir / "wiki" / "index.md"
        index = index_path.read_text(encoding="utf-8")
        index_path.write_text("\n".join(line for line in index.splitlines()
                                         if "nhs-bottle" not in line) + "\n", encoding="utf-8")
        health, failures = lint(self.corpus_dir)
        self.assertLess(health, 100, "索引漏页时健康分必须下降")
        self.assertTrue(any("do not match" in failure or "missing pages" in failure for failure in failures),
                        "lint 必须报告 index 漏页")


if __name__ == "__main__":
    unittest.main()
