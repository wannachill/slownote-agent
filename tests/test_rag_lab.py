"""Wiki 控制台回归：页面浏览与只读产物一致性检查。"""

import shutil
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.rag_lab import consistency_report
from src.paths import ROOT

try:
    from .support import temp_namespace
except ImportError:
    from support import temp_namespace


class WikiConsoleTests(unittest.TestCase):
    corpus_dir = ROOT / "data" / "guides"

    def test_console_has_directory_page_and_consistency_tabs(self):
        app = AppTest.from_file(ROOT / "app" / "rag_lab.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 3, "控制台只保留三个 Wiki 工作页签")
        self.assertEqual([tab.label for tab in app.tabs], ["目录浏览", "读页预览", "一致性检查"])
        self.assertEqual(list(app.selectbox[0].options), ["nhs-first-foods", "nhs-bottle"],
                         "读页选择器应提供索引中的页面")
        self.assertTrue(any("NHS · Your baby's first solid foods" in item.value for item in app.subheader),
                        "默认预览应展示所选页面标题")

    def test_consistency_report_matches_compiled_wiki_and_raw_source(self):
        report = consistency_report(self.corpus_dir)
        self.assertEqual([row["状态"] for row in report], ["一致", "一致"],
                         "当前索引、页面目录和 nhs.json 应对齐")
        self.assertIn("2 个索引条目", report[0]["详情"])
        self.assertIn("2 页", report[1]["详情"])

    def test_consistency_report_detects_index_directory_mismatch(self):
        with temp_namespace("wiki-console-", root=Path(tempfile.gettempdir())) as temporary:
            corpus = Path(temporary.name) / "corpus"
            shutil.copytree(self.corpus_dir, corpus)
            index = corpus / "wiki" / "index.md"
            content = index.read_text(encoding="utf-8")
            index.write_text("\n".join(line for line in content.splitlines()
                                         if "nhs-bottle" not in line) + "\n", encoding="utf-8")
            report = consistency_report(corpus)
        self.assertEqual(report[0]["状态"], "不一致", "索引漏页必须被检测到")
        self.assertIn("未收录页面", report[0]["详情"])

    def test_consistency_report_detects_wiki_source_mismatch(self):
        with temp_namespace("wiki-console-", root=Path(tempfile.gettempdir())) as temporary:
            corpus = Path(temporary.name) / "corpus"
            shutil.copytree(self.corpus_dir, corpus)
            page = corpus / "wiki" / "nhs-first-foods.md"
            content = page.read_text(encoding="utf-8")
            page.write_text(content.replace("约六个月", "约七个月", 1), encoding="utf-8")
            report = consistency_report(corpus)
        self.assertEqual(report[1]["状态"], "不一致", "Wiki 正文偏离 raw 时必须被检测到")
        self.assertIn("nhs-first-foods", report[1]["详情"])


if __name__ == "__main__":
    unittest.main()
