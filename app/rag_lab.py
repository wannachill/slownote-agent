"""本地指南 Wiki 控制台：目录、页面预览和只读一致性检查。"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.wiki import WikiGuide, load_pages, parse_index
from src.paths import project_path

st.set_page_config(page_title="SlowNote · 指南 Wiki", layout="wide")


def _index_directory_check(corpus_dir: Path) -> dict[str, str]:
    wiki_dir = corpus_dir / "wiki"
    index_path = wiki_dir / "index.md"
    if not index_path.is_file():
        return {"检查": "index 与目录", "状态": "不完整", "详情": "index.md 缺失，页面目录仅能降级扫描。"}

    entries = parse_index(index_path.read_text(encoding="utf-8"))
    indexed_paths = [entry.path for entry in entries]
    actual_paths = {
        path.relative_to(wiki_dir).as_posix()
        for path in wiki_dir.rglob("*.md")
        if path.name not in {"index.md", "log.md"}
    }
    missing = sorted(set(indexed_paths) - actual_paths)
    unindexed = sorted(actual_paths - set(indexed_paths))
    duplicate_ids = len({entry.page_id for entry in entries}) != len(entries)
    duplicate_paths = len(indexed_paths) != len(set(indexed_paths))
    problems = []
    if missing:
        problems.append("索引指向缺失页面：" + ", ".join(missing))
    if unindexed:
        problems.append("目录存在未收录页面：" + ", ".join(unindexed))
    if duplicate_ids:
        problems.append("索引含重复 page_id")
    if duplicate_paths:
        problems.append("索引含重复页面路径")
    return {
        "检查": "index 与目录",
        "状态": "不一致" if problems else "一致",
        "详情": "；".join(problems) if problems else f"{len(entries)} 个索引条目与页面文件一致。",
    }


def _wiki_source_check(corpus_dir: Path) -> dict[str, str]:
    raw_path = corpus_dir / "nhs.json"
    raw_docs = json.loads(raw_path.read_text(encoding="utf-8"))
    pages = load_pages(corpus_dir)
    pages_by_id = {page.id: page for page in pages}
    problems = []

    if len(pages) != len(raw_docs):
        problems.append(f"页数不同：Wiki {len(pages)}，raw {len(raw_docs)}")
    for doc in raw_docs:
        page = pages_by_id.get(doc["id"])
        if page is None:
            problems.append(f"缺少页面：{doc['id']}")
            continue
        raw_sections = [(section["heading"], section["summary"]) for section in doc["sections"]]
        wiki_sections = [(section.heading, section.text) for section in page.sections]
        if page.title != doc["title"] or page.url != doc["url"] or wiki_sections != raw_sections:
            problems.append(f"页面内容与 raw 不同：{doc['id']}")
    extra = sorted(pages_by_id.keys() - {doc["id"] for doc in raw_docs})
    if extra:
        problems.append("raw 中不存在的页面：" + ", ".join(extra))

    return {
        "检查": "Wiki 与 nhs.json",
        "状态": "不一致" if problems else "一致",
        "详情": "；".join(problems) if problems else f"{len(raw_docs)} 页的标题、URL、节标题和原文一致。",
    }


def consistency_report(corpus_dir: Path) -> list[dict[str, str]]:
    """分别核对索引文件与目录、编译页面与只读 raw 语料。"""
    return [_index_directory_check(corpus_dir), _wiki_source_check(corpus_dir)]


def view() -> None:
    corpus_dir = project_path("data/guides")
    guide = WikiGuide(corpus_dir)
    entries, index_missing = guide.list_entries(turn_id="rag-lab")
    pages = guide.load()
    page_by_id = {page.id: page for page in pages}

    st.title("本地指南 Wiki")
    st.caption("只读浏览编译目录和页面；不检索向量、不读业务记录、不改写指南。")
    directory_tab, page_tab, consistency_tab = st.tabs(["目录浏览", "读页预览", "一致性检查"])

    with directory_tab:
        if index_missing:
            st.warning("index.md 缺失，当前目录由页面文件降级生成。")
        st.dataframe(pd.DataFrame([
            {"页面": entry.title, "page_id": entry.page_id, "路径": entry.path,
             "摘要": entry.summary, "节数": entry.section_count}
            for entry in entries
        ]), width="stretch", hide_index=True)

    with page_tab:
        if not entries:
            st.info("当前没有可预览的指南页面。")
        else:
            page_id = st.selectbox("选择页面", [entry.page_id for entry in entries])
            selected = guide.read_page(page_id, turn_id="rag-lab")
            if selected is None:
                st.error("目录中的页面无法读取。")
            else:
                page, sections = selected
                st.subheader(page.title)
                st.caption(f"{page.id} · {page.source} · {page.url}")
                st.write(page.summary)
                for section in sections:
                    st.markdown(f"### {section.heading}")
                    st.write(section.text)

    with consistency_tab:
        try:
            report = consistency_report(corpus_dir)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            st.error(f"无法完成一致性检查：{type(error).__name__}")
        else:
            st.dataframe(pd.DataFrame(report), width="stretch", hide_index=True)
            if all(row["状态"] == "一致" for row in report):
                st.success("索引、页面目录和 raw 语料一致。")
            else:
                st.warning("发现不一致项；应检查编译产物，不在控制台内自动修改。")


try:
    view()
except (OSError, ValueError) as error:
    st.error(f"本地 Wiki 暂不可用：{type(error).__name__}")
