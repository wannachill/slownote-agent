"""从本地 Wiki 页面加载可引用的指南，不调用模型或检索后端。"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import unquote, urlsplit


REQUIRED_FRONTMATTER = frozenset({"id", "title", "summary", "source", "url"})
NO_EVIDENCE_TEXT = "本地指南没有足够依据回答这个问题。"
_INDEX_LINE = re.compile(
    r"^- \[(?P<title>.+?)\]\((?P<path>[^)]+)\) · `(?P<page_id>[^`]+)`："
    r"(?P<summary>.+)（(?P<section_count>\d+) 节）$"
)
_HEADING = re.compile(r"^## (.+)$")
_MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


@dataclass(frozen=True)
class GuideSection:
    heading: str
    text: str
    index: int


@dataclass(frozen=True)
class GuidePage:
    id: str
    title: str
    summary: str
    source: str
    url: str
    sections: tuple[GuideSection, ...]


@dataclass(frozen=True)
class IndexEntry:
    title: str
    path: str
    page_id: str
    summary: str
    section_count: int


@dataclass(frozen=True)
class WikiResult:
    status: Literal["grounded", "no_evidence", "unavailable"]
    items: tuple[dict[str, str], ...] = ()

    def evidence(self) -> list[dict[str, str]]:
        return list(self.items) if self.status == "grounded" else []


_QUERY_FILLERS = (
    "什么时候", "要用什么", "可以不可以", "能不能", "可以吗", "要不要", "还能再喂", "何时",
    "请问", "怎么办", "怎么", "如何", "什么", "宝宝", "以及", "今天", "吃", "当", "喝", "的", "上", "有", "吗", "呢",
)
_SHORT_GUIDE_TOPICS = frozenset({"辅食", "奶瓶"})


def is_short_guide_topic(query: str) -> bool:
    return unicodedata.normalize("NFKC", query).strip() in _SHORT_GUIDE_TOPICS


def _query_anchor(question: str) -> str:
    anchor = unicodedata.normalize("NFKC", question).casefold()
    # 只归一化完整的剩奶续喂问法；冷藏、时限等额外限定仍须通过原文支持检查。
    if re.fullmatch(r"(?:喝剩的奶|剩奶)还能留到下次吗\??", anchor.strip()):
        return "剩奶"
    for filler in sorted(_QUERY_FILLERS, key=len, reverse=True):
        anchor = anchor.replace(filler, "")
    return "".join(char for char in anchor if char.isalnum())


def query_overlap(question: str, text: str) -> int:
    anchor = set(_query_anchor(question))
    source = unicodedata.normalize("NFKC", text).casefold()
    return sum(char in source for char in anchor)


class WikiGuide:
    """缓存一次本地 Wiki 加载，并提供目录、读页及旧 Graph 的只读证据结果。"""

    def __init__(self, corpus_dir: Path | str) -> None:
        self.corpus_dir = Path(corpus_dir)
        self._pages: list[GuidePage] | None = None
        self._listed_turn: str | None = None

    def load(self) -> list[GuidePage]:
        if self._pages is None:
            self._pages = load_pages(self.corpus_dir)
        return list(self._pages)

    def list_entries(self, *, turn_id: str | None = None) -> tuple[list[IndexEntry], bool]:
        pages = self.load()
        index_path = self.corpus_dir / "wiki" / "index.md"
        index_missing = not index_path.is_file()
        if index_missing:
            entries = [IndexEntry(page.title, f"{page.id}.md", page.id, page.summary, len(page.sections))
                       for page in pages]
        else:
            entries = parse_index(index_path.read_text(encoding="utf-8"))
        if turn_id is not None:
            self._listed_turn = turn_id
        return entries, index_missing

    def read_page(self, page_id: str, section: str | None = None, *, turn_id: str = "") -> tuple[
            GuidePage, tuple[GuideSection, ...]] | None:
        if turn_id != self._listed_turn:
            return None
        page = next((item for item in self.load() if item.id == page_id), None)
        if page is None:
            return None
        sections = page.sections if section is None else tuple(item for item in page.sections if item.heading == section)
        return (page, sections) if sections else None

    @staticmethod
    def supports(question: str, page: GuidePage, sections: tuple[GuideSection, ...]) -> bool:
        anchor = _query_anchor(question)
        source = f"{page.summary} {' '.join(item.text for item in sections)}".casefold()
        return bool(anchor) and set(anchor) <= set(source)

    def search(self, question: str) -> WikiResult:
        """旧 Graph 的确定性目录导航；只按页内原文返回一节，不生成答案。"""
        anchor = _query_anchor(question)
        if not anchor:
            return WikiResult("no_evidence")
        entries, _ = self.list_entries()
        pages = {page.id: page for page in self.load()}
        ranked = []
        for order, entry in enumerate(entries):
            page = pages.get(entry.page_id)
            if page is None:
                continue
            listing = f"{entry.title} {entry.summary} {entry.page_id}".casefold()
            score = query_overlap(question, listing)
            ranked.append((score, -order, page))
        if not ranked:
            return WikiResult("no_evidence")
        score, _, page = max(ranked, key=lambda item: (item[0], item[1]))
        if score == 0 or not self.supports(question, page, page.sections):
            return WikiResult("no_evidence")
        section = max(page.sections,
                      key=lambda item: query_overlap(question, f"{item.heading} {item.text}"))
        if not set(anchor) & set(section.text.casefold()):
            return WikiResult("no_evidence")
        return WikiResult("grounded", (section_evidence(page, section),))


def parse_frontmatter(markdown: str) -> tuple[dict[str, str], str]:
    """解析 Wiki 使用的 YAML 标量子集；双引号值采用 JSON 字符串转义。"""
    if not markdown.startswith("---\n"):
        raise ValueError("frontmatter opening delimiter missing")
    end = markdown.find("\n---\n", 4)
    if end < 0:
        raise ValueError("frontmatter closing delimiter missing")
    fields: dict[str, str] = {}
    for line in markdown[4:end].splitlines():
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", key):
            raise ValueError("invalid frontmatter scalar")
        if key in fields:
            raise ValueError("duplicate frontmatter field")
        value = value.strip()
        if value.startswith('"'):
            value = json.loads(value)
        elif value.startswith("'") and value.endswith("'"):
            value = value[1:-1].replace("''", "'")
        if not isinstance(value, str):
            raise ValueError("frontmatter values must be scalars")
        fields[key] = value
    missing = REQUIRED_FRONTMATTER - fields.keys()
    if missing:
        raise ValueError("frontmatter missing: " + ", ".join(sorted(missing)))
    return fields, markdown[end + 5:]


def parse_index(markdown: str) -> list[IndexEntry]:
    entries = []
    for line in markdown.splitlines():
        if not line.startswith("- ["):
            continue
        match = _INDEX_LINE.fullmatch(line)
        if match is None:
            raise ValueError("invalid Wiki index entry")
        entries.append(IndexEntry(
            title=match["title"], path=match["path"], page_id=match["page_id"],
            summary=match["summary"], section_count=int(match["section_count"]),
        ))
    return entries


def markdown_links(markdown: str) -> list[str]:
    return [match.group(1) for match in _MARKDOWN_LINK.finditer(markdown)]


def _wiki_path(wiki_dir: Path, relative_path: str) -> Path:
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in relative_path or relative.suffix != ".md":
        raise ValueError("Wiki page path must be a local Markdown path")
    path = wiki_dir.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(wiki_dir.resolve()):
        raise ValueError("Wiki page path escapes its directory")
    return path


def _read_page(path: Path) -> GuidePage:
    fields, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    sections: list[GuideSection] = []
    heading = None
    content: list[str] = []
    for line in body.splitlines():
        match = _HEADING.fullmatch(line)
        if match:
            if heading is not None:
                text = "\n".join(content).strip()
                if not text:
                    raise ValueError(f"empty Wiki section: {heading}")
                sections.append(GuideSection(heading, text, len(sections)))
            heading, content = match.group(1), []
        elif heading is not None:
            content.append(line)
    if heading is not None:
        text = "\n".join(content).strip()
        if not text:
            raise ValueError(f"empty Wiki section: {heading}")
        sections.append(GuideSection(heading, text, len(sections)))
    if not sections:
        raise ValueError(f"Wiki page has no sections: {path.name}")
    return GuidePage(
        fields["id"], fields["title"], fields["summary"], fields["source"], fields["url"], tuple(sections),
    )


def load_pages(corpus_dir: Path | str) -> list[GuidePage]:
    """按 index 顺序加载编译页；索引缺失时按文件名扫描，供降级浏览使用。"""
    wiki_dir = Path(corpus_dir) / "wiki"
    index_path = wiki_dir / "index.md"
    if index_path.is_file():
        entries = parse_index(index_path.read_text(encoding="utf-8"))
        paths = [(_wiki_path(wiki_dir, entry.path), entry) for entry in entries]
        if len({entry.page_id for _, entry in paths}) != len(paths):
            raise ValueError("duplicate page ID in Wiki index")
        if len({path for path, _ in paths}) != len(paths):
            raise ValueError("duplicate page path in Wiki index")
    elif wiki_dir.is_dir():
        paths = [(path, None) for path in sorted(wiki_dir.glob("*.md"))
                 if path.name not in {"index.md", "log.md"}]
    else:
        return []

    pages = []
    for path, entry in paths:
        page = _read_page(path)
        if entry and (page.id != entry.page_id or page.title != entry.title):
            raise ValueError(f"Wiki index metadata does not match page: {path.name}")
        pages.append(page)
    if len({page.id for page in pages}) != len(pages):
        raise ValueError("duplicate page ID in Wiki pages")
    return pages


def section_evidence(page: GuidePage, section: GuideSection) -> dict[str, str]:
    chunk_id = hashlib.sha256((page.id + section.heading).encode("utf-8")).hexdigest()[:16]
    return {
        "source_id": page.id,
        "chunk_id": chunk_id,
        "citation": f"{page.id}-{section.index + 1}",
        "title": page.title,
        "locator": f"{page.title} · {section.heading}",
        "excerpt": section.text,
        "kind": "wiki",
        "url": page.url,
    }


def local_page_links(markdown: str) -> list[str]:
    links = []
    for target in markdown_links(markdown):
        parsed = urlsplit(target)
        if parsed.scheme or target.startswith("#"):
            continue
        links.append(unquote(parsed.path))
    return links
