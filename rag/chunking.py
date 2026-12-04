"""文档切片：结构化优先、段落回退、重叠窗口、长度封顶。

业务锚点：固定字数硬切会把「什么时候加辅食」的问句和答案切开，
导致检索命中问句却拿不到结论。这里按标题/章节边界切，并保留重叠句，
是 RAG 质量的第一个决定因素（"quality in, quality out"）。
"""

import hashlib
import json
import re
from bisect import bisect_right
from pathlib import Path

from .types import Chunk

MAX_CHARS = 400       # 单个切片上限；中文指南一段通常 100-300 字
OVERLAP_CHARS = 60    # 相邻切片重叠，避免结论被切断
MIN_CHARS = 12        # 过短片段无检索价值

_HEADING = re.compile(r"^(#{1,4})\s+(.+)$")


def _stable_id(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def _split_long(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """优先在窗口后半的句末切分；超长单句也严格封顶并保留重叠。"""
    if max_chars < MIN_CHARS or overlap < 0:
        raise ValueError("invalid chunk window")
    overlap = min(overlap, max_chars // 3)
    if len(text) <= max_chars:
        return [text] if len(text) >= MIN_CHARS else []
    ends = [m.end() for m in re.finditer(r"[。！？.!?]", text)]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        limit = min(start + max_chars, len(text))
        # 不能切得太早，否则重叠窗口可能卡在同一个句末。
        before_limit = bisect_right(ends, limit) - 1
        end = limit
        if limit < len(text) and before_limit >= 0 and ends[before_limit] > start + max_chars // 2:
            end = ends[before_limit]
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHARS:
            pieces.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return pieces


def chunk_text(
    text: str,
    *,
    source_id: str,
    title: str,
    heading: str = "",
    url: str = "",
    kind: str = "raw",
    keywords: tuple[str, ...] = (),
    max_chars: int = MAX_CHARS,
    section_index: int = 0,
) -> list[Chunk]:
    """把带标题的文本切成 Chunk；每段继承来源元数据。"""
    out: list[Chunk] = []
    for i, piece in enumerate(_split_long(text.strip(), max_chars)):
        out.append(Chunk(
            chunk_id=_stable_id(source_id, heading, str(section_index), str(i), piece),
            source_id=source_id,
            title=title,
            heading=heading,
            text=piece,
            url=url,
            kind=kind,
            section_index=section_index,
            keywords=keywords,
        ))
    return out


def chunk_document(doc: dict, *, kind: str = "raw") -> list[Chunk]:
    """切分一个指南文档（含 sections）。兼容外部导入的 Markdown 转 JSON 结构。"""
    source_id = doc["id"]
    title = doc["title"]
    url = doc.get("url", "")
    out: list[Chunk] = []
    for section_index, section in enumerate(doc.get("sections", [])):
        queries = tuple(section.get("queries", []))
        out.extend(chunk_text(
            section["summary"],
            source_id=source_id,
            title=title,
            heading=section.get("heading", ""),
            url=url,
            kind=kind,
            keywords=queries,
            section_index=section_index,
        ))
    return out


def load_json_dir(source_dir: Path) -> list[dict]:
    """加载目录内所有 JSON 指南文档（含列表与单文档两种形态）。"""
    docs: list[dict] = []
    for path in sorted(source_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        docs.extend(data if isinstance(data, list) else [data])
    return docs


def load_markdown(path: Path, *, source_id: str | None = None) -> list[dict]:
    """把 Markdown 按 1-4 级标题切成文档；供 wiki 编译产物复用。"""
    text = path.read_text(encoding="utf-8")
    sid = source_id or path.stem
    doc: dict = {"id": sid, "title": sid, "url": "", "sections": []}
    current_heading = ""
    buf: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            if buf:
                doc["sections"].append({"heading": current_heading, "summary": "\n".join(buf), "queries": []})
                buf = []
            level, current_heading = len(m.group(1)), m.group(2)
            if level == 1:
                doc["title"] = current_heading
        else:
            buf.append(line)
    if buf:
        doc["sections"].append({"heading": current_heading, "summary": "\n".join(buf), "queries": []})
    return [doc]
