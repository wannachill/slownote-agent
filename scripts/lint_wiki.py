"""检查本地 Wiki 的索引、页面元数据和相对链接。"""

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.wiki import load_pages, local_page_links, parse_index


def lint(corpus_dir: Path) -> tuple[int, list[str]]:
    wiki_dir = corpus_dir / "wiki"
    failures = []
    checks = []

    def record(condition: bool, message: str) -> None:
        checks.append(condition)
        if not condition:
            failures.append(message)

    index_path = wiki_dir / "index.md"
    record(index_path.is_file(), "index.md is missing")
    entries = []
    if index_path.is_file():
        try:
            entries = parse_index(index_path.read_text(encoding="utf-8"))
            record(bool(entries), "index.md has no page entries")
        except (OSError, ValueError) as error:
            record(False, f"index.md is invalid: {error}")

    raw_ids = []
    try:
        raw = json.loads((corpus_dir / "nhs.json").read_text(encoding="utf-8"))
        raw_ids = [document["id"] for document in raw]
        record(bool(raw_ids), "nhs.json has no guide page IDs")
    except (OSError, ValueError, KeyError, TypeError) as error:
        record(False, f"nhs.json is invalid: {error}")

    try:
        pages = load_pages(corpus_dir)
        page_ids = [page.id for page in pages]
        record(bool(pages), "no valid Wiki pages loaded")
        record(page_ids == raw_ids, "Wiki page IDs or order do not match nhs.json")
    except (OSError, ValueError) as error:
        pages = []
        record(False, f"Wiki pages are invalid: {error}")
        page_ids = []

    indexed_ids = [entry.page_id for entry in entries]
    record(len(indexed_ids) == len(set(indexed_ids)), "index.md contains duplicate page IDs")
    record(indexed_ids == raw_ids, "index.md pages do not match nhs.json")
    indexed_paths = {entry.path for entry in entries}
    actual_paths = {path.name for path in wiki_dir.glob("*.md") if path.name not in {"index.md", "log.md"}}
    record(actual_paths == indexed_paths, "index.md is missing pages or lists extra pages")
    page_by_id = {page.id: page for page in pages}
    record(all(entry.page_id in page_by_id and entry.section_count == len(page_by_id[entry.page_id].sections)
               for entry in entries), "index.md section counts do not match Wiki pages")

    for entry in entries:
        path = wiki_dir / entry.path
        if not path.is_file():
            continue
        try:
            markdown = path.read_text(encoding="utf-8")
            for target in local_page_links(markdown):
                resolved = (path.parent / target).resolve()
                if not resolved.is_relative_to(wiki_dir.resolve()) or not resolved.is_file():
                    failures.append(f"broken or unsafe page link: {path.name} -> {target}")
                    checks.append(False)
                else:
                    checks.append(True)
        except OSError as error:
            failures.append(f"cannot read page links from {path.name}: {error}")
            checks.append(False)

    health = round(100 * sum(checks) / len(checks)) if checks else 0
    return health, failures


def main() -> int:
    health, failures = lint(ROOT / "data" / "guides")
    print(f"Wiki health: {health}/100")
    for failure in failures:
        print(f"ERROR: {failure}")
    if failures:
        return 1
    print("Wiki lint: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
