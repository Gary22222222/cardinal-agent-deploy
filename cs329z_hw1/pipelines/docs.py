"""Search overlapping excerpts and read exact line windows."""

import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

from cs329z_hw1.pipelines.bm25 import BM25Index, build_index, search
from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import DocWindow, SearchResult


_SNIPPET_CHARS = 140 * CHARS_PER_TOKEN
_CHUNK_STEP = 400
_WINDOW_CHARS = 1200 * CHARS_PER_TOKEN
_MAX_WINDOW_CHARS = 1500 * CHARS_PER_TOKEN
_LEADING_WORD = re.compile(r"^[a-zA-Z0-9]+")
_TRAILING_WORD = re.compile(r"[a-zA-Z0-9]+$")
_EFFECTIVE = re.compile(r"^Effective:\s*(\d{4}-\d{2}-\d{2})", re.MULTILINE | re.IGNORECASE)
_REPLACES = re.compile(r"\b(?:replaces|supersedes|amends)\b", re.IGNORECASE)
_SECTION_REFERENCE = re.compile(r"\bsection\s+(\d+)\b", re.IGNORECASE)
_SECTION_HEADING = re.compile(r"^#{1,6}\s+(\d+)\.")


@dataclass
class _Document:
    title: str
    lines: list[str]


@dataclass
class _Excerpt:
    doc_id: str
    start_line: int
    text: str


@dataclass
class DocIndex:
    documents: dict[str, _Document]
    excerpts: list[_Excerpt]
    bm25: BM25Index
    revisions: dict[str, list[tuple[str, str, int, str | None]]]


class _SearchPointer(SearchResult):
    start_line: int


def _revision_links(docs: list[dict]) -> dict[str, list[tuple[str, str, int, str | None]]]:
    links = {}
    for target in docs:
        title = re.sub(r"\s+\(\d{4}\)$", "", target["title"]).casefold()
        previous_date = _EFFECTIVE.search(target["text"])
        matching_targets = [
            doc for doc in docs
            if re.sub(r"\s+\(\d{4}\)$", "", doc["title"]).casefold() == title
        ]
        for source in docs:
            if source["doc_id"] == target["doc_id"]:
                continue
            date = _EFFECTIVE.search(source["text"])
            if date is None:
                continue
            for line_number, line in enumerate(source["text"].splitlines(), 1):
                if title not in line.casefold() or not _REPLACES.search(line):
                    continue
                if len(matching_targets) > 1 and (
                    previous_date is None or previous_date[1] not in line
                ):
                    continue
                section = _SECTION_REFERENCE.search(line)
                links.setdefault(target["doc_id"], []).append(
                    (source["doc_id"], date[1], max(1, line_number - 3), section[1] if section else None)
                )
                break
    return links


def revision_notes(index: DocIndex, window: DocWindow) -> list[str]:
    """Point readers to explicitly linked updates for the sections they saw."""
    lines = index.documents[window["doc_id"]].lines
    sections = []
    for line_number, line in enumerate(lines[:window["end_line"]], 1):
        heading = _SECTION_HEADING.match(line)
        if heading:
            if line_number <= window["start_line"]:
                sections = [heading[1]]
            else:
                sections.append(heading[1])
    return [
        f"- {doc_id}, effective {date}, read from line {start_line}"
        + (f" (references section {section})." if section else ".")
        for doc_id, date, start_line, section in index.revisions.get(window["doc_id"], [])
        if section is None or section in sections
    ]


def build_doc_index(docs: list[dict]) -> DocIndex:
    documents = {}
    excerpts = []
    for doc in docs:
        doc_id, text = doc["doc_id"], doc["text"]
        documents[doc_id] = _Document(doc["title"], text.splitlines())
        line_ends = list(accumulate(map(len, text.splitlines(keepends=True))))
        for offset in range(0, len(text), _CHUNK_STEP):
            start = offset
            excerpt = text[offset:offset + _SNIPPET_CHARS]
            # A clipped boundary could create a token that is absent from the source.
            end = offset + len(excerpt)
            if end < len(text) and _LEADING_WORD.match(text[end]):
                excerpt = _TRAILING_WORD.sub("", excerpt)
            if offset and _LEADING_WORD.match(text[offset - 1]):
                trimmed = _LEADING_WORD.sub("", excerpt)
                start += len(excerpt) - len(trimmed)
                excerpt = trimmed
            snippet = excerpt.lstrip()
            if snippet:
                start += len(excerpt) - len(snippet)
                excerpts.append(_Excerpt(doc_id, bisect_right(line_ends, start) + 1, snippet.rstrip()))
            if end == len(text):
                break
    return DocIndex(documents, excerpts, build_index([item.text for item in excerpts]), _revision_links(docs))


def search_docs(index: DocIndex, query: str, k: int = 5) -> list[SearchResult]:
    if k <= 0:
        return []
    results = []
    seen = set()
    for position, _ in search(index.bm25, query, len(index.excerpts)):
        excerpt = index.excerpts[position]
        if excerpt.doc_id in seen:
            continue
        seen.add(excerpt.doc_id)
        pointer = _SearchPointer(
            doc_id=excerpt.doc_id,
            title=index.documents[excerpt.doc_id].title,
            snippet=excerpt.text,
            start_line=excerpt.start_line,
        )
        results.append(pointer)
        if len(results) == k:
            break
    return results


def read_doc(index: DocIndex, doc_id: str, start_line: int = 1) -> DocWindow:
    lines = index.documents[doc_id].lines
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"Line {start_line} is outside {doc_id} (1–{len(lines)}).")

    window_limit = max(_WINDOW_CHARS, min(_MAX_WINDOW_CHARS, len(lines[start_line - 1])))
    size = 0
    end_line = start_line - 1
    for line in lines[start_line - 1:]:
        new_size = size + len(line) + (end_line >= start_line)
        if new_size > window_limit:
            break
        size = new_size
        end_line += 1
    if end_line < start_line:
        raise ValueError(f"Line {start_line} exceeds the reading window.")
    return {
        "doc_id": doc_id,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": len(lines),
        "text": "\n".join(lines[start_line - 1:end_line]),
    }
