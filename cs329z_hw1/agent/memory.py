"""Persistent, directory-scoped storage for user facts."""

import json
import re
from pathlib import Path
from time import time_ns
from uuid import uuid4


_WORD = re.compile(r"[^\W_]+")
_COMMON_WORDS = {"a", "an", "about", "and", "for", "i", "is", "my", "of", "on", "the", "to", "user", "what", "which"}
_MAX_RESULTS = 5
_USER_FIELD = re.compile(
    r"^(?:(?:correction|update)\s*:\s*)?"
    r"(?:my|(?:the\s+)?user['’]s)\s+"
    r"(?P<field>[a-z][a-z0-9 _-]{0,60}?)\s+(?:is(?:\s+now)?|=)\s+\S",
    re.IGNORECASE,
)
_FIELD_ALIASES = {
    "employee id": "employee number",
    "cost center code": "cost center",
}


def _terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _COMMON_WORDS


def _fact_key(fact: str) -> str | None:
    """Recognize a named user field with one current value."""
    match = _USER_FIELD.match(fact)
    if match is None:
        return None
    field = " ".join(_WORD.findall(match["field"].casefold())).removeprefix("current ")
    return _FIELD_ALIASES.get(field, field)


class MemoryStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def remember(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            raise ValueError("The fact to remember must not be blank.")

        self._directory.mkdir(parents=True, exist_ok=True)
        name = f"fact-{time_ns():020d}-{uuid4().hex}"
        temporary = self._directory / f"{name}.tmp"
        destination = self._directory / f"{name}.json"
        record = {"fact": fact}
        key = _fact_key(fact)
        if key is not None:
            record["key"] = key
            for path, previous in self._records():
                if self._record_key(previous) == key:
                    record["supersedes"] = path.name
                    break
        try:
            temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return "Saved to persistent memory."

    def recall(self, query: str) -> str:
        facts = self.matching_facts(query)
        if not facts:
            return "No matching facts in persistent memory."
        return "Stored facts (newest first):\n" + "\n".join(f"- {fact}" for fact in facts)

    def matching_facts(self, query: str) -> list[str]:
        query_terms = _terms(query)
        if not query_terms:
            return []

        matches = []
        seen = set()
        current_keys = set()
        for path, record in self._records():
            fact = record["fact"]
            key = self._record_key(record)
            if key is not None:
                if key in current_keys:
                    continue
                current_keys.add(key)
            canonical = " ".join(fact.casefold().split())
            if canonical in seen:
                continue
            seen.add(canonical)
            overlap = len(query_terms & _terms(fact))
            if overlap:
                matches.append((overlap, path.name, fact))
        selected = sorted(matches, reverse=True)[:_MAX_RESULTS]
        newest_first = sorted(selected, key=lambda record: record[1], reverse=True)
        return [fact for _, _, fact in newest_first]

    def _records(self):
        for path in sorted(self._directory.glob("fact-*.json"), reverse=True):
            yield path, json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _record_key(record: dict[str, str]) -> str | None:
        # Older records only contain the fact, so derive their key on read.
        return record.get("key") or _fact_key(record["fact"])
