"""In-memory BM25 index over document positions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p

from cs329z_hw1.tokenizer import tokenize


_K1 = 1.5
_B = 0.75


@dataclass
class BM25Index:
    postings: dict[str, list[tuple[int, int]]]
    length_norms: list[float]


def build_index(docs: list[str]) -> BM25Index:
    """Build term postings and cache the length term of the BM25 denominator."""
    postings = defaultdict(list)
    lengths = []
    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        lengths.append(len(tokens))
        for term, frequency in Counter(tokens).items():
            postings[term].append((doc_id, frequency))

    total_tokens = sum(lengths)
    if not total_tokens:
        # There are no postings to score, but preserve the document count.
        return BM25Index({}, [0.0] * len(lengths))

    average_length = total_tokens / len(lengths)
    length_norms = [_K1 * (1 - _B + _B * length / average_length) for length in lengths]
    return BM25Index(dict(postings), length_norms)


def search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """Score only matching postings and break ties by document position."""
    if k <= 0:
        return []

    scores = defaultdict(float)
    document_count = len(index.length_norms)
    for term in sorted(set(tokenize(query))):
        matches = index.postings.get(term)
        if not matches:
            continue
        frequency = len(matches)
        idf = log1p((document_count - frequency + 0.5) / (frequency + 0.5))
        for doc_id, term_frequency in matches:
            scores[doc_id] += (
                idf * term_frequency * (_K1 + 1)
                / (term_frequency + index.length_norms[doc_id])
            )

    return nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
