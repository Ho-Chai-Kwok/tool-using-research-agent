"""Keyword search over a small, in-memory set of documents."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A text the agent can look up; the id is what an answer cites."""

    id: str
    title: str
    text: str


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def search_documents(
    query: str, documents: Sequence[Document], limit: int = 3
) -> tuple[Document, ...]:
    """Return up to `limit` documents that share a word with the query, best match first."""
    query_words = _words(query)
    matches = [query_words & _words(f"{doc.title} {doc.text}") for doc in documents]
    # A word found in many documents says little about any one of them, so it counts for less.
    frequency = Counter(word for words in matches for word in words)
    scores = [sum(1 / frequency[word] for word in words) for words in matches]
    # sorted() is stable, so documents with equal scores keep their original order.
    ranked = sorted(zip(scores, documents, strict=True), key=lambda pair: pair[0], reverse=True)
    return tuple(doc for score, doc in ranked if score > 0)[:limit]
