"""Keyword search (BM25) used alongside vector search, so exact terms and paraphrases are both found.

Vector search is good at meaning ("skin specialist" ~ dermatology) but can miss exact strings such as codes,
names or numbers; BM25 is the opposite. The two rankings are merged with Reciprocal Rank Fusion in
KnowledgeBase.search. BM25 also keeps working when the embedding service is down or rate-limited.
"""
import math
import string
from collections import defaultdict
from typing import Dict, List, Tuple

_PUNCT = string.punctuation + "।“”‘’…"


def tokenize(text: str) -> List[str]:
    """Lowercase whitespace tokens with punctuation trimmed (keeps Devanagari words intact)."""
    return [t for t in (w.strip(_PUNCT) for w in text.lower().split()) if t]


class BM25:
    """Okapi BM25 over a list of documents (no dependencies). Immutable once built."""

    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len: List[int] = []
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for idx, doc in enumerate(docs):
            counts: Dict[str, int] = defaultdict(int)
            tokens = tokenize(doc)
            for t in tokens:
                counts[t] += 1
            self.doc_len.append(len(tokens))
            for t, c in counts.items():
                self.postings[t].append((idx, c))
        self.n = len(docs)
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0

    def top(self, query: str, n: int) -> List[Tuple[int, float]]:
        """(document index, score) for the n best matches; documents sharing no word with the query are omitted."""
        scores: Dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for idx, tf in posting:
                norm = 1 - self.b + self.b * self.doc_len[idx] / (self.avg_len or 1)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda kv: -kv[1])[:n]
