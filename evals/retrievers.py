"""Retrieval strategies under test. vector and hybrid call the real KnowledgeBase.search the agent uses."""
import tempfile
from typing import List, Tuple

from rag.hybrid import BM25, tokenize  # noqa: F401  (tokenize is re-exported for the tests and fake embedder)
from rag.knowledge_base import KnowledgeBase


class VectorRetriever:
    """Vector search only - what the agent did before hybrid search."""
    name = "vector"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def retrieve(self, query: str, k: int) -> List[str]:
        return [r["text"] for r in self.kb.search(query, k=k, mode="vector")]


class BM25Retriever:
    """Keyword search only (a baseline; it cannot match across languages)."""
    name = "bm25"

    def __init__(self, kb: KnowledgeBase):
        self.texts = [c["text"] for c in kb.all_chunks()]
        self.bm25 = BM25(self.texts)

    def retrieve(self, query: str, k: int) -> List[str]:
        return [self.texts[i] for i, _ in self.bm25.top(query, k)]


class HybridRetriever:
    """The agent's production search: vector + keyword merged with Reciprocal Rank Fusion."""
    name = "hybrid"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def retrieve(self, query: str, k: int) -> List[str]:
        return [r["text"] for r in self.kb.search(query, k=k, mode="hybrid")]


RETRIEVERS = {"vector": VectorRetriever, "bm25": BM25Retriever, "hybrid": HybridRetriever}


def build_kb(docs: List[Tuple[str, str]], embed_fn, chunk_size: int = 400) -> KnowledgeBase:
    """Index (name, text) documents into a throwaway knowledge base."""
    kb = KnowledgeBase(tempfile.mkdtemp(prefix="eval_kb_"), embed_fn=embed_fn)
    for name, text in docs:
        kb.add_document(name, text, chunk_size=chunk_size, overlap=chunk_size // 8)
    return kb
