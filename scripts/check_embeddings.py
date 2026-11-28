"""Check the knowledge-base search with the real embedding model and time it.

    python scripts/check_embeddings.py

Indexes sample_docs/clinic_faq.md into a throwaway store (your knowledge_store/ is not touched), asks a few
questions and prints the best passage for each with how long the search took. Uses EMBEDDING_PROVIDER from .env
(local by default: downloads BAAI/bge-small-en-v1.5, about 67 MB, into models/ on the first run).
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from rag import knowledge_base as kbmod  # noqa: E402

QUESTIONS = [
    "What are your opening hours?",
    "How much does it cost to see a specialist?",
    "Is parking free?",
    "I need a skin doctor",
    "Do you do dental implants?",  # not in the document: the top passage should be unrelated
]


def main():
    print(f"Embedding: {kbmod.embedding_label()}  |  search mode: {kbmod.SEARCH_MODE}")
    started = time.perf_counter()
    kbmod.warm_up_embeddings()
    print(f"Model ready in {time.perf_counter() - started:.1f} s (the agent does this once, before calls)\n")

    kb = kbmod.KnowledgeBase(tempfile.mkdtemp(prefix="kb_check_"))
    faq = os.path.join(os.path.dirname(__file__), "..", "sample_docs", "clinic_faq.md")
    with open(faq, encoding="utf-8") as f:
        started = time.perf_counter()
        _, n = kb.add_document("clinic_faq.md", f.read())
    print(f"Indexed clinic_faq.md: {n} chunks in {time.perf_counter() - started:.2f} s\n")
    kb.warm_up()

    times = []
    for q in QUESTIONS:
        started = time.perf_counter()
        top = kb.search(q, k=1)[0]
        times.append((time.perf_counter() - started) * 1000)
        snippet = " ".join(top["text"].split())[:110]
        print(f"Q: {q}\n   {times[-1]:.0f} ms  ->  {snippet}...\n")
    print(f"Search time: median {sorted(times)[len(times) // 2]:.0f} ms, max {max(times):.0f} ms per question")


if __name__ == "__main__":
    main()
