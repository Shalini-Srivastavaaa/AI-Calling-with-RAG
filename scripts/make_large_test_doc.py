"""Generate a large fictional clinic handbook to stress-test RAG.

    python scripts/make_large_test_doc.py --size-mb 5

Hidden in the text are a few unusual facts ("needles") that a model cannot guess. Upload the file in the
dashboard (Knowledge Base page), call the agent, and ask the printed questions: if it answers them
correctly, retrieval is finding the right passage inside a big document.
(For measured numbers instead of a manual check, see evals/ and `python -m evals.run`.)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evals.synthetic import NEEDLES, build_text  # noqa: E402
from rag.knowledge_base import EMBED_BATCH, chunk_text  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size-mb", type=float, default=5, help="approximate size of the file (default 5)")
    parser.add_argument("--out", default="sample_docs/large_test_doc.txt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    text = build_text(args.size_mb, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)

    chunks = len(chunk_text(text))
    questions_path = os.path.splitext(args.out)[0] + ".questions.txt"
    with open(questions_path, "w", encoding="utf-8") as f:
        for _, q, a in NEEDLES:
            f.write(f"Q: {q}\nA: {a}\n\n")

    print(f"Wrote {args.out}: {len(text) / 1024 / 1024:.1f} MB, about {chunks:,} chunks "
          f"(~{-(-chunks // EMBED_BATCH):,} embedding requests).")
    print(f"Questions and expected answers saved to {questions_path}\n")
    for _, q, a in NEEDLES:
        print(f"  Ask:      {q}\n  Expected: {a}\n")
    print("Also ask something that is NOT in the file; the agent should say it does not know.")


if __name__ == "__main__":
    main()
