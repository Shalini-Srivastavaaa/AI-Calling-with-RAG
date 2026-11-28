"""Add documents from the command line:  python -m rag.ingest sample_docs/clinic_faq.md [--assistant 1]"""
import argparse
import os

from dotenv import load_dotenv

from rag.knowledge_base import KnowledgeBase, extract_text

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Add documents to the knowledge base")
    parser.add_argument("paths", nargs="+", help=".pdf / .txt / .md files")
    parser.add_argument("--assistant", type=int, default=None, help="Assistant id (omit = all assistants)")
    args = parser.parse_args()

    kb = KnowledgeBase()
    for path in args.paths:
        with open(path, "rb") as f:
            text = extract_text(os.path.basename(path), f.read())
        doc_id, n = kb.add_document(os.path.basename(path), text, args.assistant)
        print(f"{path}: {n} chunks (doc {doc_id})")


if __name__ == "__main__":
    main()
