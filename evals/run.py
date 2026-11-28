"""Run the evals.

    python -m evals.run                               # retrieval only (local embeddings: free, no API key)
    python -m evals.run --suite all                   # + answer quality, abstention and Ragas (needs GOOGLE_API_KEY)
    python -m evals.run --chunk-sizes 200,400,1200    # ablation over chunk size (re-embeds the corpus per size)
    python -m evals.run --embedder fake               # offline smoke test with a fake embedder (never published)
    python -m evals.run --embedder gemini --languages en,hi,hinglish   # Gemini embeddings incl. Hindi questions

Embeddings are cached in evals/.cache, so a re-run (or a run that stopped on a quota error) only pays for what
it has not embedded yet. Results are written to evals/results/latest.json; see evals/report.py for the tables.
"""
import argparse
import datetime
import json
import os
import platform
import sys
import time

from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evals.dataset import GOLDEN_PATH, HELDOUT_PATH, load_examples, load_faq_text  # noqa: E402
from evals.embedding_cache import CachedEmbedder  # noqa: E402
from evals.metrics import KS, first_relevant_rank, summarize, summarize_groups  # noqa: E402
from evals.retrievers import RETRIEVERS, build_kb  # noqa: E402
from evals.synthetic import build_text  # noqa: E402

load_dotenv()
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")


def evaluate_retrieval(retriever, examples, depth=max(KS)):
    rows, failures = [], []
    for ex in examples:
        if not ex.answerable:
            continue
        chunks = retriever.retrieve(ex.question, depth)
        rank = first_relevant_rank(chunks, ex.evidence)
        rows.append({"id": ex.id, "kind": ex.kind, "lang": ex.lang, "rank": rank})
        if rank is None or rank > 3:
            failures.append({"id": ex.id, "question": ex.question, "evidence": ex.evidence, "rank": rank,
                             "top_chunk": (chunks[0][:200] if chunks else None)})
    return {"metrics": summarize(rows), "by_group": summarize_groups(rows), "failures": failures}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=["retrieval", "answers", "all"], default="retrieval")
    p.add_argument("--ragas", action="store_true", help="also compute Ragas metrics (always on for --suite all)")
    p.add_argument("--variants", default="vector,bm25,hybrid", help="comma list of: " + ", ".join(RETRIEVERS))
    p.add_argument("--chunk-sizes", default="400", help="comma list, e.g. 200,400,1200 (400 = what the agent uses)")
    p.add_argument("--corpus-mb", type=float, default=1.0,
                   help="size of synthetic distractor text added to the FAQ (0 = FAQ only, no needle questions)")
    p.add_argument("--heldout", action="store_true", help="use the held-out questions instead of the golden set")
    p.add_argument("--seed", type=int, default=42, help="seed of the synthetic handbook")
    p.add_argument("--embedder", choices=["local", "gemini", "fake"], default=None,
                   help="default: EMBEDDING_PROVIDER from .env (local unless set), i.e. what the agent uses")
    p.add_argument("--languages", default="en",
                   help="question languages to include, comma list of en,hi,hinglish (the local model is English only)")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--answers-retriever", default="vector", help="retriever whose results feed the answer eval")
    p.add_argument("--k", type=int, default=5, help="chunks given to the answering model (the agent uses 5)")
    p.add_argument("--model", default=None, help="answering model; default: the GEMINI_TEXT_MODELS fallback list")
    p.add_argument("--judge-model", default=None, help="judge model; default: same list as --model")
    p.add_argument("--rpm", type=int, default=0, help="cap on model calls per minute (free tier: try 8)")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def run(args, llm=None, judge_llm=None, ragas_llm=None, log=print):
    """Returns the results dict. llm / judge_llm / ragas_llm can be injected (used by the tests)."""
    smoke = args.embedder == "fake"
    from rag import knowledge_base as kbmod
    if smoke:
        from evals.fake_embed import fake_embed as base_embed
        label, tag = "fake-bow (SMOKE TEST - not real results)", "fake"
    elif (args.embedder or kbmod.EMBEDDING_PROVIDER) == "local":
        base_embed = kbmod.local_embed
        label = f"local {kbmod.LOCAL_EMBEDDING_MODEL}"
        tag = f"local|{kbmod.LOCAL_EMBEDDING_MODEL}"
    else:
        if not os.getenv("GOOGLE_API_KEY"):
            sys.exit("GOOGLE_API_KEY is not set (put it in .env), or use --embedder fake for an offline smoke test")
        base_embed = kbmod.gemini_embed
        label = f"{kbmod.EMBEDDING_MODEL} ({kbmod.EMBEDDING_DIMENSIONS} dims)"
        tag = f"{kbmod.EMBEDDING_MODEL}|{kbmod.EMBEDDING_DIMENSIONS}"
    cache_path = None if args.no_cache else os.path.join(CACHE_DIR, f"embeddings-{tag.replace('|', '-').replace('/', '_')}.npz")
    embedder = CachedEmbedder(base_embed, cache_path, tag)

    with_needles = args.corpus_mb > 0
    languages = {l.strip() for l in (getattr(args, "languages", None) or "en,hi,hinglish").split(",") if l.strip()}
    path = HELDOUT_PATH if getattr(args, "heldout", False) else GOLDEN_PATH
    examples = [e for e in load_examples(with_needles, path) if e.lang in languages]
    docs = [("clinic_faq.md", load_faq_text())]
    if with_needles:
        docs.append(("handbook.txt", build_text(args.corpus_mb, getattr(args, "seed", 42))))
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in RETRIEVERS]
    if unknown:
        sys.exit(f"unknown retriever(s): {', '.join(unknown)}")
    sizes = [int(s) for s in args.chunk_sizes.split(",")]

    results = {"meta": {
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "embedder": label, "smoke": smoke,
        "corpus_mb": args.corpus_mb, "chunk_sizes": sizes, "languages": sorted(languages), "n_questions": len(examples),
        "n_answerable": sum(1 for e in examples if e.answerable), "k_answers": args.k,
        "python": platform.python_version()}, "retrieval": {}, "answers": None, "ragas": None}
    kbs = {}
    started = time.time()
    try:
        for size in sizes:
            log(f"Indexing corpus at chunk size {size} ...")
            kb = build_kb(docs, embedder, size)
            kbs[size] = kb
            results["meta"].setdefault("n_chunks", {})[str(size)] = len(kb.all_chunks())
            for name in variants:
                log(f"  retrieval eval: {name}@{size}")
                results["retrieval"][f"{name}@{size}"] = {
                    "retriever": name, "chunk_size": size, **evaluate_retrieval(RETRIEVERS[name](kb), examples)}

        if args.suite in ("answers", "all"):
            from evals.llm import GeminiClient
            from evals.rag_eval import evaluate_answers
            llm = llm or GeminiClient(args.model, rpm=args.rpm)
            judge_llm = judge_llm or GeminiClient(args.judge_model, rpm=args.rpm)
            size = sizes[0]
            retriever = RETRIEVERS[args.answers_retriever](kbs[size])
            log(f"Answer eval: {args.answers_retriever}@{size}, top-{args.k}, {len(examples)} questions")
            records, summary = evaluate_answers(llm, judge_llm, retriever, examples, k=args.k, log=log)
            used = lambda c: ", ".join(sorted(getattr(c, "used", {}))) or "auto"  # noqa: E731
            results["answers"] = {"retriever": f"{args.answers_retriever}@{size}", "model": used(llm),
                                  "judge_model": used(judge_llm), "summary": summary, "records": records}
            if args.suite == "all" or args.ragas:
                from evals.ragas_eval import make_llm, run_ragas
                log("Ragas metrics ...")
                from rag.gemini import TEXT_MODELS
                results["ragas"] = run_ragas(records, ragas_llm or make_llm(args.judge_model or TEXT_MODELS[0],
                                                                            os.environ["GOOGLE_API_KEY"]))
    finally:
        embedder.save()  # keep what was embedded even if a quota error stopped the run
    results["meta"]["embedding_cache"] = {"hits": embedder.hits, "new_embeddings": embedder.misses}
    results["meta"]["seconds"] = round(time.time() - started, 1)

    out = args.out or os.path.join(RESULTS_DIR, "latest-smoke.json" if smoke else "latest.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"Saved {out}")
    return results


if __name__ == "__main__":
    from rag.knowledge_base import EmbeddingQuotaExceeded
    try:
        run(parse_args())
    except EmbeddingQuotaExceeded as exc:
        sys.exit(f"\n{exc}\nEmbeddings finished so far are saved in evals/.cache; re-run the same command to continue "
                 "(a smaller --corpus-mb needs fewer embeddings).")
