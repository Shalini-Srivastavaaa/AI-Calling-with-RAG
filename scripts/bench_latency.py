"""Latency benchmark for the knowledge-base search the agent runs on a call.

    python scripts/bench_latency.py                                   # 1 MB corpus, 300 queries, 1/5/10/20 concurrent calls
    python scripts/bench_latency.py --corpus-mb 1,5 --concurrency 1,5,10,20,40

What it measures (all on this machine, nothing hard-coded):
  * model load time          loading the local embedding model (and whether it had to be downloaded first)
  * query embedding          turning a question into a vector
  * keyword search           BM25 over every chunk
  * vector search            cosine similarity over every chunk + ranking, given the query vector
  * full search              KnowledgeBase.search(), exactly what the agent's tool calls (hybrid mode)
  * concurrency              N simultaneous "calls", each searching through asyncio.to_thread like the agent does

It does NOT measure telephony, the Gemini realtime model, or the tool-call round trip inside the model:
see docs/EVALUATION.md, and the per-turn latency the agent records on live calls.
It builds a throwaway knowledge base in a temp folder; knowledge_store/ is never touched.
Results: evals/results/latency.json and evals/results/LATENCY.md.
"""
import argparse
import asyncio
import datetime
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from rag.latency import summarize  # noqa: E402

COMPONENTS = [("query_embedding", "Query embedding"), ("keyword_search", "Keyword search (BM25)"),
              ("vector_search", "Vector search (matrix + ranking)"), ("full_search", "Full KnowledgeBase.search (hybrid)")]
MIN_QUERIES = 200


# ------------------------------------------------------------------------------------------ machine
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _pkg(name):
    try:
        return metadata.version(name)
    except Exception:
        return "not installed"


def machine_info():
    """What the numbers were measured on. Anything that cannot be read is reported as 'unknown', never guessed."""
    system = platform.system()
    cpu = ram = physical = None
    if system == "Darwin":
        cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _run(["sysctl", "-n", "hw.memsize"])
        ram = round(int(mem) / 1024 ** 3, 1) if mem and mem.isdigit() else None
        phys = _run(["sysctl", "-n", "hw.physicalcpu"])
        physical = int(phys) if phys and phys.isdigit() else None
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), None)
            with open("/proc/meminfo") as f:
                kb = next((int(line.split()[1]) for line in f if line.startswith("MemTotal")), None)
            ram = round(kb / 1024 ** 2, 1) if kb else None
        except OSError:
            pass
    cpu = cpu or platform.processor() or None
    try:
        import onnxruntime
        providers = onnxruntime.get_available_providers()
    except Exception:
        providers = "unknown (onnxruntime not importable)"
    return {
        "cpu": cpu or "unknown", "cores_logical": os.cpu_count() or "unknown", "cores_physical": physical or "unknown",
        "ram_gb": ram if ram is not None else "unknown", "os": platform.platform(), "python": platform.python_version(),
        "onnxruntime": _pkg("onnxruntime"), "onnxruntime_providers": providers, "fastembed": _pkg("fastembed"),
        "numpy": _pkg("numpy"),
        "load_average_at_start": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else "unknown",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "not set"),
        "in_container": os.path.exists("/.dockerenv"),
    }


# ------------------------------------------------------------------------------------------ queries
def sample_queries(questions, n, seed=42):
    """n queries made by cycling through the distinct questions, reshuffled each round (so repeats are spread out)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        round_ = list(questions)
        rng.shuffle(round_)
        out.extend(round_)
    return out[:n]


def english_questions(with_needles):
    from evals.dataset import load_examples
    seen, out = set(), []
    for ex in load_examples(with_needles):
        if ex.lang == "en" and ex.question not in seen:
            seen.add(ex.question)
            out.append(ex.question)
    return out


# ------------------------------------------------------------------------------------------ measuring
def _ms(fn, *args):
    start = time.perf_counter_ns()
    result = fn(*args)
    return (time.perf_counter_ns() - start) / 1e6, result


def measure_components(embed, keyword, vector, full, queries, warmup_queries=()):
    """Time each step for every query (paired, so the steps can be compared). embed(q) -> vector;
    keyword(q); vector(query_vector); full(q). Warm-up queries run first and are not recorded."""
    for q in warmup_queries:
        vector(embed(q))
        keyword(q)
        full(q)
    samples = {name: [] for name, _ in COMPONENTS}
    for q in queries:
        t, qv = _ms(embed, q)
        samples["query_embedding"].append(t)
        samples["keyword_search"].append(_ms(keyword, q)[0])
        samples["vector_search"].append(_ms(vector, qv)[0])
        samples["full_search"].append(_ms(full, q)[0])
    return samples


def jitter_ms(rng, think_ms):
    """One pause between a caller's questions: 0.5x to 1.5x think_ms (mean think_ms), so callers drift apart."""
    return rng.uniform(0.5, 1.5) * think_ms


async def run_concurrency(search, questions, calls, per_call, think_ms=0, seed=42):
    """`calls` simultaneous calls; each performs `per_call` searches one after another through asyncio.to_thread
    (as the agent's search tool does). With think_ms > 0 each call starts at a random moment within the first
    think_ms and pauses a random 0.5x-1.5x think_ms between questions: callers must not all search in the same
    instant, which a fixed pause would cause (that is a burst test, not a realistic one)."""
    latencies = []

    async def one_call(i):
        rng = random.Random(seed * 1000 + i)
        if think_ms:
            await asyncio.sleep(rng.uniform(0, think_ms) / 1000)
        for q in sample_queries(questions, per_call, seed + i):
            start = time.perf_counter_ns()
            await asyncio.to_thread(search, q)
            latencies.append((time.perf_counter_ns() - start) / 1e6)
            if think_ms:
                await asyncio.sleep(jitter_ms(rng, think_ms) / 1000)

    started = time.perf_counter()
    await asyncio.gather(*[one_call(i) for i in range(calls)])
    wall = time.perf_counter() - started
    workers = getattr(asyncio.get_running_loop()._default_executor, "_max_workers", None)  # None until first use
    return {"calls": calls, "queries": len(latencies), "wall_s": round(wall, 3),
            "throughput_qps": round(len(latencies) / wall, 1) if wall > 0 else None,
            "executor_threads": workers, "latency_ms": summarize(latencies)}


# ------------------------------------------------------------------------------------------ the real thing
def measure_model_load():
    import rag.knowledge_base as kb
    if kb.EMBEDDING_PROVIDER != "local":
        return {"provider": kb.EMBEDDING_PROVIDER, "note": "not applicable: embeddings come from an API, no local model is loaded"}
    model_dir = os.path.abspath(kb.LOCAL_MODEL_DIR)
    was_cached = os.path.isdir(model_dir) and any(os.scandir(model_dir))
    first, model = _ms(kb.load_local_model)
    inner = getattr(model, "model", None)  # fastembed's ONNX wrapper; these attributes are read defensively
    session = getattr(inner, "model", None)
    providers = session.get_providers() if hasattr(session, "get_providers") else "unknown"
    desc = getattr(inner, "model_description", None)
    variant = f"{desc.sources.hf} ({desc.model_file})" if desc is not None and getattr(desc, "sources", None) else "unknown"
    from fastembed import TextEmbedding
    reload_ms, _ = _ms(lambda: TextEmbedding(kb.LOCAL_EMBEDDING_MODEL, cache_dir=kb.LOCAL_MODEL_DIR))
    first_query_ms, _ = _ms(kb.local_embed, ["What are your opening hours?"], "retrieval_query")
    return {"provider": "local", "model": kb.LOCAL_EMBEDDING_MODEL, "model_dir": model_dir,
            "files_already_on_disk": was_cached, "model_variant_loaded": variant, "session_providers_used": providers,
            "first_load_ms": round(first, 1),
            "first_load_includes_download": not was_cached,
            "reload_from_disk_ms": round(reload_ms, 1),
            "first_query_after_load_ms": round(first_query_ms, 1)}


def bench_corpus(corpus_mb, args, log=print):
    import numpy as np
    from evals.dataset import load_faq_text
    from evals.synthetic import build_text
    from rag.hybrid import BM25
    from rag.knowledge_base import SEARCH_DEPTH, KnowledgeBase

    store = tempfile.mkdtemp(prefix="bench_kb_")  # throwaway: knowledge_store/ is never touched
    try:
        writer = KnowledgeBase(store)
        docs = [("clinic_faq.md", load_faq_text()), ("handbook.txt", build_text(corpus_mb))]
        log(f"[{corpus_mb} MB] indexing ...")
        started = time.perf_counter()
        for name, text in docs:
            writer.add_document(name, text)
        index_s = time.perf_counter() - started
        n_chunks = len(writer.all_chunks())

        agent_kb = KnowledgeBase(store)  # a second instance, like the agent process opening the same folder
        load_ms, _ = _ms(agent_kb.warm_up)  # read the index from disk + build the keyword index
        agent_kb.search("warm up", k=3)
        chunks = agent_kb.all_chunks()
        bm25 = BM25([c["text"] for c in chunks])
        matrix = agent_kb._embeddings

        def embed(q):
            return agent_kb._normalize(agent_kb.embed_fn([q], "retrieval_query"))[0]

        def vector(qv):
            return np.argsort(-(matrix @ qv))[:SEARCH_DEPTH]

        questions = english_questions(with_needles=True)
        queries = sample_queries(questions, args.queries, args.seed)
        warm = sample_queries(questions, args.warmup, args.seed + 1)
        log(f"[{corpus_mb} MB] {n_chunks:,} chunks; timing {len(queries)} queries (+{len(warm)} warm-up) ...")
        samples = measure_components(embed, lambda q: bm25.top(q, SEARCH_DEPTH), vector,
                                     lambda q: agent_kb.search(q, k=3), queries, warm)
        out = {"corpus_mb": corpus_mb, "chunks": n_chunks, "distinct_questions": len(questions),
               "queries": len(queries), "warmup_queries": len(warm),
               "indexing": {"seconds": round(index_s, 2), "chunks_per_s": round(n_chunks / index_s, 1)},
               "reader_open_and_keyword_index_ms": round(load_ms, 1),
               "components": {name: summarize(vals) for name, vals in samples.items()}, "concurrency": []}
        for level in args.concurrency:
            log(f"[{corpus_mb} MB] {level} simultaneous call(s) x {args.per_call} searches ...")
            out["concurrency"].append(asyncio.run(run_concurrency(
                lambda q: agent_kb.search(q, k=3), questions, level, args.per_call, args.think_ms, args.seed)))
        return out
    finally:
        shutil.rmtree(store, ignore_errors=True)


# ------------------------------------------------------------------------------------------ reporting
def _fmt(v):
    return "n/a" if v is None else (f"{v:,.1f}" if isinstance(v, float) else str(v))


def render_text(results):
    lines = [f"Latency benchmark - {results['generated']}" + (f" - {results['run_label']}" if results.get("run_label") else ""), ""]
    m = results["machine"]
    lines += [f"Machine: {m['cpu']} | {m['cores_logical']} logical cores | {m['ram_gb']} GB RAM | {m['os']} | "
              f"Python {m['python']} | onnxruntime {m['onnxruntime']}", ""]
    ml = results["model_load"]
    if "first_load_ms" in ml:
        lines.append(f"Model: {ml.get('model_variant_loaded', 'unknown')} on {ml.get('session_providers_used', 'unknown')}")
        lines.append(f"Model load: {ml['first_load_ms']:,.0f} ms first load" +
                     (" (includes download)" if ml["first_load_includes_download"] else " (files already on disk)") +
                     f", {ml['reload_from_disk_ms']:,.0f} ms fresh reload from disk, first query after load {ml['first_query_after_load_ms']:,.0f} ms")
    else:
        lines.append(f"Model load: {ml['note']}")
    for c in results["corpora"]:
        lines += ["", f"=== corpus {c['corpus_mb']} MB: {c['chunks']:,} chunks, {c['queries']} queries over {c['distinct_questions']} English questions "
                      f"(+{c['warmup_queries']} warm-up) ===",
                  f"indexing {c['indexing']['seconds']} s ({c['indexing']['chunks_per_s']} chunks/s); "
                  f"open index + build keyword index {c['reader_open_and_keyword_index_ms']} ms", "",
                  f"{'step (ms)':38s}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}{'mean':>9}"]
        for key, label in COMPONENTS:
            s = c["components"][key]
            lines.append(f"{label:38s}" + "".join(f"{_fmt(s[k]):>9}" for k in ("p50", "p95", "p99", "max", "mean")))
        lines += ["", f"{'simultaneous calls':20s}{'queries':>9}{'qps':>9}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}{'max ms':>9}"]
        for lv in c["concurrency"]:
            s = lv["latency_ms"]
            lines.append(f"{lv['calls']:<20d}{lv['queries']:>9}{_fmt(lv['throughput_qps']):>9}" +
                         "".join(f"{_fmt(s[k]):>9}" for k in ("p50", "p95", "p99", "max")))
    lines += ["", "Not measured here: telephony, the Gemini realtime model, the tool-call round trip inside the model."]
    return "\n".join(lines)


def render_markdown(results, level=0, title=True):
    m, a, ml = results["machine"], results["args"], results["model_load"]
    md = [f"# Search latency benchmark", "", f"_Generated {results['generated']} by `scripts/bench_latency.py`. "
          "Every number below was measured on the machine described here; nothing is estimated._", ""]
    if results.get("fewer_queries_than_minimum"):
        md += [f"> **Fewer than {MIN_QUERIES} queries were used (`--allow-fewer-queries`); percentiles are not reliable.**", ""]
    md += ["## Machine", "", "| | |", "|---|---|",
           f"| CPU | {m['cpu']} |", f"| Cores | {m['cores_logical']} logical, {m['cores_physical']} physical |",
           f"| RAM | {m['ram_gb']} GB |", f"| OS | {m['os']} |", f"| Python | {m['python']} |",
           f"| onnxruntime | {m['onnxruntime']} (providers: {m['onnxruntime_providers']}) |",
           f"| fastembed / numpy | {m['fastembed']} / {m['numpy']} |",
           f"| Embedding | {a['embedding']} |", f"| Search mode | {a['search_mode']} |",
           f"| Load average at start | {m['load_average_at_start']} |", f"| OMP_NUM_THREADS | {m['OMP_NUM_THREADS']} |",
           f"| Inside a container | {'yes' if m.get('in_container') else 'no'} |"]
    if results.get("note"):
        md.append(f"| Note | {results['note']} |")
    md += ["", "## Model load", ""]
    if "first_load_ms" in ml:
        md += ["| | ms |", "|---|---|",
               f"| First load in this process ({'downloaded first' if ml['first_load_includes_download'] else 'files already on disk'}) | {ml['first_load_ms']:,.0f} |",
               f"| Fresh reload from disk | {ml['reload_from_disk_ms']:,.0f} |",
               f"| Model files actually loaded | {ml.get('model_variant_loaded', 'unknown')} |",
               f"| ONNX providers the session really uses | {ml.get('session_providers_used', 'unknown')} |",
               f"| First query after loading (ONNX warm-up) | {ml['first_query_after_load_ms']:,.0f} |", "",
               "The agent loads the model once per worker process (`prewarm`), before it takes calls, so this is not paid during a call."]
    else:
        md += [ml["note"]]
    for c in results["corpora"]:
        md += ["", f"## Corpus {c['corpus_mb']} MB ({c['chunks']:,} chunks)", "",
               f"{c['queries']} queries (after {c['warmup_queries']} warm-up) drawn from {c['distinct_questions']} distinct English questions "
               f"(`evals/data/clinic_golden.jsonl` plus the synthetic handbook's questions), reshuffled each round. "
               f"Indexing took {c['indexing']['seconds']} s ({c['indexing']['chunks_per_s']} chunks/s); opening the index from disk and building the "
               f"keyword index took {c['reader_open_and_keyword_index_ms']} ms (done in the background when a call starts).", "",
               "### Per step (milliseconds)", "", "| Step | p50 | p95 | p99 | max | mean |", "|---|---|---|---|---|---|"]
        for key, label in COMPONENTS:
            s = c["components"][key]
            md.append(f"| {label} | " + " | ".join(_fmt(s[k]) for k in ("p50", "p95", "p99", "max", "mean")) + " |")
        md += ["", f"### Simultaneous calls ({a['per_call']} searches per call, {a['think_ms']} ms pause between questions)", "",
               "| Calls | Queries | Throughput (queries/s) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |", "|---|---|---|---|---|---|---|"]
        for lv in c["concurrency"]:
            s = lv["latency_ms"]
            md.append(f"| {lv['calls']} | {lv['queries']} | {_fmt(lv['throughput_qps'])} | " +
                      " | ".join(_fmt(s[k]) for k in ("p50", "p95", "p99", "max")) + " |")
        pacing = ("Each simulated call asks its next question the moment the previous answer returns, which is far busier than a "
                  "real caller, so treat this as a stress test. " if not a["think_ms"] else
                  f"Each simulated call starts at a random moment within the first {a['think_ms']} ms and then pauses a random "
                  f"0.5x-1.5x {a['think_ms']} ms (average {a['think_ms']} ms) between questions, so callers do not search in lock-step. "
                  "Queries per second therefore track how many callers there are, not how fast the machine is. ")
        md += ["", pacing +
               f"Searches run through `asyncio.to_thread`, as in the agent, so at most {c['concurrency'][0]['executor_threads'] if c['concurrency'] else 'n/a'} "
               "run at the same time and the rest wait in the executor's queue (that wait is included in the latency)."]
    md += ["", "## What this does not measure", "",
           "- Telephony and network between the caller and LiveKit.", "- The Gemini realtime model (speech understanding, deciding to call the tool, speaking).",
           "- The round trip of the tool call through the model. The agent records per-turn timings on live calls instead (see docs/EVALUATION.md).",
           "- Other load on this machine (see the load average above), and the first call after a cold start of the agent process."]
    text = "\n".join(md) + "\n"
    if not title:  # drop the "# title" line
        text = re.sub(r"\A# [^\n]*\n\n", "", text)
    if level:  # nest the headings under a section of a bigger report
        text = re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + level) + " ", text, flags=re.M)
    return text


def default_label(results):
    think = results["args"].get("think_ms", 0)
    return "stress test (no pause between questions)" if not think else f"realistic ({think / 1000:g} s think time)"


def collect_runs(out_dir):
    """Every saved run in out_dir: latency.json first, then latency-*.json in name order."""
    import glob
    paths = [os.path.join(out_dir, "latency.json")] + sorted(glob.glob(os.path.join(out_dir, "latency-*.json")))
    runs = []
    for path in paths:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            run.setdefault("run_label", default_label(run))
            runs.append(run)
    return runs


def render_report(runs):
    """One Markdown document with a section per run (stress test, realistic pacing, ...)."""
    md = ["# Search latency benchmark", "",
          "Each section below is one run of `scripts/bench_latency.py`. Every number was measured on the machine "
          "described in that section; nothing is estimated. Runs differ in how callers behave: the stress test asks the next "
          "question immediately, the realistic run pauses between questions like a person.", ""]
    for run in runs:
        md += [f"## Run: {run['run_label']}", "", render_markdown(run, level=1, title=False)]
    return "\n".join(md) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-mb", default="1", help="comma list of synthetic corpus sizes, e.g. 1,5")
    p.add_argument("--queries", type=int, default=300, help=f"queries per corpus (minimum {MIN_QUERIES})")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--concurrency", default="1,5,10,20", help="comma list of simultaneous call counts")
    p.add_argument("--per-call", type=int, default=50, help="searches each simulated call performs")
    p.add_argument("--think-ms", type=int, default=0,
                   help="average pause between a call's questions, randomised 0.5x-1.5x per pause (0 = back to back)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "evals", "results"))
    p.add_argument("--allow-fewer-queries", action="store_true", help="smoke testing only; flagged in the output")
    p.add_argument("--label", default=None, help="name of this run in the report (default: from --think-ms)")
    p.add_argument("--json-name", default="latency.json", help="results file; use latency-<name>.json for extra runs")
    p.add_argument("--note", default="", help="free text recorded with the run, e.g. what hardware a container runs on")
    args = p.parse_args(argv)
    args.corpus_mb = [float(x) for x in args.corpus_mb.split(",")]
    args.concurrency = [int(x) for x in args.concurrency.split(",")]
    if args.queries < MIN_QUERIES and not args.allow_fewer_queries:
        p.error(f"--queries must be at least {MIN_QUERIES} for meaningful p95/p99 (or pass --allow-fewer-queries)")
    return args


def main(argv=None, log=print):
    args = parse_args(argv)
    from rag import knowledge_base as kb
    log("Measuring model load ...")
    results = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": machine_info(),
        "args": {"queries": args.queries, "warmup": args.warmup, "per_call": args.per_call, "think_ms": args.think_ms,
                 "seed": args.seed, "concurrency": args.concurrency, "corpus_mb": args.corpus_mb,
                 "embedding": kb.embedding_label(), "search_mode": kb.SEARCH_MODE},
        "fewer_queries_than_minimum": args.queries < MIN_QUERIES,
        "run_label": args.label or default_label({"args": {"think_ms": args.think_ms}}), "note": args.note,
        "model_load": measure_model_load(), "corpora": [],
    }
    for mb in args.corpus_mb:
        results["corpora"].append(bench_corpus(mb, args, log))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, args.json_name), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "LATENCY.md"), "w", encoding="utf-8") as f:
        f.write(render_report(collect_runs(args.out_dir)))  # every saved run, not just this one
    log("\n" + render_text(results))
    log(f"\nWrote {os.path.join(args.out_dir, args.json_name)} and LATENCY.md (all saved runs)")
    return results


if __name__ == "__main__":
    main()
