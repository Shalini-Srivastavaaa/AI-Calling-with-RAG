"""Turn results JSON into Markdown tables and (optionally) put them into the README.

    python -m evals.report                         # prints evals/results/latest.json as Markdown
    python -m evals.report --update-readme         # also rewrites the block between the EVAL_RESULTS markers
"""
import argparse
import json
import os
import sys

START, END = "<!-- EVAL_RESULTS_START -->", "<!-- EVAL_RESULTS_END -->"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
HERE = os.path.dirname(__file__)


def pct(v):
    return "n/a" if v is None else f"{100 * v:.0f}%"


def render(r: dict) -> str:
    m = r["meta"]
    lines = []
    if m.get("smoke"):
        lines += ["> **SMOKE TEST - fake embeddings. These numbers are meaningless and must not be published.**", ""]
    chunks = ", ".join(f"{s}: {n:,}" for s, n in m.get("n_chunks", {}).items())
    lines += [f"_Run {m['date']} - embeddings: {m['embedder']} - corpus: clinic FAQ + {m['corpus_mb']} MB synthetic handbook "
              f"({chunks} chunks by chunk size) - {m['n_questions']} questions ({m['n_answerable']} answerable)._", ""]

    lines += ["### Retrieval (does the right passage come back?)", "",
              "| Retriever | Chunk size | Hit@1 | Hit@3 | Hit@5 | MRR |", "|---|---|---|---|---|---|"]
    for r_ in r["retrieval"].values():
        x = r_["metrics"]
        lines.append(f"| {r_['retriever']} | {r_['chunk_size']} | {pct(x['hit@1'])} | {pct(x['hit@3'])} | "
                     f"{pct(x['hit@5'])} | {x['mrr']:.2f} |")
    lines += ["", "Hit@k = share of questions whose answering passage is in the top k results. "
              "MRR = mean of 1/rank of that passage.", "",
              "**Hit@3 by question type**", "", "| Retriever | Chunk size | FAQ (English) | Needles in a big file | Hindi / Hinglish |",
              "|---|---|---|---|---|"]
    for r_ in r["retrieval"].values():
        g = r_["by_group"]
        cell = lambda name: (f"{pct(g[name]['hit@3'])} (n={g[name]['n']})" if name in g else "-")  # noqa: E731
        lines.append(f"| {r_['retriever']} | {r_['chunk_size']} | {cell('faq')} | {cell('needles')} | {cell('non-english')} |")

    first = next(iter(r["retrieval"].values()), None)
    if first and first["failures"]:
        lines += ["", f"**Error analysis - questions missed at k=3 by {first['retriever']}@{first['chunk_size']}**", ""]
        for f in first["failures"][:6]:
            lines.append(f"- \"{f['question']}\" (answer was in: \"{f['evidence'][:70]}...\"; rank: {f['rank'] or 'not in top 5'})")

    a = r.get("answers")
    if a:
        s = a["summary"]
        lines += ["", f"### Answer quality ({a['retriever']}, model {a['model']}, judge {a['judge_model']})", "",
                  "| Metric | Result |", "|---|---|",
                  f"| Correct answers (answerable questions, n={s['n_answerable']}) | {pct(s['correct_rate'])} |",
                  f"| Faithful to the retrieved text | {pct(s['faithful_rate'])} |",
                  f"| Wrongly declined an answerable question | {pct(s['false_abstention_rate'])} |",
                  f"| Correctly said \"I don't know\" (unanswerable, n={s['n_unanswerable']}) | {pct(s['correct_abstention_rate'])} |",
                  f"| Made something up on an unanswerable question | {pct(s['hallucination_rate'])} |"]
        if s["judge_errors"]:
            lines.append(f"\n_{s['judge_errors']} answers could not be judged and are excluded._")
    rg = r.get("ragas")
    if rg:
        lines += ["", f"### Ragas (n={rg.get('n_scored')} answerable questions)", "", "| Metric | Score |", "|---|---|"]
        for name, value in rg.items():
            if name != "n_scored":
                lines.append(f"| {name} | {value:.2f} |")

    lines += ["", "**Caveats.** The question set is small and hand-written, so differences of a few points are noise. "
              "Answers come from a Gemini text model given the same instructions as the voice agent (a proxy for the realtime "
              "voice model), and the judge is an LLM, which can be wrong or favour its own style. These evals measure "
              "retrieval and answering, not speech recognition, latency or audio quality."]
    return "\n".join(lines)


def inject(readme: str, block: str) -> str:
    if START not in readme or END not in readme:
        raise ValueError(f"README has no {START} ... {END} markers")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{block}\n{END}{tail}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default=os.path.join(HERE, "results", "latest.json"))
    p.add_argument("--update-readme", action="store_true")
    p.add_argument("--readme", default=os.path.join(HERE, "..", "README.md"))
    p.add_argument("--allow-smoke", action="store_true")
    args = p.parse_args(argv)
    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)
    block = render(results)
    out = os.path.join(os.path.dirname(os.path.abspath(args.results)), "REPORT.md")
    if results["meta"].get("smoke") and not args.allow_smoke:
        print(block)
        if args.update_readme:
            sys.exit("Refusing to put smoke-test (fake embedding) results in the README. Run the real eval first.")
        return
    from evals.ragas_live import render_saved   # the live-model Ragas run, if one has been saved beside these results

    live = render_saved(os.path.dirname(out))
    if live:
        block += "\n\n" + live
    with open(out, "w", encoding="utf-8") as f:
        f.write(block + "\n")
    print(block)
    if args.update_readme:
        with open(args.readme, encoding="utf-8") as f:
            readme = f.read()
        with open(args.readme, "w", encoding="utf-8") as f:
            f.write(inject(readme, block))
        print(f"\nUpdated {args.readme}", file=sys.stderr)


if __name__ == "__main__":
    main()
