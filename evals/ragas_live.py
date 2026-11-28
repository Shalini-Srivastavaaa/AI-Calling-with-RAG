"""Score the saved answers of the live voice model with Ragas. No voice sessions, no phone calls.

    docker build -f backend/Dockerfile -t ai-voice-calling-backend .
    docker build -f evals/Dockerfile -t ai-voice-calling-evals .
    docker run --rm --network none -v "$PWD/evals:/app/evals" -w /app ai-voice-calling-evals \\
        python -m evals.ragas_live --estimate                      # calls, tokens and cost: nothing is sent anywhere
    docker run --rm --env-file .env -v "$PWD/evals:/app/evals" -w /app ai-voice-calling-evals \\
        python -m evals.ragas_live --smoke --approve-spend         # 3 records
    ... python -m evals.ragas_live --full --approve-spend

Records come from evals/results/live.json (question, retrieved passages, spoken answer); the reference answers are
joined from the question files by id.

Which metrics apply:
  * answerable question                  faithfulness, context recall, context precision
  * answerable, but the agent declined   context recall and precision only (a refusal claims nothing to verify);
                                         the key-fact check already counts it as a failure
  * unanswerable question                no reference exists, so recall and precision do not apply; a correct refusal
                                         gets no faithfulness score. Refusals are reported separately, never averaged
"""
import argparse
import asyncio
import contextvars
import datetime
import json
import math
import os
import re
import sys

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")   # Ragas sends usage analytics unless told not to

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from evals.dataset import GOLDEN_PATH, HELDOUT_PATH, load_golden, needle_examples  # noqa: E402
from evals.live_metrics import is_refusal  # noqa: E402
from evals.ragas_budget import (MAX_OUTPUT_TOKENS, PRICES_PER_MILLION, Budget, BudgetExceeded, add_to_ledger,  # noqa: E402
                                read_spend)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
LIVE_PATH = os.path.join(RESULTS_DIR, "live.json")
LEDGER_PATH = os.path.join(RESULTS_DIR, "ragas-spend.json")
METRICS = ("faithfulness", "context_recall", "context_precision")
SETUPS = {"faq_only": "FAQ only", "faq_plus_1mb": "FAQ + 1 MB look-alike"}
SPLITS = {"golden": "tuned on", "held-out": "written before the fixes, but seen during tuning"}
LABEL = "Ragas (gpt-4o-mini judge, single run, ~47 questions)"
ASKS = re.compile(r"\?|call you back|call back", re.I)   # a question or a callback offer in the spoken answer
SMOKE_KEYS = ("faq_plus_1mb/golden/faq-06", "faq_plus_1mb/golden/faq-22", "faq_only/golden/un-01")
CURRENT = contextvars.ContextVar("ragas_record", default=("", ""))   # (record key, metric), for the trace


def load_records(live_path: str = LIVE_PATH, label: str = "after2"):
    """The records of the runs whose name ends in "(label)", with the reference answer joined in."""
    examples = {"golden": {e.id: e for e in load_golden(GOLDEN_PATH) + needle_examples()},
                "held-out": {e.id: e for e in load_golden(HELDOUT_PATH)}}
    with open(live_path, encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    records = []
    for name, run in runs.items():
        if not name.endswith(f"({label})"):
            continue
        split = "held-out" if name.startswith("Held-out") else "golden"
        setup = "faq_only" if "FAQ only" in name else "faq_plus_1mb"
        for row in run["rows"]:
            key = f"{setup}/{split}/{row['id']}"
            example = examples[split].get(row["id"])
            if example is None or example.question != row["question"]:
                raise ValueError(f"{key}: no matching question in the {split} file, so its reference cannot be joined")
            if row.get("error") or not row.get("answer") or not row.get("passages"):
                raise ValueError(f"{key}: the saved record has no answer or no passages")
            if example.answerable and not example.reference:
                raise ValueError(f"{key}: answerable question without a reference answer")
            records.append({"key": key, "setup": setup, "split": split, "id": row["id"],
                            "answerable": example.answerable, "question": row["question"], "answer": row["answer"],
                            "contexts": row["passages"], "reference": example.reference,
                            "key_fact_correct": row.get("correct"), "correct_refusal": row.get("correct_refusal"),
                            "refused": row.get("refused", is_refusal(row["answer"]))})
    if not records:
        raise ValueError(f"no runs labelled ({label}) in {live_path}")
    return records


def not_applicable(record: dict, metric: str):
    """Why a metric does not apply to a record, or None if it does."""
    if not record["answerable"]:
        if metric != "faithfulness":
            return "unanswerable: there is no reference answer"
        return "correct refusal: no factual claim to verify" if record["correct_refusal"] else None
    if metric == "faithfulness" and record["refused"] and not record["key_fact_correct"]:
        return "declined: no factual claim to verify"
    return None


async def score_records(records, scorer, concurrency: int = 4, probe_refusals: bool = False, log=print):
    """scorer(metric, record) -> float, awaited. BudgetExceeded stops everything; other errors are recorded.

    probe_refusals also asks the judge for the faithfulness of refusals, kept apart under "refusal_probe" so the
    judge's behaviour on them can be read; it never enters an average.
    """
    gate = asyncio.Semaphore(concurrency)
    results = [{**{k: r[k] for k in ("key", "setup", "split", "id", "answerable", "question", "answer", "reference",
                                     "key_fact_correct", "correct_refusal", "refused")},
                "scores": {}, "skipped": {}, "errors": {}} for r in records]

    async def one(record, result, metric, slot):
        async with gate:
            CURRENT.set((record["key"], metric))
            try:
                value = float(await scorer(metric, record))
            except Exception as exc:
                result["errors"][metric] = f"{type(exc).__name__}: {exc}"[:200]
                return
            if math.isnan(value):
                result["errors"][metric] = "the judge produced no score (no statements found)"
            elif slot == "scores":
                result["scores"][metric] = value
            else:
                result["refusal_probe"] = value

    jobs = []
    for record, result in zip(records, results):
        for metric in METRICS:
            reason = not_applicable(record, metric)
            if reason is None:
                jobs.append(one(record, result, metric, "scores"))
            else:
                result["skipped"][metric] = reason
                if probe_refusals and metric == "faithfulness":
                    jobs.append(one(record, result, metric, "probe"))
    tasks = [asyncio.ensure_future(j) for j in jobs]
    try:
        for done, task in enumerate(asyncio.as_completed(tasks), 1):
            await task
            if done % 25 == 0:
                log(f"  {done}/{len(tasks)} scores")
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return results


def _mean(values):
    return {"mean": round(sum(values) / len(values), 4) if values else None, "n": len(values)}


def summarize(results):
    """Means over answerable questions only, overall and by setup and split; everything else is listed apart."""
    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    metrics = {}
    for m in METRICS:
        scored = [r for r in answerable if m in r["scores"]]
        groups = {}
        for setup in SETUPS:
            for split in ("golden", "held-out"):
                groups[f"{setup}/{split}"] = _mean([r["scores"][m] for r in scored
                                                    if r["setup"] == setup and r["split"] == split])
        lowest = sorted(scored, key=lambda r: (r["scores"][m], r["key"]))[:3]
        by_setup = {setup: _mean([r["scores"][m] for r in scored if r["setup"] == setup]) for setup in SETUPS}
        metrics[m] = {**_mean([r["scores"][m] for r in scored]), "by_setup": by_setup, "groups": groups,
                      "not_scored": sum(m in r["skipped"] for r in answerable),
                      "errors": sum(m in r["errors"] for r in answerable),
                      "lowest": [{"key": r["key"], "score": r["scores"][m], "question": r["question"],
                                  "answer": r["answer"]} for r in lowest]}
    disagreements = []
    for r in answerable:
        values = list(r["scores"].values())
        low = {m: v for m, v in r["scores"].items() if round(v, 6) < 0.5}   # Ragas adds an epsilon: 0.4999999 is 0.5
        if r["key_fact_correct"] and low:
            disagreements.append({"key": r["key"], "key_fact": "correct", "ragas_low": low, "answer": r["answer"]})
        elif r["key_fact_correct"] is False and values and min(values) >= 0.8:
            disagreements.append({"key": r["key"], "key_fact": "wrong", "ragas_high": r["scores"], "answer": r["answer"]})
    correctness = {}
    for setup in SETUPS:
        mine = [r for r in answerable if r["setup"] == setup]
        others = [r for r in unanswerable if r["setup"] == setup]
        correctness[setup] = {
            **{split: [sum(bool(r["key_fact_correct"]) for r in mine if r["split"] == split),
                       sum(r["split"] == split for r in mine)] for split in SPLITS},
            "all": [sum(bool(r["key_fact_correct"]) for r in mine), len(mine)],
            "correct_refusals": [sum(bool(r["correct_refusal"]) for r in others), len(others)],
            "questions": len(mine) + len(others)}
    asking = [r for r in results if ASKS.search(r["answer"])]
    questions = {"records": len(asking),
                 "scored_for_faithfulness": [{"key": r["key"], "score": r["scores"]["faithfulness"]}
                                             for r in asking if "faithfulness" in r["scores"]],
                 "not_scored": sum("faithfulness" not in r["scores"] for r in asking)}
    return {"records": len(results), "answerable": len(answerable), "metrics": metrics,
            "key_fact": correctness, "answers_with_a_question_or_offer": questions,
            "unanswerable": {"n": len(unanswerable),
                             "correct_refusals": sum(bool(r["correct_refusal"]) for r in unanswerable),
                             "faithfulness_scored": [{"key": r["key"], "score": r["scores"]["faithfulness"]}
                                                     for r in unanswerable if "faithfulness" in r["scores"]]},
            "disagreements": disagreements}


def render(full: dict, audit: dict = None) -> str:
    """The Markdown report of a saved full run."""
    s, spend = full["summary"], full["meta"]["spend"]
    frac = lambda x: f"{x[0]} of {x[1]}"  # noqa: E731
    lines = ["## Live voice model: answer correctness and Ragas", "",
             f"_{full['meta']['date']} · judge {full['meta']['judge']} at temperature 0 · {s['records']} saved records, "
             "typed questions (not speech), one run._", "",
             "**Golden** questions were tuned on. **Held-out** questions were written before the fixes, but seen during "
             "tuning.", "", "### Answer correctness (primary): key-fact check", "",
             "| Setup | All answerable | Golden (tuned on) | Held-out (seen during tuning) | Unanswerable declined |",
             "|---|---|---|---|---|"]
    for setup, name in SETUPS.items():
        k = s["key_fact"][setup]
        lines.append(f"| {name} | {frac(k['all'])} | {frac(k['golden'])} | {frac(k['held-out'])} | "
                     f"{frac(k['correct_refusals'])} |")
    lines += ["", "### Ragas (complementary): faithfulness and retrieval quality", "",
              "**None of these three metrics measures whether an answer is correct.** Faithfulness asks whether the "
              "answer's claims are supported by the retrieved passages; context recall and precision assess retrieval.", "",
              "| Metric | Setup | Mean | Golden (tuned on) | Held-out (seen during tuning) | Basis |",
              "|---|---|---|---|---|---|"]
    cell = lambda g: "-" if g["mean"] is None else f"{g['mean']:.2f} (n={g['n']})"  # noqa: E731
    for m in METRICS:
        for setup, name in SETUPS.items():
            data = s["metrics"][m]
            lines.append(f"| {m.replace('_', ' ')} | {name} | {cell(data['by_setup'][setup])} | "
                         f"{cell(data['groups'][setup + '/golden'])} | {cell(data['groups'][setup + '/held-out'])} | "
                         f"{LABEL} |")
    q = s["answers_with_a_question_or_offer"]
    scored = ", ".join(f"{x['key']} ({x['score']:.2f})" for x in q["scored_for_faithfulness"]) or "none"
    lines += ["", f"Unanswerable records ({s['unanswerable']['n']}) are never averaged: no reference exists, and a correct "
              "refusal has no claim to verify.", "",
              f"**Questions and callback offers are penalised by faithfulness.** {q['records']} of {s['records']} answers "
              f"contain one. {len(q['scored_for_faithfulness'])} of them was scored for faithfulness: {scored}. The other "
              f"{q['not_scored']} are refusals, which are not scored."]
    if audit:
        p, f = audit["precision"], audit["faithfulness"]
        lines += ["", "### Judge audit", "",
                  f"Random sample (seed {audit['seed']}).", "",
                  "| Verdicts | Judge agreed with the review | Positive verdicts in the sample |", "|---|---|---|",
                  f"| Context precision | {p['agreed']}/{p['n']} | {p['judge_positive']} of {p['n']} judged useful |",
                  f"| Faithfulness | {f['agreed']}/{f['n']} | {f['judge_positive']} of {f['n']} judged supported |", "",
                  "The samples are small and one-sided, so they do not show the judge is error-free."]
        t = audit.get("targeted_check")
        if t:
            lines += ["", f"**Targeted check (not random, not blind):** of {t['checked']} 'useful' verdicts on look-alike "
                      f"passages, {t['wrong']} were wrong (a different department's figure counted as useful). Context "
                      "precision with those corrected, for comparison only:", "",
                      "| Setup | Judge's score | If corrected |", "|---|---|---|"]
            for setup, name in SETUPS.items():
                c = t["context_precision_if_corrected"][setup + "/both"]
                lines.append(f"| {name} | {c['judge']:.2f} (n={c['n']}) | {c['corrected']:.2f} |")
    lines += ["", f"Judge cost, full run: ${spend['cost_usd']:.4f} ({spend['calls']} calls, {spend['input_tokens']:,} input "
              f"and {spend['output_tokens']:,} output tokens). Including the earlier smoke test: ${spend['total_usd']:.4f}.",
              ""]
    return "\n".join(lines)


def render_saved(results_dir: str = RESULTS_DIR) -> str:
    """The report section from the saved files, or "" if there has been no full run."""
    def read(name):
        path = os.path.join(results_dir, name)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    full = read("ragas-full.json")
    return render(full, read("ragas-audit.json")) if full else ""


def ragas_scorer(llm):
    """The real thing: Ragas's metrics with the given judge."""
    from ragas import SingleTurnSample
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

    metrics = {"faithfulness": Faithfulness(llm=llm), "context_recall": LLMContextRecall(llm=llm),
               "context_precision": LLMContextPrecisionWithReference(llm=llm)}

    async def score(metric, record):
        sample = SingleTurnSample(user_input=record["question"], response=record["answer"],
                                  retrieved_contexts=record["contexts"], reference=record["reference"])
        return await metrics[metric].single_turn_ascore(sample)

    return score


def stand_in_chat(chars_per_token: float = 4.0):
    """A local fake judge with realistically sized replies, to count calls and tokens without sending anything."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    reason = "The context states this directly in the relevant passage, so the statement is supported by it."

    def last_input(text):
        found = re.findall(r"\{.*?\}(?=\s*Output:)", text[text.rfind("input:"):] if "input:" in text else text, re.S)
        try:
            return json.loads(found[-1]) if found else {}
        except ValueError:
            return {}

    def sentences(text):
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()] or ["statement"]

    class StandIn(BaseChatModel):
        @property
        def _llm_type(self):
            return "stand-in"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            text = " ".join(str(m.content) for m in messages)
            data = last_input(text)
            if "analyze the complexity of each sentence" in text:
                reply = {"statements": sentences(data.get("answer"))}
            elif "judge the faithfulness of a series of statements" in text:
                reply = {"statements": [{"statement": s, "reason": reason, "verdict": 1}
                                        for s in data.get("statements") or ["statement"]]}
            elif "classify if the sentence" in text:
                reply = {"classifications": [{"statement": s, "reason": reason, "attributed": 1}
                                             for s in sentences(data.get("answer"))]}
            elif "verify if the context was useful" in text:
                reply = {"reason": reason, "verdict": 1}
            else:
                raise AssertionError("unexpected Ragas prompt: " + text[:120])
            out = json.dumps(reply)
            usage = {"input_tokens": round(len(text) / chars_per_token), "output_tokens": round(len(out) / chars_per_token)}
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out, usage_metadata=usage))])

    return StandIn()


def run_scoring(records, args, chat=None, budget=None, trace=None, log=print):
    from ragas.run_config import RunConfig

    from evals.ragas_eval import make_llm

    key = "" if chat is not None else os.environ.get("OPENAI_API_KEY" if args.provider == "openai" else "GOOGLE_API_KEY")
    if chat is None and not key:
        raise SystemExit(f"no API key for {args.provider} in the environment (use --env-file .env)")
    llm = make_llm(args.model, key, provider=args.provider, budget=budget, trace=trace, chat=chat)
    llm.set_run_config(RunConfig(timeout=120, max_retries=3, max_wait=20))
    return asyncio.run(score_records(records, ragas_scorer(llm), args.concurrency,
                                     probe_refusals=getattr(args, "probe_refusals", False), log=log))


def estimate(args, records, log=print):
    """Runs the real Ragas prompts against a local stand-in and prices the tokens."""
    out = {}
    for label, picked, probe in (("smoke", [r for r in records if r["key"] in SMOKE_KEYS], True), ("full", records, False)):
        for chars_per_token in (4.0, 3.0):
            per_metric = {m: [0, 0, 0] for m in METRICS}

            def trace(prompt, reply, usage, store=per_metric):
                row = store[CURRENT.get()[1]]
                row[0] += 1
                row[1] += usage[0]
                row[2] += usage[1]

            budget = Budget(1000.0, *PRICES_PER_MILLION[args.model])
            args.probe_refusals = probe
            results = run_scoring(picked, args, chat=stand_in_chat(chars_per_token), budget=budget, trace=trace,
                                  log=lambda m: None)
            errors = [e for r in results for e in r["errors"].values()]
            if errors:
                raise SystemExit(f"the dry run failed: {errors[0]}")
            name = "typical" if chars_per_token == 4.0 else "high"
            out[f"{label}/{name}"] = {"records": len(picked), **budget.report(), "per_metric": per_metric}
            log(f"{label:5} {name:7} ({chars_per_token:g} characters per token): {len(picked):2} records, "
                f"{budget.calls:3} calls, {budget.input_tokens:7,} input + {budget.output_tokens:6,} output tokens "
                f"= ${budget.spent:.4f}")
            if label == "full" and name == "typical":
                for m, (calls, i, o) in per_metric.items():
                    log(f"        {m:18} {calls:3} calls  {i:7,} in  {o:6,} out  ${budget.cost(i, o):.4f}")
    worst = out["full/high"]["calls"] * Budget(1000, *PRICES_PER_MILLION[args.model]).cost(0, MAX_OUTPUT_TOKENS)
    log(f"If every reply used the {MAX_OUTPUT_TOKENS}-token limit, the full run would add at most ${worst:.2f} of output.")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--estimate", action="store_true", help="count calls and tokens with a local stand-in")
    mode.add_argument("--smoke", action="store_true", help="three records, including one unanswerable")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--resummarize", action="store_true", help="recompute a saved full run's summary; no judge calls")
    p.add_argument("--approve-spend", action="store_true", help="required before a real judge model is called")
    p.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--cap", type=float, default=2.0, help="hard limit in US dollars across all runs")
    p.add_argument("--label", default="after2", help="which saved live runs to score")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--live", default=LIVE_PATH)
    p.add_argument("--out-dir", default=RESULTS_DIR)
    return p.parse_args(argv)


def main(argv=None, log=print):
    args = parse_args(argv)
    if args.resummarize:
        path = os.path.join(args.out_dir, "ragas-full.json")
        with open(path, encoding="utf-8") as f:
            output = json.load(f)
        output["summary"] = summarize(output["records"])
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        log(f"updated {path}")
        return output
    records = load_records(args.live, args.label)
    if args.estimate:
        return estimate(args, records, log)
    if not args.approve_spend:
        raise SystemExit("this calls a paid model: run --estimate first, then add --approve-spend")
    if args.provider == "openai" and args.model not in PRICES_PER_MILLION:
        raise SystemExit(f"no price known for {args.model}, so the spend cap cannot be enforced")
    name = "smoke" if args.smoke else "full"
    picked = [r for r in records if r["key"] in SMOKE_KEYS] if args.smoke else records
    ledger = os.path.join(args.out_dir, os.path.basename(LEDGER_PATH))
    budget = Budget(args.cap, *PRICES_PER_MILLION.get(args.model, (0.0, 0.0)), spent_before=read_spend(ledger))
    os.makedirs(args.out_dir, exist_ok=True)
    trace_path = os.path.join(args.out_dir, f"ragas-{name}-trace.jsonl")
    args.probe_refusals = args.smoke
    with open(trace_path, "w", encoding="utf-8") as trace_file:
        def trace(prompt, reply, usage):
            key, metric = CURRENT.get()
            trace_file.write(json.dumps({"key": key, "metric": metric, "prompt": prompt, "reply": reply,
                                         "tokens": usage}, ensure_ascii=False) + "\n")

        try:
            results = run_scoring(picked, args, budget=budget, trace=trace, log=log)
        except BudgetExceeded as exc:
            raise SystemExit(f"ABORTED: {exc}")
        finally:
            add_to_ledger(ledger, name, budget)
            log("spend: " + json.dumps(budget.report()))
    output = {"meta": {"date": datetime.datetime.now().isoformat(timespec="seconds"), "judge": args.model,
                       "provider": args.provider, "runs_label": args.label, "spend": budget.report()},
              "summary": summarize(results), "records": results}
    path = os.path.join(args.out_dir, f"ragas-{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    log(f"saved {path} and {trace_path}")
    return output


if __name__ == "__main__":
    main()
