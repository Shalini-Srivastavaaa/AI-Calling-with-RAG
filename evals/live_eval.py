"""Evaluate the answers of the real voice model, without a judge model and without phone calls.

    docker compose run --rm --no-deps -v "$PWD/evals:/app/evals" -v "$PWD/rag:/app/rag:ro" \
        -v "$PWD/agent:/app/agent:ro" -w /app agent python -m evals.live_eval --corpus-mb 0,1

Each golden question is typed into a fresh session with the model the agent uses, with the agent's own system prompt,
knowledge-base rules and search tool. Needs GOOGLE_API_KEY and uses its quota. Results: evals/results/live.json
and LIVE.md.
"""
import argparse
import asyncio
import datetime
import importlib.util
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from evals.dataset import GOLDEN_PATH, HELDOUT_PATH, load_examples, load_faq_text  # noqa: E402
from evals.live_metrics import render, score, summarize_rows  # noqa: E402
from evals.retrievers import build_kb  # noqa: E402
from evals.synthetic import build_text  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FACTS_PATH = os.path.join(os.path.dirname(__file__), "data", "live_facts.json")
FIRST_MESSAGE = "Hello! This is the Sunrise Family Clinic receptionist. How can I help you today?"
ROLE_PROMPT = ("You are the friendly receptionist of Sunrise Family Clinic, speaking on a phone call in English. Answer "
               "questions about the clinic: opening hours, consultation fees, appointments and cancellations, lab tests, "
               "payments and insurance, location and parking. Always look facts up with the search tool instead of "
               "guessing, and keep every answer to one or two short sentences. If the information is not available, say "
               "you do not have it and offer to have a colleague call back.")


def load_facts():
    with open(FACTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_agent():
    spec = importlib.util.spec_from_file_location("voice_agent", os.path.join(ROOT, "agent", "agent", "agent.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_asker(kb, args):
    """Returns (model name, ask). ask(question) -> (answer transcript, search queries, retrieved passages)."""
    from livekit.agents import Agent, AgentSession

    from rag.latency import TurnTracker

    agent_mod = load_agent()
    model = args.model or agent_mod.LIVE_MODEL

    async def ask(question):
        prompt = agent_mod.build_system_prompt("en-US", ROLE_PROMPT, FIRST_MESSAGE)
        prompt, tools = agent_mod.add_knowledge(prompt, kb, None, TurnTracker())
        overrides = {"model": args.model} if args.model else {}
        async with AgentSession(llm=agent_mod.build_voice_model("Kore", prompt, **overrides)) as session:
            await session.start(Agent(instructions=prompt, tools=tools))
            result = await asyncio.wait_for(session.run(user_input=question), args.timeout)
            answer, queries, passages = [], [], []
            for event in result.events:
                item = event.item
                if event.type == "function_call":
                    queries.append(json.loads(item.arguments or "{}").get("query", ""))
                elif event.type == "function_call_output":
                    passages.extend((item.output or "").split("\n\n---\n\n"))
                elif event.type == "message" and item.role == "assistant":
                    answer.append(item.text_content or "")
            return " ".join(answer).strip(), queries, passages

    return model, ask


async def run_corpus(corpus_mb, args, embed_fn=None, asker=None, log=print):
    from rag import knowledge_base as kbmod

    docs = [("clinic_faq.md", load_faq_text())]
    if corpus_mb:
        docs.append(("handbook.txt", build_text(corpus_mb, args.seed)))
    kb = build_kb(docs, embed_fn or kbmod.local_embed)
    model, ask = asker or live_asker(kb, args)
    facts = load_facts()
    path = HELDOUT_PATH if args.heldout else GOLDEN_PATH
    examples = [e for e in load_examples(corpus_mb > 0, path) if e.lang == "en"]
    if args.limit:
        examples = examples[:args.limit]
    rows = []
    for number, example in enumerate(examples, 1):
        for attempt in range(args.retries + 1):
            try:
                answer, queries, passages = await ask(example.question)
                if not answer:
                    raise RuntimeError("the model returned no answer")
                row = score(example, example.facts or facts.get(example.id), answer, queries, passages)
                break
            except Exception as exc:
                row = {"id": example.id, "kind": example.kind, "question": example.question,
                       "answerable": example.answerable, "answer": "", "error": f"{type(exc).__name__}: {exc}"[:200]}
                await asyncio.sleep(args.pause * 3)
        rows.append(row)
        log(f"{number:2}/{len(examples)} {example.id:9} {row.get('error') or row['answer'][:100]}")
        await asyncio.sleep(args.pause)
    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": model, "corpus_mb": corpus_mb,
            "questions": "held-out" if args.heldout else "golden", "seed": args.seed,
            "n_chunks": len(kb.all_chunks())}
    return {"meta": meta, "summary": summarize_rows(rows), "rows": rows}


def save(results, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(os.path.dirname(os.path.abspath(out)), "LIVE.md"), "w", encoding="utf-8") as f:
        f.write(render(results))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-mb", default="0,1", help="comma list; 0 = the clinic FAQ only (no hidden-fact questions)")
    p.add_argument("--heldout", action="store_true", help="use the held-out questions instead of the golden set")
    p.add_argument("--seed", type=int, default=42, help="seed of the synthetic handbook")
    p.add_argument("--model", default=None, help="voice model (default: the agent's)")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    p.add_argument("--timeout", type=float, default=45.0)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--pause", type=float, default=1.0, help="seconds between questions")
    p.add_argument("--label", default="", help="added to the run names, to keep an earlier run")
    p.add_argument("--out", default=os.path.join(RESULTS_DIR, "live.json"))
    p.add_argument("--rescore", action="store_true", help="re-apply the checks to saved answers without calling the model")
    return p.parse_args(argv)


def rescore(results):
    """Apply the current checks to answers already collected."""
    facts = load_facts()
    examples = {e.id: e for path in (GOLDEN_PATH, HELDOUT_PATH) for e in load_examples(True, path)}
    for run_ in results["runs"].values():
        run_["rows"] = [r if r.get("error") else
                        score(examples[r["id"]], examples[r["id"]].facts or facts.get(r["id"]), r["answer"], r["queries"], r["passages"])
                        for r in run_["rows"]]
        run_["summary"] = summarize_rows(run_["rows"])
    return results


async def main(argv=None, embed_fn=None, asker=None, log=print):
    args = parse_args(argv)
    results = {"runs": {}}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    if args.rescore:
        save(rescore(results), args.out)
        for name, run_ in results["runs"].items():
            log(f"{name}: {json.dumps(run_['summary'])}")
        return results
    for size in [float(s) for s in args.corpus_mb.split(",")]:
        name = (("Held-out: " if args.heldout else "") + ("FAQ only" if not size else f"FAQ plus {size:g} MB handbook")
                + (f" ({args.label})" if args.label else ""))
        log(f"--- {name}")
        run_ = await run_corpus(size, args, embed_fn, asker, log)
        results["runs"][name] = run_
        save(results, args.out)
        log(json.dumps(run_["summary"]))
    return results


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    asyncio.run(main())
