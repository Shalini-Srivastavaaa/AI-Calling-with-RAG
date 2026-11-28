"""Answer-quality eval: generate the agent's reply from retrieved text, then judge it.

Measured per question:
  correct          answer conveys the reference facts            (answerable questions)
  faithful         every claim is supported by retrieved text    (answerable questions)
  abstained        the assistant says it does not have the info  (should be True for unanswerable ones)
"""
from typing import Dict, List

from evals.dataset import Example
from evals.llm import parse_json
from rag.prompts import KNOWLEDGE_BASE_PROMPT

# The agent's real knowledge-base instructions plus a short persona; the text model stands in for the
# realtime voice model, so this tests retrieval + prompt, not speech.
SYSTEM = ("You are a professional voice assistant answering phone calls for a clinic. "
          "Reply in the language the caller used.\n\n" + KNOWLEDGE_BASE_PROMPT)

JUDGE_SYSTEM = "You are a strict grader of a phone assistant's answers. Reply with a single JSON object only."

JUDGE_TEMPLATE = """Question from the caller: {question}

Reference answer: {reference}

Text retrieved from the documents (what the assistant was allowed to use):
{contexts}

Assistant's answer: {answer}

Return JSON with these keys:
"abstained": true if the assistant says it does not have the information / cannot answer, otherwise false.
"correct": true if the answer states the same facts as the reference (ignore wording, language and politeness; it must not contradict the reference). False if it abstained or got it wrong. null if the reference is NONE.
"faithful": true if every factual claim in the answer is supported by the retrieved text (greetings and filler such as "one moment" are fine; an abstention is faithful). false if it states anything the text does not support.
"reason": one short sentence."""


def generate_answer(llm, question: str, contexts: List[str]) -> str:
    results = "\n\n---\n\n".join(contexts) if contexts else "No relevant information found."
    prompt = (f"The caller asked: {question}\n\nResult of search_knowledge_base:\n{results}\n\n"
              "Reply to the caller.")
    return llm.generate(prompt, system=SYSTEM).strip()


def judge_answer(judge_llm, ex: Example, contexts: List[str], answer: str):
    prompt = JUDGE_TEMPLATE.format(
        question=ex.question,
        reference=ex.reference or "NONE - this information is not in the documents, so the assistant should decline",
        contexts="\n\n---\n\n".join(contexts) or "(nothing retrieved)",
        answer=answer)
    try:
        return parse_json(judge_llm.generate(prompt, system=JUDGE_SYSTEM, json_mode=True))
    except Exception:
        return None  # counted as a judge error and left out of the rates


def _rate(rows: List[dict], key: str):
    values = [r["judge"][key] for r in rows if r["judge"] and r["judge"].get(key) is not None]
    return (sum(1 for v in values if v) / len(values)) if values else None


def summarize_answers(records: List[dict]) -> Dict[str, float]:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    abstain_unanswerable = _rate(unanswerable, "abstained")
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "judge_errors": sum(1 for r in records if r["judge"] is None),
        "correct_rate": _rate(answerable, "correct"),
        "faithful_rate": _rate(answerable, "faithful"),
        "false_abstention_rate": _rate(answerable, "abstained"),
        "correct_abstention_rate": abstain_unanswerable,
        "hallucination_rate": None if abstain_unanswerable is None else 1 - abstain_unanswerable,
    }


def evaluate_answers(llm, judge_llm, retriever, examples: List[Example], k: int = 3, log=print):
    records = []
    for i, ex in enumerate(examples, 1):
        contexts = retriever.retrieve(ex.question, k)
        answer = generate_answer(llm, ex.question, contexts)
        records.append({"id": ex.id, "question": ex.question, "reference": ex.reference, "kind": ex.kind,
                        "answerable": ex.answerable, "contexts": contexts, "answer": answer,
                        "judge": judge_answer(judge_llm, ex, contexts, answer)})
        if i % 10 == 0:
            log(f"  answered {i}/{len(examples)}")
    return records, summarize_answers(records)
