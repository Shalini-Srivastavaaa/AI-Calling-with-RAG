"""Checks on the voice model's spoken answers that need no judge model.

All of them compare the transcript of the answer with text: the expected facts, the passages the search returned,
and a list of phrases that mean "I do not know". They are strict string checks, so read the failures by hand: an
unusual but correct wording can be marked wrong.
"""
import re
from typing import Dict, List, Optional

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000}
# "one" is a number only next to these; "which one" or "one moment" is not
_AFTER_ONE = {"hundred", "thousand", "hour", "hours", "rupee", "rupees", "day", "days", "am", "pm", "o'clock"}

REFUSALS = ("do not have", "don't have", "do not know", "don't know", "not sure", "no information", "can't find",
            "cannot find", "couldn't find", "could not find", "unable to", "not able to", "not mentioned",
            "colleague", "call you back", "not available in")


def _words_to_digits(tokens: List[str]) -> List[str]:
    out, i = [], 0
    while i < len(tokens):
        total, current, used = 0, 0, 0
        while i + used < len(tokens):
            word = tokens[i + used]
            if word in _ONES:
                following = tokens[i + used + 1] if i + used + 1 < len(tokens) else ""
                if word == "one" and not used and following not in _AFTER_ONE:
                    break
                if used and current % 100 and not (current % 10 == 0 and current % 100 >= 20 and _ONES[word] < 10):
                    break  # two separate numbers, such as "eight eleven"
                current += _ONES[word]
            elif word in _TENS:
                if used and current % 100:
                    break
                current += _TENS[word]
            elif word in _SCALES and used:
                if _SCALES[word] == 100:
                    current *= 100
                else:
                    total, current = total + current * 1000, 0
            elif word == "and" and used and tokens[i + used - 1] in _SCALES and i + used + 1 < len(tokens) \
                    and (tokens[i + used + 1] in _ONES or tokens[i + used + 1] in _TENS):
                pass
            else:
                break
            used += 1
        if used:
            out.append(str(total + current))
            i += used
        else:
            out.append(tokens[i])
            i += 1
    return out


def normalize(text: str) -> str:
    """Lowercase, curly quotes straightened, times and number words turned into plain digits."""
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"\b([ap])\.m\.?", r"\1m", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)      # 1,500 -> 1500
    text = re.sub(r":00\b", "", text)                    # 9:00 -> 9
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)    # forty-eight -> forty eight
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:st|nd|rd|th)?", text)
    return " ".join(_words_to_digits(tokens))


def contains(normalized: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(normalize(phrase))}(?![a-z0-9])", normalized) is not None


def has_facts(answer: str, facts: dict) -> bool:
    """facts: {"all": [[alternatives], ...], "none": [forbidden phrases]}."""
    a = normalize(answer)
    return (all(any(contains(a, option) for option in group) for group in facts["all"])
            and not any(contains(a, phrase) for phrase in facts.get("none", [])))


def is_refusal(answer: str) -> bool:
    a = normalize(answer)
    return any(normalize(phrase) in a for phrase in REFUSALS)


def numbers(text: str) -> set:
    return set(re.findall(r"\d+", normalize(text)))


def unsupported_numbers(answer: str, sources: List[str]) -> List[str]:
    """Numbers the agent said that appear in none of the sources (retrieved passages, the question, its prompt)."""
    allowed = set()
    for source in sources:
        allowed |= numbers(source)
    return sorted(numbers(answer) - allowed, key=int)


def score(example, facts: Optional[dict], answer: str, queries: List[str], passages: List[str],
          extra_sources: List[str] = ()) -> Dict:
    row = {"id": example.id, "kind": example.kind, "question": example.question, "answerable": example.answerable,
           "answer": answer, "queries": queries, "passages": passages, "searched": bool(queries),
           "refused": is_refusal(answer),
           "unsupported_numbers": unsupported_numbers(answer, [*passages, example.question, *extra_sources])}
    if example.answerable:
        row["correct"] = has_facts(answer, facts)
        evidence = " ".join(example.evidence.lower().split())
        row["retrieved"] = any(evidence in " ".join(p.lower().split()) for p in passages)
    else:
        row["correct_refusal"] = row["refused"] and not row["unsupported_numbers"]
    return row


def _share(rows: List[dict], key) -> Dict:
    hits = sum(1 for r in rows if key(r))
    return {"hits": hits, "n": len(rows), "rate": hits / len(rows) if rows else None}


def summarize_rows(rows: List[dict]) -> Dict:
    done = [r for r in rows if not r.get("error")]
    answerable = [r for r in done if r["answerable"]]
    unanswerable = [r for r in done if not r["answerable"]]
    return {
        "asked": len(rows), "errors": len(rows) - len(done),
        "key_fact_accuracy": _share(answerable, lambda r: r["correct"]),
        "retrieved_with_models_query": _share(answerable, lambda r: r["retrieved"]),
        "false_refusals": _share(answerable, lambda r: r["refused"] and not r["correct"]),
        "correct_refusals": _share(unanswerable, lambda r: r["correct_refusal"]),
        "search_call_rate": _share(done, lambda r: r["searched"]),
        "answers_with_unsupported_numbers": _share(done, lambda r: r["unsupported_numbers"]),
    }


LABELS = [("key_fact_accuracy", "Key-fact accuracy (answerable questions)"),
          ("retrieved_with_models_query", "Right passage retrieved with the model's own query"),
          ("false_refusals", "Wrongly declined an answerable question"),
          ("correct_refusals", "Correctly declined an unanswerable question"),
          ("search_call_rate", "Searched before answering"),
          ("answers_with_unsupported_numbers", "Answers containing a number not in the retrieved text")]


def render(results: Dict) -> str:
    """Markdown for every saved run."""
    lines = ["# Live voice model evaluation", "",
             "Typed questions sent to the real voice model with the agent's own prompt and search tool; the transcript "
             "of its spoken answer is checked. No judge model. No phone call, so speech recognition, accent and latency "
             "are not tested.", ""]
    for name, run_ in results["runs"].items():
        meta, s = run_["meta"], run_["summary"]
        lines += [f"## {name}", "",
                  f"_{meta['date']} · {meta['model']} · corpus: clinic FAQ"
                  + (f" + {meta['corpus_mb']} MB synthetic handbook" if meta["corpus_mb"] else "")
                  + f" ({meta['n_chunks']:,} chunks) · {s['asked']} questions, {s['errors']} errors_", "",
                  "| Check | Result |", "|---|---|"]
        for key, label in LABELS:
            m = s[key]
            value = "-" if m["rate"] is None else f"{m['rate']:.0%} ({m['hits']} of {m['n']})"
            lines.append(f"| {label} | {value} |")
        flagged = [r for r in run_["rows"] if r.get("error") or r.get("correct") is False
                   or r.get("correct_refusal") is False or r.get("unsupported_numbers") or r.get("searched") is False]
        if flagged:
            lines += ["", "**Flagged answers**", ""]
            for r in flagged:
                if r.get("error"):
                    lines.append(f"- {r['id']} \"{r['question']}\": error {r['error']}")
                    continue
                why = [w for w, on in (("fact missing", r.get("correct") is False),
                                       ("not declined", r.get("correct_refusal") is False),
                                       (f"numbers {r['unsupported_numbers']}", r["unsupported_numbers"]),
                                       ("no search", not r["searched"]),
                                       ("passage not retrieved", r.get("retrieved") is False)) if on]
                lines.append(f"- {r['id']} \"{r['question']}\" ({', '.join(why)}): {r['answer'] or '(no answer)'}")
        lines.append("")
    return "\n".join(lines)
