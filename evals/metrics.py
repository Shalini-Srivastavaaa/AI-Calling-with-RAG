"""Retrieval metrics. A retrieved chunk counts as correct if it contains the question's evidence text."""
import re
from typing import Dict, List, Optional

KS = (1, 3, 5)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def first_relevant_rank(chunks: List[str], evidence: str) -> Optional[int]:
    """1-based rank of the first chunk containing the evidence, or None if it was not retrieved."""
    needle = norm(evidence)
    for i, chunk in enumerate(chunks, 1):
        if needle in norm(chunk):
            return i
    return None


def summarize(rows: List[dict], ks=KS) -> Dict[str, float]:
    """rows: [{"rank": int | None, ...}] -> Hit@k (share found in the top k) and MRR."""
    n = len(rows)
    if n == 0:
        return {"n": 0, **{f"hit@{k}": 0.0 for k in ks}, "mrr": 0.0}
    out = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n
    out["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    return out


def group_of(row: dict) -> str:
    if row["kind"] == "needle":
        return "needles"
    return "faq" if row["lang"] == "en" else "non-english"


def summarize_groups(rows: List[dict]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(group_of(r), []).append(r)
    return {g: summarize(rs) for g, rs in sorted(groups.items())}
