"""Golden question set: hand-written questions with the evidence sentence that answers them."""
import json
import os
from dataclasses import dataclass
from typing import List, Optional

from evals.synthetic import NEEDLES

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
GOLDEN_PATH = os.path.join(DATA_DIR, "clinic_golden.jsonl")
HELDOUT_PATH = os.path.join(DATA_DIR, "clinic_heldout.jsonl")   # written before the fixes it is used to check
FAQ_PATH = os.path.join(os.path.dirname(__file__), "..", "sample_docs", "clinic_faq.md")


@dataclass
class Example:
    id: str
    question: str
    reference: Optional[str]  # expected answer (None for unanswerable questions)
    evidence: Optional[str]   # text that must appear in a retrieved chunk for retrieval to count as correct
    kind: str                 # "answerable" | "unanswerable" | "needle"
    lang: str = "en"
    facts: Optional[dict] = None  # expected facts for the live evaluation (held-out file; golden ones are in live_facts.json)

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def load_golden(path: str = GOLDEN_PATH) -> List[Example]:
    with open(path, encoding="utf-8") as f:
        return [Example(**json.loads(line)) for line in f if line.strip()]


def needle_examples() -> List[Example]:
    """Questions about the facts hidden in the synthetic handbook (only valid when it is in the corpus)."""
    return [Example(id=f"needle-{i}", question=q, reference=a, evidence=fact, kind="needle")
            for i, (fact, q, a) in enumerate(NEEDLES, 1)]


def load_examples(with_needles: bool, path: str = GOLDEN_PATH) -> List[Example]:
    examples = load_golden(path)
    if path != GOLDEN_PATH:
        return examples  # the hidden-fact questions belong to the golden set
    return examples + (needle_examples() if with_needles else [])


def load_faq_text() -> str:
    with open(FAQ_PATH, encoding="utf-8") as f:
        return f.read()
