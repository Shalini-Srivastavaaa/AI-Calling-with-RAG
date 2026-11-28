"""Thin Gemini text client for generating answers and judging them."""
import json
import re
import time
from collections import Counter

from rag.gemini import generate_text


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences and extra prose)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    return json.loads(text[start:end + 1])


class GeminiClient:
    """model=None uses the fallback list in rag/gemini.py (GEMINI_TEXT_MODELS); a name pins one model."""

    def __init__(self, model: str = None, rpm: int = 0):
        self.model, self.rpm = model, rpm
        self.used = Counter()  # which models actually answered, for the report

    def generate(self, prompt: str, system: str = None, json_mode: bool = False) -> str:
        if self.rpm:
            time.sleep(60.0 / self.rpm)  # stay under the free-tier requests-per-minute limit
        text, name = generate_text(prompt, system=system, json_mode=json_mode,
                                   models=[self.model] if self.model else None, return_model=True)
        self.used[name] += 1
        return text
