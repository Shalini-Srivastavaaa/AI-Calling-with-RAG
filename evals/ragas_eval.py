"""Ragas metrics on the same generated answers (the standard RAG metrics people expect to see).

  faithfulness          are the answer's claims supported by the retrieved contexts
  context_recall        do the retrieved contexts contain what the reference answer needs
  context_precision     are the relevant contexts ranked near the top (uses the reference answer)
Needs the packages in evals/requirements.txt. Only answerable questions are scored (they have a reference).
"""
import math
from typing import Dict, List


def build_samples(records: List[dict]):
    from ragas import SingleTurnSample
    return [SingleTurnSample(user_input=r["question"], response=r["answer"],
                             retrieved_contexts=r["contexts"], reference=r["reference"])
            for r in records if r["answerable"] and r["reference"] and r["contexts"]]


def make_llm(model: str, api_key: str, provider: str = "gemini", budget=None, trace=None, chat=None):
    """A judge model for Ragas, at temperature 0.

    provider "gemini" (default) or "openai". budget (evals.ragas_budget.Budget) caps spending; trace, a function,
    receives every prompt and reply. chat replaces the real model (tests and the cost estimate).
    """
    if provider not in ("gemini", "openai"):
        raise ValueError(f"unknown judge provider {provider!r} (use 'gemini' or 'openai')")
    if chat is None and provider == "openai":
        from langchain_openai import ChatOpenAI

        from evals.ragas_budget import MAX_OUTPUT_TOKENS

        chat = ChatOpenAI(model=model, api_key=api_key, temperature=0, max_tokens=MAX_OUTPUT_TOKENS, timeout=60,
                          max_retries=0)  # retries are Ragas's job, so that every attempt passes the budget check
    elif chat is None:
        from langchain_google_genai import ChatGoogleGenerativeAI

        chat = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0)
    # bypass_temperature: Ragas otherwise overwrites the model's temperature with 0.01 on every call
    if budget is None:
        from ragas.llms import LangchainLLMWrapper

        return LangchainLLMWrapper(chat, bypass_temperature=True)
    return _budgeted_wrapper()(chat, budget, trace)


def token_usage(result):
    """(input tokens, output tokens) reported for one model call, or None."""
    try:
        usage = result.generations[0][0].message.usage_metadata
        if usage:
            return usage["input_tokens"], usage["output_tokens"]
    except (AttributeError, IndexError, KeyError):
        pass
    usage = (result.llm_output or {}).get("token_usage") or {}
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        return usage["prompt_tokens"], usage["completion_tokens"]
    return None


def _budgeted_wrapper():
    from ragas.llms.base import LangchainLLMWrapper   # the class itself; ragas.llms exports a deprecation shim

    from evals.ragas_budget import estimate_tokens

    class BudgetedLLM(LangchainLLMWrapper):
        def __init__(self, chat, budget, trace):
            super().__init__(chat, bypass_temperature=True)
            self.budget, self.trace = budget, trace

        async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
            text = prompt.to_string()
            reserved = self.budget.reserve(estimate_tokens(text) * n)
            try:
                result = await super().agenerate_text(prompt, n=n, temperature=temperature, stop=stop,
                                                      callbacks=callbacks)
            except BaseException:
                self.budget.forfeit(reserved)
                raise
            usage = token_usage(result)
            if usage is None:
                self.budget.forfeit(reserved)
            else:
                self.budget.settle(reserved, *usage)
            if self.trace:
                self.trace(text, result.generations[0][0].text, usage)
            return result

    return BudgetedLLM


def run_ragas(records: List[dict], llm) -> Dict[str, float]:
    """llm: a Ragas LLM (see make_llm). Returns the mean score per metric (NaN results are skipped)."""
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    samples = build_samples(records)
    if not samples:
        return {}
    result = evaluate(EvaluationDataset(samples=samples),
                      metrics=[Faithfulness(), LLMContextRecall(), LLMContextPrecisionWithReference()],
                      llm=llm, run_config=RunConfig(timeout=120, max_retries=6, max_wait=60, max_workers=4),
                      show_progress=False)
    totals: Dict[str, List[float]] = {}
    for row in result.scores:
        for name, value in row.items():
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                totals.setdefault(name, []).append(float(value))
    out = {name: sum(vals) / len(vals) for name, vals in totals.items()}
    out["n_scored"] = len(samples)
    return out
