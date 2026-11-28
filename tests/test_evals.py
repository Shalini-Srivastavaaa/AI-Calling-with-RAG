"""Tests for the eval harness itself (no API keys): dataset sanity, metrics, retrievers, runner, report, Ragas wiring."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from evals import metrics, report, retrievers  # noqa: E402
from evals.dataset import load_examples, load_faq_text, load_golden, needle_examples  # noqa: E402
from evals.embedding_cache import CachedEmbedder  # noqa: E402
from evals.fake_embed import fake_embed  # noqa: E402
from evals.llm import parse_json  # noqa: E402
from evals.rag_eval import JUDGE_SYSTEM, SYSTEM, summarize_answers  # noqa: E402
from evals.run import evaluate_retrieval, parse_args, run  # noqa: E402
from evals.synthetic import build_text  # noqa: E402

quiet = lambda *a, **k: None  # noqa: E731


class DatasetTests(unittest.TestCase):
    def test_shape(self):
        ex = load_golden()
        self.assertEqual(len({e.id for e in ex}), len(ex), "duplicate ids")
        self.assertGreaterEqual(sum(e.answerable for e in ex), 20)
        self.assertGreaterEqual(sum(not e.answerable for e in ex), 5)
        self.assertTrue({"en", "hi", "hinglish"} <= {e.lang for e in ex})
        for e in ex:
            self.assertEqual(e.answerable, e.evidence is not None and e.reference is not None, e.id)

    def test_every_evidence_string_exists_in_the_corpus(self):
        faq = metrics.norm(load_faq_text())
        for e in load_golden():
            if e.answerable:
                self.assertIn(metrics.norm(e.evidence), faq, f"{e.id}: evidence not found in clinic_faq.md")
        handbook = metrics.norm(build_text(0.05))
        for e in needle_examples():
            self.assertIn(metrics.norm(e.evidence), handbook, e.id)

    def test_unanswerable_topics_are_really_absent(self):
        corpus = (load_faq_text() + build_text(1)).lower()
        for word in ("implant", "mri", "covid", "phone number", "languages", "home visit", "घर"):
            self.assertNotIn(word, corpus, f"'{word}' appears in the corpus, so that question is answerable")

    def test_synthetic_text_is_reproducible(self):
        self.assertEqual(build_text(0.05, seed=1), build_text(0.05, seed=1))
        self.assertNotEqual(build_text(0.05, seed=1), build_text(0.05, seed=2))

    def test_needles_only_with_a_corpus(self):
        self.assertFalse(any(e.kind == "needle" for e in load_examples(False)))
        self.assertEqual(sum(e.kind == "needle" for e in load_examples(True)), 5)


class MetricsTests(unittest.TestCase):
    def test_rank_ignores_case_and_whitespace(self):
        chunks = ["nothing here", "The Clinic   opens at\n9:00 AM today"]
        self.assertEqual(metrics.first_relevant_rank(chunks, "clinic opens at 9:00 am"), 2)
        self.assertIsNone(metrics.first_relevant_rank(chunks, "closes at midnight"))

    def test_summary(self):
        rows = [{"rank": 1}, {"rank": 3}, {"rank": None}, {"rank": 5}]
        s = metrics.summarize(rows)
        self.assertEqual((s["hit@1"], s["hit@3"], s["hit@5"]), (0.25, 0.5, 0.75))
        self.assertAlmostEqual(s["mrr"], (1 + 1 / 3 + 0 + 1 / 5) / 4)
        self.assertEqual(metrics.summarize([])["hit@3"], 0.0)

    def test_groups(self):
        rows = [{"rank": 1, "kind": "answerable", "lang": "en"}, {"rank": None, "kind": "answerable", "lang": "hi"},
                {"rank": 2, "kind": "needle", "lang": "en"}]
        g = metrics.summarize_groups(rows)
        self.assertEqual(set(g), {"faq", "needles", "non-english"})
        self.assertEqual(g["non-english"]["hit@5"], 0.0)


class RetrieverTests(unittest.TestCase):
    DOCS = [("a.md", "Opening hours are nine to seven.\n\nParking is free in the basement."),
            ("b.md", "Invoice code ZX-9041 is used for pharmacy refunds.\n\n" + "Filler sentence about rooms. " * 30)]

    def test_bm25_ranks_exact_terms_and_has_no_cross_language_overlap(self):
        docs = ["parking is free in the basement", "the pharmacy refund code is zx-9041", "opening hours"]
        bm = retrievers.BM25(docs)
        self.assertEqual(bm.top("zx-9041 refund", 3)[0][0], 1)
        self.assertEqual(bm.top("क्लिनिक कब खुलता है", 3), [])  # Hindi query shares no words with English docs

    def test_tokenizer_keeps_devanagari_words_whole(self):
        self.assertEqual(retrievers.tokenize("क्लिनिक रविवार, खुला?"), ["क्लिनिक", "रविवार", "खुला"])

    def test_hybrid_finds_an_exact_code_that_vectors_alone_may_miss(self):
        kb = retrievers.build_kb(self.DOCS, fake_embed, chunk_size=200)
        for name in retrievers.RETRIEVERS:
            out = retrievers.RETRIEVERS[name](kb).retrieve("what is code ZX-9041", 3)
            self.assertLessEqual(len(out), 3)
        hybrid = retrievers.HybridRetriever(kb).retrieve("ZX-9041", 3)
        self.assertIn("ZX-9041", hybrid[0])

    def test_identical_chunks_do_not_outrank_the_exact_match(self):
        # repeated boilerplate produces many identical chunks; their rank scores must not be summed
        kb = retrievers.build_kb(self.DOCS, fake_embed, chunk_size=200)
        texts = [c["text"] for c in kb.all_chunks()]
        self.assertGreater(len(texts), len(set(texts)), "test corpus should contain duplicate chunks")
        self.assertIn("ZX-9041", retrievers.HybridRetriever(kb).retrieve("ZX-9041", 1)[0])

    def test_hybrid_has_no_duplicates(self):
        kb = retrievers.build_kb(self.DOCS, fake_embed, chunk_size=200)
        out = retrievers.HybridRetriever(kb).retrieve("parking basement hours", 5)
        self.assertEqual(len(out), len(set(out)))

    def test_smaller_chunks_make_more_chunks(self):
        big = len(retrievers.build_kb(self.DOCS, fake_embed, 1200).all_chunks())
        small = len(retrievers.build_kb(self.DOCS, fake_embed, 200).all_chunks())
        self.assertGreater(small, big)


class CacheTests(unittest.TestCase):
    def test_second_run_costs_nothing_and_persists(self):
        calls = []

        def counting(texts, task_type):
            calls.append(list(texts))
            return fake_embed(texts, task_type)

        path = os.path.join(tempfile.mkdtemp(), "cache.npz")
        first = CachedEmbedder(counting, path, tag="t")
        v1 = first(["alpha beta", "gamma"], "retrieval_document")
        first.save()
        second = CachedEmbedder(counting, path, tag="t")  # new process, same file
        v2 = second(["gamma", "alpha beta"], "retrieval_document")
        self.assertEqual(len(calls), 1)
        self.assertEqual((second.hits, second.misses), (2, 0))
        self.assertTrue((v2[1] == v1[0]).all())
        second(["alpha beta"], "retrieval_query")  # different task type is a different cache entry
        self.assertEqual(len(calls), 2)


class FakeLLM:
    """Answers 'I do not have that information' for dental questions, '9 AM' for everything else; judges by rules."""

    def generate(self, prompt, system=None, json_mode=False):
        if system == JUDGE_SYSTEM:
            answer = prompt.split("Assistant's answer:")[1].split("Return JSON")[0]
            abstained = "do not have" in answer
            unanswerable = "NONE" in prompt.split("Reference answer:")[1].split("Text retrieved")[0]
            return "```json\n" + json.dumps({"abstained": abstained, "correct": None if unanswerable else not abstained,
                                             "faithful": True, "reason": "ok"}) + "\n```"
        question = prompt.split("Result of search_knowledge_base")[0]  # not the retrieved text, which may mention anything
        return "I do not have that information." if "dental" in question.lower() else "We open at 9 AM."


class RunTests(unittest.TestCase):
    def run_eval(self, *extra):
        out = os.path.join(tempfile.mkdtemp(), "r.json")
        args = parse_args(["--embedder", "fake", "--no-cache", "--corpus-mb", "0.05", "--out", out,
                           "--languages", "en,hi,hinglish", *extra])
        return run(args, llm=FakeLLM(), judge_llm=FakeLLM(), log=quiet), out

    def test_default_run_is_english_only(self):
        out = os.path.join(tempfile.mkdtemp(), "r.json")
        r = run(parse_args(["--embedder", "fake", "--no-cache", "--corpus-mb", "0", "--variants", "bm25",
                            "--out", out]), log=quiet)
        self.assertEqual(r["meta"]["languages"], ["en"])
        self.assertEqual(r["retrieval"]["bm25@400"]["metrics"]["n"], 22)  # 26 answerable FAQ questions minus 4 non-English

    def test_retrieval_suite_structure(self):
        r, out = self.run_eval("--chunk-sizes", "300,1200")
        self.assertEqual(set(r["retrieval"]), {f"{v}@{s}" for v in ("vector", "bm25", "hybrid") for s in (300, 1200)})
        for entry in r["retrieval"].values():
            m = entry["metrics"]
            self.assertEqual(m["n"], 31)
            self.assertTrue(0 <= m["hit@1"] <= m["hit@3"] <= m["hit@5"] <= 1)
        self.assertTrue(r["meta"]["smoke"])
        self.assertEqual(json.load(open(out))["meta"]["embedder"], r["meta"]["embedder"])
        self.assertGreater(r["meta"]["n_chunks"]["300"], r["meta"]["n_chunks"]["1200"])

    def test_faq_only_corpus_has_no_needle_questions(self):
        r, _ = self.run_eval("--corpus-mb", "0", "--variants", "bm25")
        self.assertEqual(r["retrieval"]["bm25@400"]["metrics"]["n"], 26)

    def test_answer_suite_scores_abstention_and_correctness(self):
        r, _ = self.run_eval("--suite", "answers", "--variants", "vector")
        s = r["answers"]["summary"]
        self.assertEqual((s["n_answerable"], s["n_unanswerable"]), (31, 6))
        self.assertEqual(s["correct_rate"], 1.0)            # fake answers "9 AM" and the fake judge accepts it
        self.assertAlmostEqual(s["correct_abstention_rate"], 1 / 6)  # only the 'dental' question is declined
        self.assertAlmostEqual(s["hallucination_rate"], 5 / 6)
        self.assertEqual(s["judge_errors"], 0)
        self.assertEqual(len(r["answers"]["records"]), 37)

    def test_judge_failures_are_counted_not_crashed(self):
        records = [{"answerable": True, "judge": None}, {"answerable": True, "judge": {"correct": True, "faithful": True, "abstained": False}},
                   {"answerable": False, "judge": {"abstained": True, "correct": None, "faithful": True}}]
        s = summarize_answers(records)
        self.assertEqual((s["judge_errors"], s["correct_rate"], s["correct_abstention_rate"]), (1, 1.0, 1.0))

    def test_evaluate_retrieval_reports_misses(self):
        class Nothing:
            def retrieve(self, q, k):
                return []
        res = evaluate_retrieval(Nothing(), load_examples(False))
        self.assertEqual(res["metrics"]["hit@5"], 0.0)
        self.assertEqual(len(res["failures"]), 26)


class ParseJsonTests(unittest.TestCase):
    def test_fences_and_chatter(self):
        self.assertEqual(parse_json('Sure!\n```json\n{"a": 1}\n```'), {"a": 1})
        with self.assertRaises(ValueError):
            parse_json("no json here")


class ReportTests(unittest.TestCase):
    def setUp(self):
        out = os.path.join(tempfile.mkdtemp(), "r.json")
        self.results = run(parse_args(["--embedder", "fake", "--no-cache", "--corpus-mb", "0.05", "--out", out,
                                       "--suite", "answers"]), llm=FakeLLM(), judge_llm=FakeLLM(), log=quiet)
        self.path = out

    def test_render_has_all_sections_and_flags_smoke_runs(self):
        text = report.render(self.results)
        for expected in ("SMOKE TEST", "### Retrieval", "Hit@3 by question type", "### Answer quality", "Caveats"):
            self.assertIn(expected, text)

    def test_inject_is_idempotent(self):
        readme = f"# T\n\n{report.START}\nold\n{report.END}\n\nrest\n"
        once = report.inject(readme, "NEW")
        self.assertEqual(report.inject(once, "NEW"), once)
        self.assertIn("rest", once)
        self.assertNotIn("old", once)
        with self.assertRaises(ValueError):
            report.inject("no markers", "x")

    def test_fake_results_never_reach_the_readme(self):
        readme = os.path.join(tempfile.mkdtemp(), "README.md")
        open(readme, "w").write(f"{report.START}\nkeep me\n{report.END}\n")
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            report.main([self.path, "--update-readme", "--readme", readme])
        self.assertIn("keep me", open(readme).read())

    def test_real_results_update_the_readme(self):
        data = json.load(open(self.path))
        data["meta"]["smoke"] = False
        data["meta"]["embedder"] = "models/gemini-embedding-001 (768 dims)"
        real = os.path.join(os.path.dirname(self.path), "real.json")
        json.dump(data, open(real, "w"))
        readme = os.path.join(os.path.dirname(self.path), "README.md")
        open(readme, "w").write(f"intro\n{report.START}\nold\n{report.END}\n")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            report.main([real, "--update-readme", "--readme", readme])
        text = open(readme).read()
        self.assertIn("### Retrieval", text)
        self.assertNotIn("SMOKE TEST", text)
        self.assertTrue(text.startswith("intro"))


class PromptSharingTests(unittest.TestCase):
    def test_agent_and_evals_use_the_same_knowledge_base_prompt(self):
        from rag.prompts import KNOWLEDGE_BASE_PROMPT
        self.assertIn(KNOWLEDGE_BASE_PROMPT, SYSTEM)
        agent_source = open(os.path.join(ROOT, "agent", "agent", "agent.py"), encoding="utf-8").read()
        self.assertIn("KNOWLEDGE_BASE_PROMPT", agent_source)
        self.assertNotIn("Answer ONLY from the search results", agent_source)  # no second, drifting copy


try:
    import ragas  # noqa: F401
    HAVE_RAGAS = True
except ImportError:
    HAVE_RAGAS = False


@unittest.skipUnless(HAVE_RAGAS, "pip install -r evals/requirements.txt to run the Ragas wiring tests")
class RagasWiringTests(unittest.TestCase):
    RECORDS = [
        {"question": "When do you open?", "answer": "We open at 9 AM.", "reference": "9 AM", "answerable": True,
         "contexts": ["The clinic is open 9:00 AM to 7:00 PM."]},
        {"question": "MRI price?", "answer": "I do not have that information.", "reference": None, "answerable": False,
         "contexts": ["unrelated"]},
    ]

    def test_only_answerable_questions_with_context_are_scored(self):
        from evals.ragas_eval import build_samples
        samples = build_samples(self.RECORDS)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].reference, "9 AM")

    def test_real_ragas_metrics_run_end_to_end_against_a_stand_in_model(self):
        """Runs Ragas's actual prompts, parsing and aggregation; only the language model is replaced."""
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from ragas.llms import LangchainLLMWrapper
        from evals.ragas_eval import run_ragas

        class StandIn(BaseChatModel):
            @property
            def _llm_type(self):
                return "stand-in"

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                text = " ".join(str(m.content) for m in messages)
                if "analyze the complexity of each sentence" in text:
                    reply = {"statements": ["The clinic opens at 9 AM."]}
                elif "judge the faithfulness of a series of statements" in text:
                    reply = {"statements": [{"statement": "The clinic opens at 9 AM.", "reason": "stated in context", "verdict": 1}]}
                elif "classify if the sentence" in text:
                    reply = {"classifications": [{"statement": "9 AM", "reason": "in context", "attributed": 1}]}
                elif "verify if the context was useful" in text:
                    reply = {"reason": "useful", "verdict": 1}
                else:
                    raise AssertionError("unexpected Ragas prompt: " + text[:100])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(reply)))])

        scores = run_ragas(self.RECORDS, LangchainLLMWrapper(StandIn()))
        self.assertEqual(scores["n_scored"], 1)
        self.assertEqual(scores["faithfulness"], 1.0)
        self.assertEqual(scores["context_recall"], 1.0)
        self.assertAlmostEqual(scores["llm_context_precision_with_reference"], 1.0, places=6)  # Ragas adds an epsilon


if __name__ == "__main__":
    unittest.main()
