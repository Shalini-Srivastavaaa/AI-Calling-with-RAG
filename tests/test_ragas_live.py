"""Judge wiring, the spending cap and the handling of unanswerable questions. No network: fakes only."""
import asyncio
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from evals import ragas_live  # noqa: E402
from evals.ragas_budget import Budget, BudgetExceeded, add_to_ledger, estimate_tokens, read_spend  # noqa: E402
from evals.ragas_live import METRICS, not_applicable, score_records, summarize  # noqa: E402

try:
    import ragas  # noqa: F401
    HAVE_RAGAS = True
except ImportError:
    HAVE_RAGAS = False

LIVE = os.path.join(ROOT, "evals", "results", "live.json")


def record(key, answerable=True, correct=True, refused=False, correct_refusal=None, setup="faq_only", split="golden"):
    return {"key": key, "setup": setup, "split": split, "id": key, "answerable": answerable, "question": f"q {key}",
            "answer": "We open at 9 AM.", "contexts": ["Open from 9 AM."], "reference": "9 AM" if answerable else None,
            "key_fact_correct": correct if answerable else None, "refused": refused,
            "correct_refusal": correct_refusal}


class BudgetTests(unittest.TestCase):
    def test_costs_use_the_gpt_4o_mini_prices(self):
        self.assertAlmostEqual(Budget().cost(1_000_000, 1_000_000), 0.75)

    def test_a_call_that_could_pass_the_cap_is_refused_before_it_is_made(self):
        budget = Budget(cap_usd=0.002)
        first = budget.reserve(1000)                 # worst case about $0.0014
        with self.assertRaises(BudgetExceeded):
            budget.reserve(1000)                     # the reservation in flight counts
        budget.settle(first, 1000, 100)
        self.assertAlmostEqual(budget.spent, 0.00021)
        budget.reserve(1000)                         # room again once the real cost is known

    def test_spend_from_earlier_runs_counts_against_the_cap(self):
        with self.assertRaises(BudgetExceeded):
            Budget(cap_usd=2.0, spent_before=1.9999).reserve(1000)

    def test_failed_calls_are_assumed_billed(self):
        budget = Budget()
        amount = budget.reserve(1000)
        budget.forfeit(amount)
        self.assertEqual(budget.calls_without_usage, 1)
        self.assertAlmostEqual(budget.total, amount)

    def test_exceeding_the_cap_is_not_caught_by_retry_loops(self):
        self.assertFalse(issubclass(BudgetExceeded, Exception))

    def test_the_ledger_adds_up_runs(self):
        path = os.path.join(tempfile.mkdtemp(), "spend.json")
        self.assertEqual(read_spend(path), 0.0)
        for _ in range(2):
            budget = Budget()
            budget.settle(budget.reserve(10), 1_000_000, 0)
            add_to_ledger(path, "run", budget)
        self.assertAlmostEqual(read_spend(path), 0.30)

    def test_the_token_estimate_is_high_on_purpose(self):
        self.assertGreater(estimate_tokens("a" * 400), 100)


class ApplicabilityTests(unittest.TestCase):
    def test_answerable_questions_get_all_three_metrics(self):
        self.assertEqual([not_applicable(record("a"), m) for m in METRICS], [None] * 3)

    def test_unanswerable_questions_have_no_context_metrics_and_no_score_for_a_correct_refusal(self):
        r = record("u", answerable=False, refused=True, correct_refusal=True)
        self.assertTrue(all(not_applicable(r, m) for m in METRICS))

    def test_an_unanswerable_question_that_got_a_claim_is_checked_for_faithfulness(self):
        r = record("u", answerable=False, refused=False, correct_refusal=False)
        self.assertIsNone(not_applicable(r, "faithfulness"))
        self.assertIsNotNone(not_applicable(r, "context_recall"))

    def test_a_false_refusal_keeps_the_context_metrics_only(self):
        r = record("f", correct=False, refused=True)
        self.assertIsNotNone(not_applicable(r, "faithfulness"))
        self.assertIsNone(not_applicable(r, "context_recall"))

    def test_a_correct_answer_that_also_offers_a_callback_is_still_checked(self):
        self.assertIsNone(not_applicable(record("c", correct=True, refused=True), "faithfulness"))


class ScoringTests(unittest.TestCase):
    RECORDS = [record("good"), record("held", split="held-out", setup="faq_plus_1mb", correct=False),
               record("refusal", answerable=False, refused=True, correct_refusal=True)]

    def run_scoring(self, scorer, **kwargs):
        return asyncio.run(score_records(self.RECORDS, scorer, log=lambda m: None, **kwargs))

    def test_the_judge_is_only_asked_where_a_metric_applies(self):
        asked = []

        async def scorer(metric, r):
            asked.append((r["key"], metric))
            return 1.0

        self.run_scoring(scorer)
        self.assertEqual(len(asked), 6)
        self.assertNotIn("refusal", {k for k, _ in asked})

    def test_refusals_never_enter_the_averages_even_when_probed(self):
        async def scorer(metric, r):
            return 0.0 if r["key"] == "refusal" else 1.0

        results = self.run_scoring(scorer, probe_refusals=True)
        self.assertEqual(results[2]["refusal_probe"], 0.0)
        summary = summarize(results)
        self.assertEqual(summary["metrics"]["faithfulness"]["mean"], 1.0)
        self.assertEqual(summary["metrics"]["faithfulness"]["n"], 2)
        self.assertEqual(summary["unanswerable"], {"n": 1, "correct_refusals": 1, "faithfulness_scored": []})

    def test_scores_are_split_by_setup_and_split_and_disagreements_listed(self):
        async def scorer(metric, r):
            return 0.2 if r["key"] == "good" and metric == "faithfulness" else 0.9

        summary = summarize(self.run_scoring(scorer))
        groups = summary["metrics"]["faithfulness"]["groups"]
        self.assertEqual(groups["faq_only/golden"], {"mean": 0.2, "n": 1})
        self.assertEqual(groups["faq_plus_1mb/held-out"], {"mean": 0.9, "n": 1})
        self.assertEqual(summary["metrics"]["faithfulness"]["lowest"][0]["key"], "good")
        self.assertEqual({d["key"]: d["key_fact"] for d in summary["disagreements"]}, {"good": "correct", "held": "wrong"})

    def test_a_judge_error_or_empty_score_is_recorded_not_averaged(self):
        async def scorer(metric, r):
            if metric == "faithfulness":
                return float("nan")
            if metric == "context_recall":
                raise ValueError("bad reply")
            return 1.0

        summary = summarize(self.run_scoring(scorer))
        self.assertEqual(summary["metrics"]["faithfulness"]["errors"], 2)
        self.assertIsNone(summary["metrics"]["context_recall"]["mean"])

    def test_the_cap_stops_the_whole_run(self):
        async def scorer(metric, r):
            raise BudgetExceeded("cap")

        with self.assertRaises(BudgetExceeded):
            self.run_scoring(scorer)


class ReportTests(unittest.TestCase):
    def results(self):
        records = [record("a"), record("b", split="held-out", correct=False),
                   record("c", setup="faq_plus_1mb"), record("u", answerable=False, refused=True, correct_refusal=True)]
        records[3]["answer"] = "I do not have that. Would you like a call back?"

        async def scorer(metric, r):
            return 0.5000000001 - 1e-9 if r["key"] == "a" and metric == "context_precision" else 1.0

        return asyncio.run(score_records(records, scorer, log=lambda m: None))

    def test_means_per_setup_and_key_fact_counts(self):
        summary = summarize(self.results())
        self.assertEqual(summary["metrics"]["faithfulness"]["by_setup"]["faq_only"], {"mean": 1.0, "n": 2})
        self.assertEqual(summary["key_fact"]["faq_only"]["all"], [1, 2])
        self.assertEqual(summary["key_fact"]["faq_only"]["held-out"], [0, 1])
        self.assertEqual(summary["key_fact"]["faq_only"]["correct_refusals"], [1, 1])

    def test_a_score_of_one_half_with_ragas_epsilon_is_not_a_disagreement(self):
        self.assertEqual([d for d in summarize(self.results())["disagreements"] if d["key"] == "a"], [])

    def test_questions_and_offers_are_counted(self):
        q = summarize(self.results())["answers_with_a_question_or_offer"]
        self.assertEqual((q["records"], q["scored_for_faithfulness"], q["not_scored"]), (1, [], 1))

    def test_the_report_leads_with_correctness_and_labels_every_ragas_row(self):
        results = self.results()
        budget = Budget()
        full = {"meta": {"date": "d", "judge": "gpt-4o-mini", "spend": budget.report()}, "summary": summarize(results)}
        audit = {"seed": 1, "precision": {"agreed": 17, "n": 20, "judge_positive": 3},
                 "faithfulness": {"agreed": 9, "n": 10, "judge_positive": 10}}
        text = ragas_live.render(full, audit)
        self.assertLess(text.index("key-fact check"), text.index("### Ragas"))
        self.assertIn("None of these three metrics measures whether an answer is correct", text)
        rows = [l for l in text.splitlines() if l.startswith(("| faithfulness", "| context"))]
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(ragas_live.LABEL in row for row in rows))
        self.assertIn("17/20", text)
        self.assertEqual(ragas_live.render_saved(tempfile.mkdtemp()), "")


class RecordTests(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(LIVE), "no saved live evaluation")
    def test_the_saved_records_join_to_their_reference_answers(self):
        records = ragas_live.load_records(LIVE)
        self.assertEqual(len(records), 89)
        self.assertEqual(sum(r["answerable"] for r in records), 73)
        self.assertTrue(all(r["reference"] for r in records if r["answerable"]))
        self.assertTrue(all(r["reference"] is None for r in records if not r["answerable"]))
        self.assertEqual(len({r["key"] for r in records}), 89)
        self.assertTrue(set(ragas_live.SMOKE_KEYS) <= {r["key"] for r in records})

    def test_a_record_that_does_not_match_its_question_is_rejected(self):
        path = os.path.join(tempfile.mkdtemp(), "live.json")
        with open(path, "w") as f:
            json.dump({"runs": {"FAQ only (x)": {"rows": [{"id": "faq-01", "question": "different", "answer": "a",
                                                           "passages": ["p"]}]}}}, f)
        with self.assertRaises(ValueError):
            ragas_live.load_records(path, "x")

    def test_a_paid_run_needs_explicit_approval(self):
        path = os.path.join(tempfile.mkdtemp(), "live.json")
        with open(path, "w") as f:
            json.dump({"runs": {"FAQ only (x)": {"rows": [{"id": "faq-01", "answer": "9", "passages": ["p"],
                       "question": "What time does the clinic open on weekdays?"}]}}}, f)
        with self.assertRaises(SystemExit):
            ragas_live.main(["--full", "--live", path, "--label", "x"], log=lambda m: None)


@unittest.skipUnless(HAVE_RAGAS, "needs the evaluation image (evals/Dockerfile)")
class JudgeWiringTests(unittest.TestCase):
    def test_the_openai_judge_is_gpt_4o_mini_at_temperature_zero(self):
        from evals.ragas_eval import make_llm

        llm = make_llm("gpt-4o-mini", "sk-test-not-real", provider="openai", budget=Budget())
        chat = llm.langchain_llm
        self.assertEqual((type(chat).__name__, chat.model_name, chat.temperature), ("ChatOpenAI", "gpt-4o-mini", 0))
        self.assertTrue(llm.bypass_temperature)   # otherwise Ragas would send 0.01
        self.assertEqual(chat.max_retries, 0)

    def test_the_gemini_judge_still_builds(self):
        from evals.ragas_eval import make_llm

        llm = make_llm("gemini-flash-latest", "not-a-real-key")
        self.assertEqual(type(llm.langchain_llm).__name__, "ChatGoogleGenerativeAI")

    def test_an_unknown_provider_is_rejected(self):
        from evals.ragas_eval import make_llm

        with self.assertRaises(ValueError):
            make_llm("x", "y", provider="other")

    def fake_run(self, budget, records, trace=None):
        args = ragas_live.parse_args(["--estimate"])
        args.probe_refusals = False
        return ragas_live.run_scoring(records, args, chat=ragas_live.stand_in_chat(), budget=budget, trace=trace,
                                      log=lambda m: None)

    def test_real_metrics_run_against_a_stand_in_with_calls_and_tokens_counted(self):
        budget, seen = Budget(), []
        results = self.fake_run(budget, [record("good")], trace=lambda *a: seen.append(ragas_live.CURRENT.get()))
        self.assertEqual(results[0]["errors"], {})
        self.assertEqual(sorted(results[0]["scores"]), sorted(METRICS))
        self.assertAlmostEqual(results[0]["scores"]["faithfulness"], 1.0)
        # faithfulness needs two calls, recall one, precision one per passage
        self.assertEqual(budget.calls, 4)
        self.assertGreater(budget.input_tokens, 0)
        self.assertEqual(len(seen), 4)
        self.assertEqual({key for key, _ in seen}, {"good"})

    def test_the_cap_stops_real_metrics_before_any_further_call(self):
        budget = Budget(cap_usd=0.0001)
        with self.assertRaises(BudgetExceeded):
            self.fake_run(budget, [record("good")])
        self.assertEqual(budget.calls, 0)


if __name__ == "__main__":
    unittest.main()
