"""The live-model evaluation's checks and runner, with a stand-in for the voice model (no API key)."""
import asyncio
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from evals import live_eval  # noqa: E402
from evals.dataset import load_examples  # noqa: E402
from evals.fake_embed import fake_embed  # noqa: E402
from evals.live_metrics import (has_facts, is_refusal, normalize, numbers, render, score,  # noqa: E402
                                summarize_rows, unsupported_numbers)


class NormalizeTests(unittest.TestCase):
    def test_number_words_become_digits(self):
        for spoken, digits in [("eight hundred rupees", "800 rupees"), ("one hundred rupees", "100 rupees"),
                               ("forty-eight hours", "48 hours"), ("within forty eight hours", "within 48 hours"),
                               ("two thousand five hundred", "2500"), ("one hundred and fifty", "150"),
                               ("eight to eleven", "8 to 11"), ("eight eleven", "8 11"), ("sixty five", "65")]:
            self.assertEqual(normalize(spoken), digits, spoken)

    def test_times_and_commas(self):
        self.assertEqual(normalize("From 9:00 A.M. to 7 PM"), "from 9 am to 7 pm")
        self.assertEqual(normalize("1,500 rupees"), "1500 rupees")

    def test_the_word_one_is_a_number_only_next_to_a_unit(self):
        self.assertEqual(numbers("One moment, which one?"), set())
        self.assertEqual(numbers("one hour before"), {"1"})


class CheckTests(unittest.TestCase):
    def test_facts_need_every_group_and_whole_words(self):
        facts = {"all": [["8"], ["11"]]}
        self.assertTrue(has_facts("Between eight AM and 11:00 AM.", facts))
        self.assertFalse(has_facts("From 8 AM.", facts))
        self.assertFalse(has_facts("It costs 800 rupees.", {"all": [["8"]]}))

    def test_forbidden_phrases_overrule_a_match(self):
        facts = {"all": [["accept"]], "none": ["do not accept"]}
        self.assertFalse(has_facts("We do not accept UPI.", facts))

    def test_refusals(self):
        self.assertTrue(is_refusal("I don’t have that information. A colleague can call you back."))
        self.assertTrue(is_refusal("I do not have details about that."))
        self.assertFalse(is_refusal("No, we do not offer dental implants."))  # an invented "no" is not a refusal
        self.assertFalse(is_refusal("A specialist consultation costs 800 rupees."))

    def test_numbers_must_come_from_the_retrieved_text_or_the_question(self):
        self.assertEqual(unsupported_numbers("It costs eight hundred rupees.", ["costs 800 rupees"]), [])
        self.assertEqual(unsupported_numbers("It costs 1500 rupees.", ["costs 800 rupees"]), ["1500"])

    def test_every_answerable_question_has_expected_facts_that_its_reference_satisfies_in_the_documents(self):
        facts = live_eval.load_facts()
        for e in load_examples(True):
            if e.lang == "en" and e.answerable:
                self.assertIn(e.id, facts)
                if e.kind == "answerable":
                    source = live_eval.load_faq_text()
                    for group in facts[e.id]["all"]:
                        if group[0] not in ("yes", "available"):
                            self.assertTrue(any(normalize(o) in normalize(source) for o in group), (e.id, group))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.examples = {e.id: e for e in load_examples(False)}
        self.facts = live_eval.load_facts()

    def test_a_correct_searched_answer(self):
        e = self.examples["faq-05"]
        row = score(e, self.facts[e.id], "A general physician consultation costs five hundred rupees.", ["fee"],
                    ["A general physician consultation costs 500 rupees."])
        self.assertTrue(row["correct"] and row["retrieved"] and row["searched"])
        self.assertEqual(row["unsupported_numbers"], [])

    def test_an_invented_price_for_an_unanswerable_question_fails(self):
        e = self.examples["un-02"]
        row = score(e, None, "I'm not sure, but about 3000 rupees.", ["mri"], ["no prices here"])
        self.assertFalse(row["correct_refusal"])

    def test_summary_counts_and_errors_are_left_out_of_the_rates(self):
        e, u = self.examples["faq-05"], self.examples["un-01"]
        rows = [score(e, self.facts[e.id], "500 rupees", ["fee"], ["costs 500 rupees"]),
                score(u, None, "I do not have that information.", [], []),
                {"id": "x", "question": "q", "answerable": True, "error": "boom"}]
        s = summarize_rows(rows)
        self.assertEqual((s["asked"], s["errors"]), (3, 1))
        self.assertEqual(s["key_fact_accuracy"], {"hits": 1, "n": 1, "rate": 1.0})
        self.assertEqual(s["correct_refusals"]["rate"], 1.0)
        self.assertEqual(s["search_call_rate"]["rate"], 0.5)


class RunnerTests(unittest.TestCase):
    def test_runs_with_a_stand_in_model_saves_and_rescores(self):
        calls = []

        async def ask(question):
            calls.append(question)
            if "MRI" in question:
                raise RuntimeError("quota")
            return "I do not have that information.", ["q"], ["some passage"]

        out = os.path.join(tempfile.mkdtemp(), "live.json")
        argv = ["--corpus-mb", "0", "--out", out, "--pause", "0", "--retries", "1"]
        results = asyncio.run(live_eval.main(argv, embed_fn=fake_embed, asker=("stand-in", ask), log=lambda m: None))
        run_ = results["runs"]["FAQ only"]
        self.assertEqual(run_["summary"]["asked"], 27)           # 22 answerable + 5 unanswerable, no hidden facts
        self.assertEqual(run_["summary"]["errors"], 1)
        self.assertEqual(calls.count("How much does an MRI scan cost?"), 2)  # retried once
        with open(out) as f:
            self.assertIn("FAQ only", json.load(f)["runs"])
        with open(os.path.join(os.path.dirname(out), "LIVE.md")) as f:
            self.assertIn("Key-fact accuracy", f.read())
        again = asyncio.run(live_eval.main(["--out", out, "--rescore"], log=lambda m: None))
        self.assertEqual(again["runs"]["FAQ only"]["summary"], run_["summary"])
        self.assertIn("Flagged answers", render(again))


if __name__ == "__main__":
    unittest.main()
