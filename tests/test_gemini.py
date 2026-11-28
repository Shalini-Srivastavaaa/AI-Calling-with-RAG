"""Gemini helper tests (no network): one connection per process, and fallback across retired / busy models."""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))

from google.api_core import exceptions as gexc  # noqa: E402

from rag import gemini  # noqa: E402


class FakeResponse:
    def __init__(self, text):
        self.text = text


def fake_model_factory(behaviour, calls):
    """behaviour: {model name: exception to raise or text to return}"""
    def factory(name, system_instruction=None, generation_config=None):
        calls.append((name, system_instruction, generation_config))
        model = mock.Mock()

        def generate_content(prompt, request_options=None):
            outcome = behaviour[name]
            if isinstance(outcome, Exception):
                raise outcome
            return FakeResponse(outcome)
        model.generate_content = generate_content
        return model
    return factory


class ConfigureTests(unittest.TestCase):
    def test_sdk_is_configured_once_per_key(self):
        gemini._configured_key = None
        with mock.patch("google.generativeai.configure") as configure:
            for _ in range(5):
                gemini.configure("key-a")
            gemini.configure("key-b")
        self.assertEqual([c.kwargs["api_key"] for c in configure.call_args_list], ["key-a", "key-b"])


class GenerateTextTests(unittest.TestCase):
    def setUp(self):
        gemini._configured_key = "k"  # skip real configuration
        patcher = mock.patch.object(gemini.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, behaviour, **kwargs):
        calls = []
        with mock.patch("google.generativeai.GenerativeModel", fake_model_factory(behaviour, calls)):
            return gemini.generate_text("hi", models=list(behaviour), **kwargs), calls

    def test_retired_model_falls_through_to_the_next(self):
        (text, model), calls = self.run_with(
            {"old": gexc.NotFound("no longer available to new users"), "new": "hello"}, return_model=True)
        self.assertEqual((text, model), ("hello", "new"))
        self.assertEqual([c[0] for c in calls], ["old", "new"])

    def test_busy_model_falls_through_too(self):
        text, _ = self.run_with({"a": gexc.ServiceUnavailable("high demand"), "b": "ok"})
        self.assertEqual(text, "ok")

    def test_first_working_model_is_used_and_json_mode_is_requested(self):
        text, calls = self.run_with({"a": "{}", "b": "unused"}, json_mode=True, system="be brief")
        self.assertEqual(text, "{}")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "be brief")
        self.assertEqual(calls[0][2]["response_mime_type"], "application/json")
        self.assertEqual(calls[0][2]["temperature"], 0)

    def test_everything_down_retries_the_list_then_raises(self):
        calls = []
        behaviour = {"a": gexc.ServiceUnavailable("down"), "b": gexc.NotFound("gone")}
        with mock.patch("google.generativeai.GenerativeModel", fake_model_factory(behaviour, calls)):
            with self.assertRaises(gexc.NotFound):
                gemini.generate_text("hi", models=["a", "b"])
        self.assertEqual(len(calls), 6)  # 3 rounds x 2 models

    def test_other_errors_are_not_swallowed(self):
        with self.assertRaises(gexc.InvalidArgument):
            self.run_with({"a": gexc.InvalidArgument("bad request"), "b": "ok"})

    def test_default_model_list_does_not_contain_the_retired_model(self):
        self.assertNotIn("gemini-2.5-flash", gemini.TEXT_MODELS)
        self.assertGreaterEqual(len(gemini.TEXT_MODELS), 2)


class SummaryTests(unittest.TestCase):
    def test_analyze_call_uses_the_assistants_prompt_and_handles_empty_input(self):
        import services
        with mock.patch.object(services, "generate_text", return_value="SUM") as gen:
            self.assertEqual(services.analyze_call("AI Speech: hi", "List action items"), "SUM")
            self.assertIn("List action items", gen.call_args.kwargs["system"])
            self.assertIn("Summarize ONLY", (services.analyze_call("x") and gen.call_args.kwargs["system"]))
        self.assertIn("No summary available", services.analyze_call(""))


if __name__ == "__main__":
    unittest.main()
