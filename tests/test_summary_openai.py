"""Structured call summaries with OpenAI. The real OpenAI SDK runs against a fake server (httpx MockTransport), so the
request shape and the structured parsing are tested without a key or network access."""
import json
import os
import sys
import unittest
from unittest import mock

import httpx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))
os.environ.setdefault("GOOGLE_API_KEY", "test")

import services  # noqa: E402
from schemas import CallAnalysis  # noqa: E402

TRANSCRIPT = ("AI Speech: Hello! This is the Sunrise Family Clinic receptionist.\n"
              "User Speech: How much is a specialist consultation?\nAI Speech: 800 rupees.\nUser Speech: Is there any discount?")
ANALYSIS = {"summary": "The caller asked about specialist fees and a discount.", "caller_intent": "find the consultation price",
            "topics": ["consultation fee", "discount"], "sentiment": "neutral", "outcome": "partially_resolved",
            "action_items": [], "unanswered_questions": ["Is there any discount?"], "follow_up_needed": False}


def fake_openai(captured, content=None, refusal=None):
    from openai import OpenAI

    def handler(request):
        captured["body"] = json.loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        message = {"role": "assistant", "content": None if refusal else json.dumps(content or ANALYSIS), "refusal": refusal}
        return httpx.Response(200, json={"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
                                         "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    return OpenAI(api_key="test-key", base_url="https://openai.example/v1", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(handler)))


class OpenAIRequestTests(unittest.TestCase):
    def test_the_request_asks_for_strict_structured_output_with_the_transcript(self):
        seen = {}
        with mock.patch.dict(os.environ, {"OPENAI_SUMMARY_MODEL": ""}):
            result = services.analyze_with_openai(TRANSCRIPT, client=fake_openai(seen))
        body = seen["body"]
        self.assertEqual(body["model"], "gpt-4o-mini")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][1]["content"], TRANSCRIPT)
        self.assertEqual(seen["authorization"], "Bearer test-key")
        fmt = body["response_format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertTrue(fmt["json_schema"]["strict"])
        schema = fmt["json_schema"]["schema"]
        fields = {"summary", "caller_intent", "topics", "sentiment", "outcome", "action_items", "unanswered_questions", "follow_up_needed"}
        self.assertEqual(set(schema["properties"]), fields)
        self.assertEqual(set(schema["required"]), fields)  # strict mode needs every field required
        self.assertEqual(schema["properties"]["sentiment"]["enum"], ["positive", "neutral", "negative", "mixed"])
        self.assertIsInstance(result, CallAnalysis)
        self.assertEqual(result.model_dump(), ANALYSIS)

    def test_the_model_is_configurable_and_a_custom_prompt_shapes_the_summary_field(self):
        seen = {}
        with mock.patch.dict(os.environ, {"OPENAI_SUMMARY_MODEL": "gpt-test"}):
            services.analyze_with_openai(TRANSCRIPT, "Write the summary as one sentence in French.", client=fake_openai(seen))
        self.assertEqual(seen["body"]["model"], "gpt-test")
        self.assertIn("Write the summary as one sentence in French.", seen["body"]["messages"][0]["content"])
        self.assertIn("`summary` field", seen["body"]["messages"][0]["content"])

    def test_a_refusal_is_an_error_not_an_empty_summary(self):
        with self.assertRaises(ValueError):
            services.analyze_with_openai(TRANSCRIPT, client=fake_openai({}, refusal="I can't help with that."))

    def test_an_invalid_value_from_the_model_is_rejected_by_the_schema(self):
        bad = {**ANALYSIS, "sentiment": "ecstatic"}
        with self.assertRaises(Exception):
            services.analyze_with_openai(TRANSCRIPT, client=fake_openai({}, content=bad))


class ProviderChoiceTests(unittest.TestCase):
    def provider(self, **env):
        with mock.patch.dict(os.environ, {"SUMMARY_PROVIDER": "", "OPENAI_API_KEY": "", **env}):
            return services.summary_provider()

    def test_auto_uses_openai_only_when_a_key_is_set(self):
        self.assertEqual(self.provider(), "gemini")
        self.assertEqual(self.provider(OPENAI_API_KEY="sk-test"), "openai")
        self.assertEqual(self.provider(SUMMARY_PROVIDER="auto", OPENAI_API_KEY="sk-test"), "openai")

    def test_the_choice_can_be_forced_and_nonsense_falls_back_to_gemini(self):
        self.assertEqual(self.provider(SUMMARY_PROVIDER="gemini", OPENAI_API_KEY="sk-test"), "gemini")
        self.assertEqual(self.provider(SUMMARY_PROVIDER="openai"), "openai")
        self.assertEqual(self.provider(SUMMARY_PROVIDER="claude"), "gemini")


class SummarizeTranscriptTests(unittest.TestCase):
    def test_openai_gives_text_and_a_structured_analysis(self):
        with mock.patch.dict(os.environ, {"SUMMARY_PROVIDER": "openai"}), \
                mock.patch.object(services, "analyze_with_openai", return_value=CallAnalysis(**ANALYSIS)):
            text, analysis = services.summarize_transcript(TRANSCRIPT)
        self.assertEqual(text, ANALYSIS["summary"])
        self.assertEqual(analysis, ANALYSIS)

    def test_an_openai_failure_falls_back_to_gemini_text(self):
        with mock.patch.dict(os.environ, {"SUMMARY_PROVIDER": "openai"}), \
                mock.patch.object(services, "analyze_with_openai", side_effect=RuntimeError("rate limited")), \
                mock.patch.object(services, "analyze_call", return_value="Gemini summary"):
            self.assertEqual(services.summarize_transcript(TRANSCRIPT), ("Gemini summary", None))

    def test_gemini_provider_never_touches_openai(self):
        with mock.patch.dict(os.environ, {"SUMMARY_PROVIDER": "gemini"}), \
                mock.patch.object(services, "analyze_with_openai", side_effect=AssertionError("must not be called")), \
                mock.patch.object(services, "analyze_call", return_value="Gemini summary"):
            self.assertEqual(services.summarize_transcript(TRANSCRIPT), ("Gemini summary", None))


if __name__ == "__main__":
    unittest.main()
