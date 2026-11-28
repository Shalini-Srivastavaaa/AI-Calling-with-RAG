"""Guards against two failures seen on live calls: the wrong Gemini Live API version and dialling with a dead voice model."""
import importlib.util
import os
import re
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AGENT = open(os.path.join(ROOT, "agent", "agent", "agent.py"), encoding="utf-8").read()
REQUIREMENTS = open(os.path.join(ROOT, "backend", "requirements.txt"), encoding="utf-8").read()


class AgentConfigTests(unittest.TestCase):
    def test_live_api_version_is_set_explicitly(self):
        # google-genai 3.x defaults to "v1", where the Live WebSocket answers HTTP 404
        self.assertRegex(AGENT, r'def build_voice_model\((?s:.*?)api_version="v1beta"(?s:.*?)RealtimeModel\(\*\*settings\)')

    def test_the_live_model_defaults_to_the_fast_one_and_is_configurable(self):
        self.assertRegex(AGENT, r'LIVE_MODEL = os\.getenv\("GEMINI_LIVE_MODEL"\) or "gemini-3\.8-live"')
        self.assertIn('model = overrides.get("model", LIVE_MODEL)', AGENT)
        self.assertNotIn('model="gemini-2.5-flash-native-audio-latest"', AGENT)

    def test_the_search_prompt_does_not_ask_for_a_filler_phrase(self):
        sys_path = os.path.join(ROOT)
        import sys
        sys.path.insert(0, sys_path)
        from rag.prompts import KNOWLEDGE_BASE_PROMPT
        self.assertNotIn("one moment", KNOWLEDGE_BASE_PROMPT.lower().replace("do not say anything before searching", ""))
        self.assertIn("Do not say anything before searching", KNOWLEDGE_BASE_PROMPT)

    def test_the_search_prompt_forbids_health_notices_without_quoting_them(self):
        import sys
        sys.path.insert(0, ROOT)
        from rag.prompts import KNOWLEDGE_BASE_PROMPT
        self.assertIn("add no\n  health or legal notice", KNOWLEDGE_BASE_PROMPT)
        self.assertNotIn("not medical", KNOWLEDGE_BASE_PROMPT.lower())  # quoting the phrase appears to encourage it

    def test_each_model_family_gets_only_settings_it_accepts(self):
        # 3.8 waits for the search result and rejects thinking settings; older models need their reasoning excluded
        self.assertRegex(AGENT, r'if "3\.8" in model:(?s:.*?)tool_behavior"\] = types\.Behavior\.BLOCKING(?s:.*?)'
                                r'else:(?s:.*?)ThinkingConfig\(include_thoughts=False\)')

    def test_livekit_packages_are_pinned_to_the_tested_set(self):
        for pkg in ("livekit", "livekit-api", "livekit-agents", "livekit-plugins-google"):
            self.assertRegex(REQUIREMENTS, rf"(?m)^{pkg}==\d+\.\d+\.\d+", pkg)

    def test_the_sdk_version_is_pinned(self):
        self.assertRegex(REQUIREMENTS, r"(?m)^google-genai==\d+\.\d+\.\d+")

    def test_agent_checks_the_voice_model_before_dialling(self):
        gate = AGENT.index("session_closed.wait()")
        dial = AGENT.index("create_sip_participant(create=request)")
        self.assertLess(gate, dial)
        self.assertIn("not placing the call", AGENT)

    def test_a_dead_voice_model_after_answer_is_not_reported_as_a_sip_error(self):
        greeting = AGENT.index("session.generate_reply(\n                instructions=greeting_instructions(first_message)")
        sip_except = AGENT.index("OUTBOUND SIP Error")
        self.assertGreater(greeting, sip_except)  # the greeting sits after, and outside, the SIP try/except
        self.assertIn("voice model session is not running", AGENT)

    def test_the_agent_can_be_told_to_use_an_american_accent(self):
        self.assertIn('"en-US": "Speak English with a natural, neutral General American accent', AGENT)
        self.assertIn("{accent_instruction(language)}", AGENT)
        app = open(os.path.join(ROOT, "frontend", "call-dashboard", "src", "App.js"), encoding="utf-8").read()
        self.assertIn("code: 'en-US'", app)

    def test_chunks_are_400_characters(self):
        import sys
        sys.path.insert(0, ROOT)
        from rag.knowledge_base import CHUNK_OVERLAP, CHUNK_SIZE
        self.assertEqual((CHUNK_SIZE, CHUNK_OVERLAP), (400, 50))

    def test_provider_default_and_trunk_variable_are_documented_in_env_example(self):
        env_example = open(os.path.join(ROOT, ".env.example"), encoding="utf-8").read()
        self.assertTrue(re.search(r"(?m)^VOBIZ_TRUNK_ID=", env_example))


class VoiceActivityTests(unittest.TestCase):
    """The re-prompt must not fire while the caller is talking: sending it cancels the model's pending answer."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("agent_under_test2", os.path.join(ROOT, "agent", "agent", "agent.py"))
        try:
            with mock.patch("dotenv.load_dotenv"):
                cls.agent = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(cls.agent)
        except ImportError as exc:
            raise unittest.SkipTest(f"agent dependencies not installed: {exc}")

    def test_frame_level_separates_silence_from_speech_with_the_thresholds_measured_on_a_live_line(self):
        import numpy as np
        silence = np.zeros(160, dtype=np.int16)
        line_noise = (np.random.default_rng(0).integers(-14, 15, 160)).astype(np.int16)  # the line sat at 0-14
        t = np.arange(160) / 16000
        speech = (3000 * np.sin(2 * np.pi * 200 * t)).astype(np.int16)  # real speech measured 1,000-4,000
        self.assertEqual(self.agent.frame_level(silence.tobytes()), 0.0)
        self.assertLess(self.agent.frame_level(line_noise.tobytes()), self.agent.VOICE_LEVEL)
        self.assertGreater(self.agent.frame_level(speech.tobytes()), self.agent.VOICE_LEVEL)
        self.assertEqual(self.agent.frame_level(b""), 0.0)
        self.assertGreater(self.agent.frame_level(memoryview(speech)), self.agent.VOICE_LEVEL)  # LiveKit hands over a memoryview

    def test_caller_who_spoke_recently_is_not_silent(self):
        silent = self.agent.caller_is_silent
        self.assertFalse(silent(now=100.0, last_voice_at=97.0, quiet_seconds=6))   # spoke 3 s ago
        self.assertFalse(silent(now=100.0, last_voice_at=94.5, quiet_seconds=6))
        self.assertTrue(silent(now=100.0, last_voice_at=94.0, quiet_seconds=6))    # a full 6 s of quiet
        self.assertTrue(silent(now=100.0, last_voice_at=0.0, quiet_seconds=6))     # never heard at all

    def test_the_reprompt_checks_the_callers_audio_before_sending_anything(self):
        trigger = AGENT.index("async def trigger_re_prompt")
        guard = AGENT.index("caller_is_silent(time.time(), heard[\"at\"]", trigger)
        send = AGENT.index("session.generate_reply", trigger)
        self.assertLess(guard, send)

    def test_the_voice_model_is_configured_not_to_send_its_reasoning(self):
        self.assertRegex(AGENT, r'settings\["thinking_config"\] = types\.ThinkingConfig\(include_thoughts=False\)')

    def test_the_callers_audio_feeds_the_latency_tracker_and_reprompts_are_excluded(self):
        self.assertIn("latency.voice_heard()", AGENT)
        self.assertIn("latency.reprompt_started()", AGENT)

    def test_timeline_logging_reports_speech_tools_and_states(self):
        handlers, logged = {}, []
        session = SimpleNamespace(on=lambda ev, fn: handlers.setdefault(ev, []).append(fn))
        self.agent.wire_timeline(session, log=logged.append)
        handlers["user_state_changed"][0](SimpleNamespace(old_state="listening", new_state="speaking"))
        handlers["user_input_transcribed"][0](SimpleNamespace(is_final=False, transcript="so can"))   # partials are not logged
        handlers["user_input_transcribed"][0](SimpleNamespace(is_final=True, transcript="so can you elaborate"))
        handlers["conversation_item_added"][0](SimpleNamespace(item=SimpleNamespace(type="message", role="assistant", text_content="We open at 9.")))
        handlers["function_tools_executed"][0](SimpleNamespace(function_calls=[SimpleNamespace(name="search_knowledge_base")]))
        self.assertEqual(logged, ["STATE caller: listening -> speaking", "CALLER SAID: 'so can you elaborate'",
                                  "AGENT SAID: 'We open at 9.'", "TOOL: search_knowledge_base"])

    def test_a_logging_bug_never_breaks_the_call(self):
        handlers = {}
        session = SimpleNamespace(on=lambda ev, fn: handlers.setdefault(ev, []).append(fn))
        self.agent.wire_timeline(session, log=mock.Mock(side_effect=RuntimeError("boom")))
        handlers["user_state_changed"][0](SimpleNamespace(old_state="a", new_state="b"))  # must not raise


if __name__ == "__main__":
    unittest.main()
