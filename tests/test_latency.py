"""Tests for the latency tooling: percentiles, per-turn call timing, the agent's event wiring and the benchmark's
measuring / reporting logic. No API keys, no model download, no phone line: stand-ins are used throughout."""
import asyncio
import importlib.util
import os
import random
import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from rag.latency import RAG_TOOL, SustainedVoice, TurnTracker, percentile, summarize  # noqa: E402


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_module("bench_latency", "scripts/bench_latency.py")


class PercentileTests(unittest.TestCase):
    def test_matches_numpy_on_random_data(self):
        rng = random.Random(1)
        for n in (2, 3, 10, 101, 500):
            values = [rng.uniform(0, 1000) for _ in range(n)]
            for p in (0, 1, 50, 95, 99, 100):
                self.assertAlmostEqual(percentile(values, p), float(np.percentile(values, p)), places=9, msg=f"n={n} p={p}")

    def test_edge_cases(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([7], 99), 7.0)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([5, 1, 3], 100), 5.0)  # input order does not matter

    def test_summarize(self):
        s = summarize(list(range(1, 101)))
        self.assertEqual((s["n"], s["max"], s["p50"]), (100, 100, 50.5))
        self.assertAlmostEqual(s["p95"], 95.05, places=1)
        self.assertEqual(s["mean"], 50.5)
        self.assertIsNone(summarize([]))  # no data is reported as no data, not as zero


class Clock:
    """Hand-set clock so turn timings are exact."""
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TurnTrackerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.t = TurnTracker(clock=self.clock)

    def at(self, now, fn, *args):
        self.clock.now = now
        return fn(*args)

    def test_simple_turn_is_silence_to_speech(self):
        self.at(10.0, self.t.user_state, "listening", "speaking")
        self.at(12.0, self.t.user_state, "speaking", "listening")
        turn = self.at(12.75, self.t.agent_state, "thinking", "speaking")
        self.assertEqual((turn["turn"], turn["response_ms"], turn["tools"]), (1, 750.0, []))

    def test_greeting_and_reprompt_are_not_turns(self):
        self.assertIsNone(self.at(1.0, self.t.agent_state, "idle", "speaking"))  # greeting: nobody asked
        self.at(5.0, self.t.agent_state, "speaking", "listening")
        self.assertIsNone(self.at(9.0, self.t.agent_state, "listening", "speaking"))  # re-prompt after silence
        self.assertEqual(self.t.turns, [])

    def test_tool_finishing_before_the_agent_speaks_belongs_to_that_turn(self):
        self.at(0.0, self.t.user_state, "speaking", "listening")
        self.t.tool_done(RAG_TOOL, 0.0143)
        self.at(1.5, self.t.agent_state, "thinking", "speaking")
        s = self.t.summary()
        self.assertEqual(s["turns"][0]["rag_ms"], 14.3)
        self.assertEqual((s["turns_with_rag"], s["rag_ms"]["max"]), (1, 14.3))

    def test_tool_finishing_after_a_filler_phrase_is_attached_to_the_turn_already_started(self):
        self.at(0.0, self.t.user_state, "speaking", "listening")
        self.at(0.4, self.t.agent_state, "thinking", "speaking")  # "one moment ..."
        self.t.tool_done(RAG_TOOL, 0.02)
        self.assertEqual(self.t.summary()["turns"][0]["rag_ms"], 20.0)
        self.assertEqual(self.t.summary()["turns"][0]["response_ms"], 400.0)

    def test_tool_with_no_caller_turn_is_ignored(self):
        self.t.tool_done(RAG_TOOL, 0.01)  # e.g. during the greeting
        self.assertEqual(self.t.summary()["turns"], [])

    def test_late_tool_does_not_leak_into_the_next_turn(self):
        self.at(0.0, self.t.user_state, "speaking", "listening")
        self.at(1.0, self.t.agent_state, "thinking", "speaking")
        self.at(3.0, self.t.user_state, "listening", "speaking")  # caller speaks again: turn 1 is closed
        self.t.tool_done(RAG_TOOL, 0.5)
        self.assertEqual(self.t.summary()["turns"][0]["tools"], [])

    def test_turns_are_measured_from_the_callers_audio_when_gemini_sends_no_speech_events(self):
        """Gemini may report the caller speaking once and then nothing; later turns must still be timed."""
        for t in (10.0, 10.01, 10.02):                      # caller voice frames, last one at 10.02 s
            self.at(t, self.t.voice_heard)
        turn = self.at(11.1, self.t.agent_state, "listening", "speaking")
        self.assertEqual((turn["turn"], turn["response_ms"]), (1, 1080.0))
        self.at(11.5, self.t.agent_state, "speaking", "listening")
        for t in (20.0, 20.4):                              # a second question, again with no user_state events at all
            self.at(t, self.t.voice_heard)
        self.t.tool_done(RAG_TOOL, 0.046)
        turn = self.at(21.5, self.t.agent_state, "thinking", "speaking")
        self.assertEqual((turn["turn"], turn["response_ms"], turn["tools"]), (2, 1100.0, [{"name": RAG_TOOL, "ms": 46.0}]))

    def test_late_speech_events_from_gemini_do_not_move_the_clock_once_audio_is_measured(self):
        """Timings from a live call: the caller stopped at 04.64 s, Gemini reported 'caller speaking' late, at 05.86 s, and
        the agent started speaking at 10.30 s. The response time is 5.66 s, not the 4.44 s the late event gives."""
        t0 = 1000.0
        for dt in (0.0, 1.0, 2.0, 3.0, 3.64):                      # caller's audible frames 01.00 .. 04.64
            self.at(t0 + dt, self.t.voice_heard)
        self.at(t0 + 4.859, self.t.user_state, "listening", "speaking")  # Gemini's late "started speaking" (05.859)
        turn = self.at(t0 + 9.301, self.t.agent_state, "listening", "speaking")  # agent speaks at 10.301
        self.assertEqual(turn["response_ms"], 5661.0)

    def test_user_state_events_still_work_when_no_audio_is_available(self):
        self.at(0.0, self.t.user_state, "speaking", "listening")
        self.assertEqual(self.at(1.0, self.t.agent_state, "listening", "speaking")["response_ms"], 1000.0)

    def test_a_reprompt_is_not_counted_as_an_answer(self):
        self.at(5.0, self.t.voice_heard)
        self.t.reprompt_started()                            # 6 s later the agent asks "are you still there?"
        self.assertIsNone(self.at(11.0, self.t.agent_state, "listening", "speaking"))
        self.assertEqual(self.t.turns, [])
        turn = self.at(12.3, self.t.agent_state, "thinking", "speaking")  # the real answer finally comes
        self.assertEqual(turn["response_ms"], 7300.0)        # honest: measured from when the caller stopped talking

    def test_caller_audio_during_the_agents_answer_starts_a_new_turn_afterwards(self):
        self.at(1.0, self.t.voice_heard)
        self.at(2.0, self.t.agent_state, "listening", "speaking")
        self.at(5.0, self.t.voice_heard)                      # caller talks over / after the answer
        self.assertEqual(self.at(6.0, self.t.agent_state, "listening", "speaking")["response_ms"], 1000.0)
        self.assertEqual(len(self.t.turns), 2)

    def test_agent_speech_without_a_waiting_caller_is_not_a_turn(self):
        self.assertIsNone(self.at(3.0, self.t.agent_state, "initializing", "speaking"))  # the greeting
        self.at(4.0, self.t.agent_state, "speaking", "listening")
        self.assertIsNone(self.at(5.0, self.t.agent_state, "listening", "speaking"))     # a second sentence of the same answer

    def test_caller_resuming_before_the_reply_restarts_the_wait(self):
        self.at(0.0, self.t.user_state, "speaking", "listening")   # pause...
        self.t.tool_done(RAG_TOOL, 0.01)                              # ...tool for an unanswered fragment
        self.at(1.0, self.t.user_state, "listening", "speaking")   # ...caller carries on
        self.at(3.0, self.t.user_state, "speaking", "listening")
        turn = self.at(3.5, self.t.agent_state, "thinking", "speaking")
        self.assertEqual((turn["response_ms"], turn["tools"]), (500.0, []))

    def test_summary_over_several_turns(self):
        for i, (gap, tool) in enumerate([(0.8, None), (1.2, 0.01), (2.0, 0.03)]):
            base = i * 100.0
            self.at(base, self.t.user_state, "speaking", "listening")
            if tool:
                self.t.tool_done(RAG_TOOL, tool)
            self.at(base + gap, self.t.agent_state, "thinking", "speaking")
            self.at(base + gap + 3, self.t.agent_state, "speaking", "listening")
        s = self.t.summary()
        self.assertEqual([t["response_ms"] for t in s["turns"]], [800.0, 1200.0, 2000.0])
        self.assertEqual((s["response_ms"]["p50"], s["response_ms"]["max"], s["response_ms"]["n"]), (1200.0, 2000.0, 3))
        self.assertEqual((s["turns_with_rag"], s["rag_ms"]["max"]), (2, 30.0))
        self.assertIsNone(s["turns"][0]["rag_ms"])

    def test_empty_call_summary_has_no_stats_instead_of_zeros(self):
        s = TurnTracker().summary()
        self.assertEqual((s["turns"], s["response_ms"], s["rag_ms"], s["turns_with_rag"]), ([], None, None, 0))

    def test_summary_is_json_serialisable(self):
        import json
        self.at(0.0, self.t.user_state, "speaking", "listening")
        self.at(1.0, self.t.agent_state, "thinking", "speaking")
        json.dumps(self.t.summary())


class SustainedVoiceTests(unittest.TestCase):
    def feed(self, voice, pattern, frame_ms=10):
        """pattern: [(voiced, milliseconds), ...]; returns the times (ms, frame ends) counted as speech."""
        now, counted = 0, []
        for voiced, ms in pattern:
            for _ in range(ms // frame_ms):
                now += frame_ms
                if voice.update(voiced, frame_ms):
                    counted.append(now)
        return counted

    def test_a_click_is_not_speech(self):
        self.assertEqual(self.feed(SustainedVoice(), [(False, 200), (True, 20), (False, 200)]), [])

    def test_clicks_spread_out_never_add_up(self):
        self.assertEqual(self.feed(SustainedVoice(), [(True, 40), (False, 200)] * 5), [])

    def test_speech_counts_after_100_ms_and_to_its_last_frame(self):
        counted = self.feed(SustainedVoice(), [(True, 300), (False, 200)])
        self.assertEqual((counted[0], counted[-1]), (100, 300))

    def test_short_dips_inside_a_word_do_not_restart_the_count(self):
        counted = self.feed(SustainedVoice(), [(True, 60), (False, 40), (True, 60), (False, 40), (True, 30)])
        self.assertEqual((counted[0], counted[-1]), (140, 230))

    def test_the_first_60_ms_of_new_speech_do_not_move_the_clock(self):
        # a late reply starting just as the caller began the next question was stored as a 4 ms turn
        clock, voice = Clock(), SustainedVoice()
        tracker = TurnTracker(clock=clock)
        for voiced, ms in [(True, 800), (False, 1100), (True, 60)]:
            for _ in range(ms // 10):
                clock.now += 0.01
                if voice.update(voiced, 10):
                    tracker.voice_heard()
        turn = tracker.agent_state("listening", "speaking")
        self.assertAlmostEqual(turn["response_ms"], 1160, delta=1)


class AgentWiringTests(unittest.TestCase):
    """The agent's event handlers, with a fake session standing in for LiveKit."""

    @classmethod
    def setUpClass(cls):
        try:
            with mock.patch("dotenv.load_dotenv"):  # do not load the real .env into the test process
                cls.agent = load_module("agent_under_test", "agent/agent/agent.py")
        except ImportError as exc:  # livekit not installed
            raise unittest.SkipTest(f"agent dependencies not installed: {exc}")

    def make_session(self):
        handlers = {}
        session = SimpleNamespace(on=lambda event, fn: handlers.setdefault(event, []).append(fn))
        return session, handlers

    def test_turns_are_timed_from_the_two_state_events_and_logged(self):
        clock = Clock()
        tracker = TurnTracker(clock=clock)
        session, handlers = self.make_session()
        logged = []
        self.agent.wire_latency(session, tracker, log=logged.append)
        self.assertEqual(set(handlers), {"user_state_changed", "agent_state_changed"})

        clock.now = 5.0
        handlers["user_state_changed"][0](SimpleNamespace(old_state="speaking", new_state="listening"))
        clock.now = 5.9
        handlers["agent_state_changed"][0](SimpleNamespace(old_state="thinking", new_state="speaking"))
        self.assertEqual(tracker.turns[0]["response_ms"], 900.0)
        self.assertIn("TURN 1: 900 ms", logged[0])

    def test_a_tracking_bug_never_breaks_the_call(self):
        broken = mock.Mock()
        broken.user_state.side_effect = RuntimeError("boom")
        broken.agent_state.side_effect = RuntimeError("boom")
        session, handlers = self.make_session()
        self.agent.wire_latency(session, broken, log=lambda m: None)
        handlers["user_state_changed"][0](SimpleNamespace(old_state="speaking", new_state="listening"))  # must not raise
        handlers["agent_state_changed"][0](SimpleNamespace(old_state="thinking", new_state="speaking"))

    def test_agent_reports_latency_with_the_call_and_times_the_search_tool(self):
        source = open(os.path.join(ROOT, "agent", "agent", "agent.py"), encoding="utf-8").read()
        self.assertIn('"latency": latency.summary()', source)
        self.assertIn("latency.tool_done(RAG_TOOL", source)
        self.assertIn("wire_latency(session, latency)", source)
        self.assertIn("voice.update(frame_level(event.frame.data) > VOICE_LEVEL, frame_ms)", source)


class SamplingTests(unittest.TestCase):
    def test_cycles_through_questions_and_is_reproducible(self):
        qs = ["a", "b", "c"]
        out = bench.sample_queries(qs, 10, seed=3)
        self.assertEqual(len(out), 10)
        self.assertEqual(sorted(out[:3]), qs)  # every question appears once per round
        self.assertEqual(out, bench.sample_queries(qs, 10, seed=3))
        self.assertNotEqual(out, bench.sample_queries(qs, 10, seed=4))

    def test_benchmark_questions_are_english_only_and_unique(self):
        qs = bench.english_questions(with_needles=True)
        self.assertGreaterEqual(len(qs), 25)
        self.assertEqual(len(qs), len(set(qs)))
        self.assertFalse(any(any(ord(ch) > 0x900 for ch in q) for q in qs), "Devanagari question leaked in")


class MeasuringTests(unittest.TestCase):
    def test_components_are_timed_per_query_and_warmup_is_not_recorded(self):
        calls = {"embed": 0}

        def embed(q):
            calls["embed"] += 1
            time.sleep(0.002)
            return [1.0]

        s = bench.measure_components(embed, lambda q: None, lambda qv: None, lambda q: time.sleep(0.004),
                                     queries=["x"] * 12, warmup_queries=["w"] * 5)
        self.assertEqual(calls["embed"], 17)  # 5 warm-up + 12 measured
        self.assertEqual({k: len(v) for k, v in s.items()}, {k: 12 for k in
                         ("query_embedding", "keyword_search", "vector_search", "full_search")})
        self.assertGreaterEqual(min(s["query_embedding"]), 1.5)   # ms: really measured, not made up
        self.assertGreaterEqual(min(s["full_search"]), 3.5)
        self.assertLess(max(s["keyword_search"]), 2.0)

    def test_concurrency_counts_every_query_and_queues_beyond_the_thread_limit(self):
        def search(q):
            time.sleep(0.01)

        result = asyncio.run(bench.run_concurrency(search, ["a", "b"], calls=6, per_call=5))
        self.assertEqual((result["calls"], result["queries"]), (6, 30))
        self.assertGreater(result["throughput_qps"], 0)
        self.assertEqual(result["latency_ms"]["n"], 30)
        self.assertGreaterEqual(result["latency_ms"]["p50"], 9.0)

    def test_overload_shows_up_as_higher_latency(self):
        """One worker thread and 8 simultaneous calls: later searches wait in the queue, and the numbers say so."""
        import concurrent.futures

        async def go():
            asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
            return await bench.run_concurrency(lambda q: time.sleep(0.01), ["a"], calls=8, per_call=3)

        busy = asyncio.run(go())
        alone = asyncio.run(bench.run_concurrency(lambda q: time.sleep(0.01), ["a"], calls=1, per_call=3))
        self.assertGreater(busy["latency_ms"]["p95"], 3 * alone["latency_ms"]["p95"])
        self.assertEqual(busy["executor_threads"], 1)

    def test_think_time_is_applied_between_questions(self):
        started = time.perf_counter()
        asyncio.run(bench.run_concurrency(lambda q: None, ["a"], calls=1, per_call=4, think_ms=30))
        self.assertGreaterEqual(time.perf_counter() - started, 0.055)  # 4 pauses of at least 0.5 x 30 ms

    def test_pauses_are_randomised_around_the_think_time(self):
        rng = random.Random(7)
        pauses = [bench.jitter_ms(rng, 3000) for _ in range(5000)]
        self.assertGreaterEqual(min(pauses), 1500)
        self.assertLessEqual(max(pauses), 4500)
        self.assertAlmostEqual(sum(pauses) / len(pauses), 3000, delta=60)
        self.assertGreater(len({round(p) for p in pauses}), 1000)  # not a constant, so callers drift apart

    def test_callers_do_not_search_in_lockstep_when_pausing(self):
        starts = []
        asyncio.run(bench.run_concurrency(lambda q: starts.append(time.perf_counter()), ["a"], calls=20, per_call=1, think_ms=200))
        spread = max(starts) - min(starts)
        self.assertGreater(spread, 0.08)  # 20 first questions spread over about 200 ms, not fired at the same instant

    def test_without_think_time_every_call_starts_at_once(self):
        starts = []
        asyncio.run(bench.run_concurrency(lambda q: starts.append(time.perf_counter()), ["a"], calls=10, per_call=1, think_ms=0))
        self.assertLess(max(starts) - min(starts), 0.05)


class MachineInfoTests(unittest.TestCase):
    KEYS = {"cpu", "cores_logical", "cores_physical", "ram_gb", "os", "python", "onnxruntime", "onnxruntime_providers",
            "fastembed", "numpy", "load_average_at_start", "OMP_NUM_THREADS", "in_container"}

    def test_has_every_field(self):
        info = bench.machine_info()
        self.assertEqual(set(info), self.KEYS)
        self.assertTrue(info["python"].startswith(str(sys.version_info.major)))

    def test_unreadable_values_are_reported_as_unknown_not_invented(self):
        with mock.patch.object(bench, "_run", return_value=None), mock.patch("platform.processor", return_value=""):
            info = bench.machine_info()
        if bench.platform.system() == "Darwin":
            self.assertEqual((info["cpu"], info["ram_gb"], info["cores_physical"]), ("unknown", "unknown", "unknown"))


def fake_results(fewer=False):
    stats = lambda p50: {"n": 300, "mean": p50 + 0.1, "p50": p50, "p95": p50 * 2, "p99": p50 * 3, "max": p50 * 5}  # noqa: E731
    return {
        "generated": "2026-01-01T00:00:00", "fewer_queries_than_minimum": fewer,
        "machine": {"cpu": "Test CPU", "cores_logical": 8, "cores_physical": 4, "ram_gb": 16.0, "os": "TestOS", "python": "3.11.0",
                    "onnxruntime": "1.0", "onnxruntime_providers": ["CPUExecutionProvider"], "fastembed": "0.9.1", "numpy": "2.0",
                    "load_average_at_start": [0.5, 0.4, 0.3], "OMP_NUM_THREADS": "not set"},
        "args": {"queries": 300, "warmup": 20, "per_call": 50, "think_ms": 0, "seed": 42, "concurrency": [1, 5],
                 "corpus_mb": [1.0], "embedding": "local BAAI/bge-small-en-v1.5", "search_mode": "hybrid"},
        "model_load": {"provider": "local", "model": "m", "model_dir": "/x", "files_already_on_disk": True, "first_load_ms": 900.0,
                       "first_load_includes_download": False, "reload_from_disk_ms": 850.0, "first_query_after_load_ms": 60.0,
                       "model_variant_loaded": "Qdrant/test-onnx-Q (model_optimized.onnx)", "session_providers_used": ["CPUExecutionProvider"]},
        "corpora": [{"corpus_mb": 1.0, "chunks": 1200, "distinct_questions": 32, "queries": 300, "warmup_queries": 20,
                     "indexing": {"seconds": 12.5, "chunks_per_s": 96.0}, "reader_open_and_keyword_index_ms": 200.0,
                     "components": {"query_embedding": stats(10.0), "keyword_search": stats(0.5), "vector_search": stats(1.0),
                                    "full_search": stats(12.0)},
                     "concurrency": [{"calls": 1, "queries": 50, "wall_s": 1.0, "throughput_qps": 50.0, "executor_threads": 12, "latency_ms": stats(12.0)},
                                     {"calls": 5, "queries": 250, "wall_s": 3.0, "throughput_qps": 83.3, "executor_threads": 12, "latency_ms": stats(30.0)}]}],
    }


class ReportTests(unittest.TestCase):
    def test_text_table_contains_every_measured_row(self):
        text = bench.render_text(fake_results())
        for expected in ("Test CPU", "Query embedding", "Keyword search", "Vector search", "Full KnowledgeBase.search",
                         "simultaneous calls", "83.3", "Not measured here", "Qdrant/test-onnx-Q", "CPUExecutionProvider"):
            self.assertIn(expected, text)

    def test_markdown_has_machine_tables_and_caveats(self):
        md = bench.render_markdown(fake_results())
        for expected in ("## Machine", "Test CPU", "## Model load", "ONNX providers the session really uses", "### Per step (milliseconds)", "### Simultaneous calls",
                         "| 5 | 250 | 83.3 |", "What this does not measure", "nothing is estimated"):
            self.assertIn(expected, md)
        self.assertNotIn("Fewer than", md)

    def test_short_runs_are_flagged_in_the_report(self):
        self.assertIn("Fewer than 200 queries", bench.render_markdown(fake_results(fewer=True)))

    def test_api_embeddings_have_no_model_load_to_report(self):
        r = fake_results()
        r["model_load"] = {"provider": "gemini", "note": "not applicable: embeddings come from an API, no local model is loaded"}
        self.assertIn("not applicable", bench.render_text(r))
        self.assertIn("not applicable", bench.render_markdown(r))

    def test_default_labels_say_how_callers_behave(self):
        self.assertEqual(bench.default_label({"args": {"think_ms": 0}}), "stress test (no pause between questions)")
        self.assertEqual(bench.default_label({"args": {"think_ms": 3000}}), "realistic (3 s think time)")

    def test_report_holds_every_saved_run_side_by_side_with_nested_headings(self):
        import json
        import tempfile
        out = tempfile.mkdtemp()
        stress = fake_results()
        realistic = fake_results()
        realistic["args"]["think_ms"] = 3000
        realistic["run_label"] = "realistic (3 s think time)"
        realistic["note"] = "Docker Desktop VM, 10 CPUs"
        realistic["machine"]["in_container"] = True
        json.dump(stress, open(os.path.join(out, "latency.json"), "w"))
        json.dump(realistic, open(os.path.join(out, "latency-realistic.json"), "w"))
        runs = bench.collect_runs(out)
        self.assertEqual([r["run_label"] for r in runs],
                         ["stress test (no pause between questions)", "realistic (3 s think time)"])  # old files get a derived label
        md = bench.render_report(runs)
        for expected in ("# Search latency benchmark", "## Run: stress test (no pause between questions)",
                         "## Run: realistic (3 s think time)", "### Machine", "#### Per step (milliseconds)",
                         "| Inside a container | yes |", "| Note | Docker Desktop VM, 10 CPUs |"):
            self.assertIn(expected, md)
        self.assertEqual(md.count("# Search latency benchmark"), 1)  # the per-run title is not repeated
        self.assertEqual(md.count("### Machine"), 2)

    def test_cli_refuses_too_few_queries_unless_explicitly_allowed(self):
        with self.assertRaises(SystemExit):
            bench.parse_args(["--queries", "50"])
        self.assertEqual(bench.parse_args(["--queries", "50", "--allow-fewer-queries"]).queries, 50)
        a = bench.parse_args(["--corpus-mb", "1,5", "--concurrency", "1,5,10,20"])
        self.assertEqual((a.corpus_mb, a.concurrency, a.queries), ([1.0, 5.0], [1, 5, 10, 20], 300))


if __name__ == "__main__":
    unittest.main()
