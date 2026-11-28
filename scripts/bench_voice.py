"""Replay recorded caller questions to the voice model and time the answers, without placing a phone call.

    docker compose run --rm --no-deps -v "$PWD/scripts:/app/scripts:ro" agent \
        python scripts/bench_voice.py --wav recordings/room-XXXX.wav --configs baseline,vad300 --reps 2

The caller's audio (a recording made by the agent, caller side only) is cut into questions and played in real time into
a LiveKit AgentSession that uses the agent's own prompt, search tool and model settings. For each question it measures
the time from the last audible frame to the first audio of the answer, which is how calls are measured.
It does NOT include the phone network. It calls the real Gemini Live API, so it needs GOOGLE_API_KEY and uses quota.
"""
import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
import wave

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from rag.latency import TurnTracker, summarize  # noqa: E402

FRAME_MS = 20
AUDIBLE_LEVEL = 100   # RMS above which reply audio can be heard (generated silence is close to 0)


def load_agent():
    spec = importlib.util.spec_from_file_location("voice_agent", os.path.join(ROOT, "agent", "agent", "agent.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_questions(levels, threshold, frame_ms=FRAME_MS, max_gap_s=1.0, min_len_s=0.8):
    """(first_frame, end_frame) of each stretch of speech; pauses shorter than max_gap_s stay inside one question."""
    max_gap, min_len = int(max_gap_s * 1000 / frame_ms), int(min_len_s * 1000 / frame_ms)
    segments, start, last = [], None, None
    for i, level in enumerate(levels):
        if level <= threshold:
            continue
        if start is None:
            start = i
        elif i - last > max_gap:
            segments.append((start, last + 1))
            start = i
        last = i
    if start is not None:
        segments.append((start, last + 1))
    return [(a, b) for a, b in segments if b - a >= min_len]


def with_pause(question, pause_s, frame_bytes):
    """The same question with a silence inserted in the middle, to see whether the model cuts the caller off."""
    middle = (len(question) // frame_bytes // 2) * frame_bytes
    return question[:middle] + b"\x00" * (int(pause_s * 1000 / FRAME_MS) * frame_bytes) + question[middle:]


def configs():
    from google.genai import types

    def vad(ms):
        return {"realtime_input_config": types.RealtimeInputConfig(automatic_activity_detection=types.AutomaticActivityDetection(
            end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH, silence_duration_ms=ms))}

    def local_vad(silence_s):
        # this machine decides when the caller has finished (bundled Silero model) instead of Gemini's server
        def session():
            from livekit.agents import inference
            return {"vad": inference.VAD(min_silence_duration=silence_s), "turn_detection": "vad"}

        return {"model": {"realtime_input_config": types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True))}, "session": session}

    older = {"model": "gemini-3.1-flash-live-preview"}   # the model used before 3.8

    return {
        "baseline": {"model": {}},
        "live31": {"model": older},
        "nonblocking": {"model": {"tool_behavior": types.Behavior.NON_BLOCKING}},   # keep talking while the search runs
        "local_vad300": local_vad(0.3),
        "local_vad500": local_vad(0.5),
        "vad500": {"model": vad(500)},
        "vad300": {"model": vad(300)},
        "vad100": {"model": vad(100)},
        "live31_thinking_minimal": {"model": {**older, "thinking_config": types.ThinkingConfig(include_thoughts=False, thinking_level="minimal")}},
    }


async def run_session(agent_mod, name, config, questions, rate, args):
    from livekit import rtc
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice import io

    from rag.knowledge_base import KnowledgeBase

    frame_bytes = rate * FRAME_MS // 1000 * 2

    class CallerAudio(io.AudioInput):
        """Real-time audio: silence, except while a question is queued."""

        def __init__(self):
            super().__init__(label="bench-caller")
            self.pending, self.spoken_at, self.next_at = [], None, None

        async def __anext__(self):
            self.next_at = (self.next_at or time.perf_counter()) + FRAME_MS / 1000
            await asyncio.sleep(max(0, self.next_at - time.perf_counter()))
            data = self.pending.pop(0) if self.pending else None
            if data is not None and agent_mod.frame_level(data) > agent_mod.VOICE_LEVEL:
                self.spoken_at = time.perf_counter()
            data = (data or b"").ljust(frame_bytes, b"\x00")
            return rtc.AudioFrame(data=data, sample_rate=rate, num_channels=1, samples_per_channel=frame_bytes // 2)

    class Speaker(io.AudioOutput):
        """Notes when answer audio arrives and "plays" it for as long as it lasts."""

        def __init__(self):
            super().__init__(label="bench-speaker", capabilities=io.AudioOutputCapabilities(pause=False))
            self.starts, self.started, self.length, self.task = [], None, 0.0, None
            self.silences = {}   # start of a reply -> seconds of silence at the beginning of its audio

        async def capture_frame(self, frame):
            await super().capture_frame(frame)
            if self.started is None:
                self.started, self.length = time.perf_counter(), 0.0
                self.starts.append(self.started)
                self.on_playback_started(created_at=time.time())
            if self.started not in self.silences and agent_mod.frame_level(frame.data) > AUDIBLE_LEVEL:
                self.silences[self.started] = self.length
            self.length += frame.duration

        def flush(self):
            super().flush()
            if self.started is not None:
                self.task = asyncio.create_task(self._finish(self.started + self.length - time.perf_counter()))

        async def _finish(self, delay):
            await asyncio.sleep(max(0, delay))
            self._done(False)

        def _done(self, interrupted):
            if self.started is None:
                return
            played = min(self.length, time.perf_counter() - self.started)
            self.started = None
            self.on_playback_finished(playback_position=played, interrupted=interrupted)

        def clear_buffer(self):
            if self.task:
                self.task.cancel()
            self._done(True)

    knowledge_base = KnowledgeBase()
    knowledge_base.warm_up(args.assistant_id)
    role = args.role_prompt
    prompt = agent_mod.build_system_prompt(args.language, role, args.first_message)
    prompt, tools = agent_mod.add_knowledge(prompt, knowledge_base, args.assistant_id, TurnTracker())  # the agent's own code
    said, searches, errors = [], [], []
    caller, speaker = CallerAudio(), Speaker()
    session = AgentSession(llm=agent_mod.build_voice_model(args.voice, prompt, **config["model"]),
                           **(config["session"]() if "session" in config else {}))
    session.on("conversation_item_added", lambda e: getattr(e.item, "role", None) == "assistant"
               and (e.item.text_content or "").strip() and said.append((time.perf_counter(), e.item.text_content)))
    session.on("function_tools_executed", lambda e: searches.append(time.perf_counter()))
    session.on("error", lambda e: errors.append(str(e.error)[:200]))
    session.input.audio, session.output.audio = caller, speaker
    if args.trace:   # print what happens when, to check that each answer belongs to the question it is timed against
        zero = time.perf_counter()
        mark = lambda *what: print(f"TRACE {time.perf_counter() - zero:7.2f}", *what, flush=True)  # noqa: E731
        session.on("agent_state_changed", lambda e: mark("agent", e.new_state))
        session.on("user_input_transcribed", lambda e: e.is_final and mark("heard", repr(e.transcript)))
        session.on("conversation_item_added", lambda e: mark("item", getattr(e.item, "role", "?"), repr(getattr(e.item, "text_content", ""))[:110],
                                                             "interrupted" if getattr(e.item, "interrupted", False) else ""))
        speaker.on("playback_finished", lambda e: mark("audio end, played", round(e.playback_position, 2), "s", "interrupted" if e.interrupted else ""))
        speaker.on("playback_started", lambda e: mark("audio start"))
        caller.mark = mark
    await session.start(agent=Agent(instructions=prompt, tools=tools))
    rows = []

    async def say(label, instructions):
        """A line the agent says on its own (greeting, "are you still there?"), requested the way the agent does it."""
        first_start, first_said, asked = len(speaker.starts), len(said), time.perf_counter()
        try:
            await asyncio.wait_for(session.generate_reply(instructions=instructions), args.answer_timeout)
        except Exception as exc:
            print(json.dumps({"config": name, "error": f"{label}: {exc!r}"[:300]}), flush=True)
        await asyncio.sleep(2)   # the transcript can arrive just after the audio
        starts = speaker.starts[first_start:]
        row = {"config": name, "question": label, "turn": 0, "response_ms": None, "search_done_ms": None, "searched": False,
               "spoke_before_question_ended": False, "audio_starts_ms": [round((t - asked) * 1000) for t in starts],
               "answer": " ".join(text for _, text in said[first_said:]).strip(), "spoken_line": True}
        rows.append(row)
        print(json.dumps(row), flush=True)

    try:
        await asyncio.sleep(2)
        if args.agent_lines:
            await say("greeting", agent_mod.greeting_instructions(args.first_message))
            await asyncio.sleep(1.5)
        for number, (label, audio) in enumerate(questions, 1):
            first_start, first_said, first_search = len(speaker.starts), len(said), len(searches)
            caller.spoken_at = None
            asked = time.perf_counter()
            getattr(caller, "mark", lambda *a: None)("--- question", label, f"{len(audio) / 2 / rate:.1f}s")
            caller.pending = [audio[i:i + frame_bytes] for i in range(0, len(audio), frame_bytes)]
            while caller.pending:
                await asyncio.sleep(0.02)
            end = caller.spoken_at
            deadline = time.perf_counter() + args.answer_timeout
            while time.perf_counter() < deadline:   # until an answer has been heard to the end and things are quiet
                await asyncio.sleep(0.2)
                started = speaker.starts[first_start:]
                answered = bool(started) and started[-1] > max([end, *searches[first_search:]])  # speech after any search
                if (answered and speaker.started is None and session.agent_state == "listening"
                        and len(said) > first_said and time.perf_counter() - said[-1][0] > 3.0):
                    break
            started = speaker.starts[first_start:]
            early = [t for t in started if t < end]
            after = [t for t in started if t >= end]
            answer = " ".join(text for t, text in said[first_said:] if t > asked).strip()
            search = searches[first_search:]
            row = {"config": name, "question": label, "turn": number,
                   "response_ms": round((after[0] - end) * 1000) if after else None,
                   "audio_starts_ms": [round((t - end) * 1000) for t in after],   # more than one: e.g. a filler, then the answer
                   "leading_silence_ms": round(speaker.silences[after[0]] * 1000) if after and after[0] in speaker.silences else None,
                   "search_done_ms": round((search[0] - end) * 1000) if search else None,
                   "searched": bool(search), "spoke_before_question_ended": bool(early), "answer": answer}
            rows.append(row)
            print(json.dumps(row), flush=True)
            await asyncio.sleep(1.5)
        if args.agent_lines:
            await say("re-prompt", agent_mod.re_prompt_instructions("Are you there? Please speak."))
    finally:
        await session.aclose()
    for error in errors:
        print(json.dumps({"config": name, "error": error}), flush=True)
    return rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", required=True, help="caller-side recording to take the questions from")
    parser.add_argument("--configs", default="baseline,live31")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--assistant-id", type=int, default=1)
    parser.add_argument("--voice", default="Kore")
    parser.add_argument("--language", default="en-US")
    parser.add_argument("--role-prompt", default="You are the friendly receptionist of Sunrise Family Clinic on a phone call. "
                        "Always look facts up with the search tool instead of guessing, and keep every answer to one or two short sentences.")
    parser.add_argument("--first-message", default="Hello! This is the Sunrise Family Clinic receptionist. How can I help you today?")
    parser.add_argument("--agent-lines", action="store_true", help="also have the agent greet first and re-prompt at the end")
    parser.add_argument("--pause-check", type=float, default=0.0, help="also ask the first question with this many seconds of pause inside it")
    parser.add_argument("--answer-timeout", type=float, default=25.0)
    parser.add_argument("--trace", action="store_true", help="print a timeline of audio, transcripts and state changes")
    parser.add_argument("--out", help="write all rows and the summary as JSON")
    args = parser.parse_args()

    agent_mod = load_agent()
    with wave.open(args.wav) as w:
        rate, raw = w.getframerate(), w.readframes(w.getnframes())
    frame_bytes = rate * FRAME_MS // 1000 * 2
    levels = [agent_mod.frame_level(raw[i:i + frame_bytes]) for i in range(0, len(raw) - frame_bytes + 1, frame_bytes)]
    segments = split_questions(levels, agent_mod.VOICE_LEVEL)
    questions = [(f"q{n}", raw[a * frame_bytes:b * frame_bytes]) for n, (a, b) in enumerate(segments, 1)]
    print("questions (start-end s):", [(round(a * FRAME_MS / 1000, 1), round(b * FRAME_MS / 1000, 1)) for a, b in segments], flush=True)
    if args.pause_check:
        questions.append((f"q1+{args.pause_check}s pause", with_pause(questions[0][1], args.pause_check, frame_bytes)))

    available = configs()
    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    unknown = [n for n in names if n not in available]
    if unknown:
        parser.error(f"unknown config(s) {unknown}; choose from {sorted(available)}")

    rows = []
    for rep in range(args.reps):                    # configs take turns, so a slow spell hits all of them alike
        for name in names:
            print(f"--- rep {rep + 1} {name}", flush=True)
            try:
                rows += await run_session(agent_mod, name, available[name], questions, rate, args)
            except Exception as exc:
                print(json.dumps({"config": name, "error": repr(exc)[:300]}), flush=True)

    summary = {}
    for name in names:
        mine = [r for r in rows if r["config"] == name and not r.get("spoken_line")]
        summary[name] = {"response_ms": summarize([r["response_ms"] for r in mine if r["response_ms"] is not None]),
                         "asked": len(mine), "unanswered": sum(r["response_ms"] is None for r in mine),
                         "cut_in": sum(r["spoke_before_question_ended"] for r in mine),
                         "searched": sum(r["searched"] for r in mine),
                         "medical_disclaimers": sum("medical advice" in r["answer"].lower() for r in mine)}
    print("SUMMARY " + json.dumps(summary, indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": {k: v for k, v in vars(args).items()}, "summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
