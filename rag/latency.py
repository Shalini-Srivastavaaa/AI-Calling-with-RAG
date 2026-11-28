"""Latency helpers shared by the voice agent (per-call turn timing) and scripts/bench_latency.py (percentiles).

No LiveKit imports here, so everything can be unit-tested without a call or an API key.
"""
import time
from typing import Dict, List, Optional

RAG_TOOL = "search_knowledge_base"


def percentile(values: List[float], p: float) -> Optional[float]:
    """p-th percentile (0-100) with linear interpolation between ranks (numpy's default method).
    None for an empty list: there is nothing to report, and a made-up 0 would look like a measurement."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def summarize(values: List[float], digits: int = 1) -> Optional[Dict[str, float]]:
    """n, mean, p50, p95, p99 and max of a list of measurements (None when there are none)."""
    if not values:
        return None
    r = lambda x: round(x, digits)  # noqa: E731
    return {"n": len(values), "mean": r(sum(values) / len(values)), "p50": r(percentile(values, 50)),
            "p95": r(percentile(values, 95)), "p99": r(percentile(values, 99)), "max": r(max(values))}


class SustainedVoice:
    """Tells speech apart from brief noises on the line: sound counts as the caller speaking only once at least
    min_ms of it has built up, with no break longer than max_gap_ms (words have short dips inside them).

    Without this, a 20 ms click after a question restarts the response clock (observed: 1.35 s recorded as 0.53 s),
    and the first 60 ms of a new question can make a late reply look like a 4 ms turn.
    """

    def __init__(self, min_ms: float = 100, max_gap_ms: float = 60):
        self.min_ms, self.max_gap_ms = min_ms, max_gap_ms
        self._voiced_ms = self._gap_ms = 0.0

    def update(self, voiced: bool, frame_ms: float) -> bool:
        """Feed every frame in order. True when this frame is part of real speech."""
        if voiced:
            self._voiced_ms += frame_ms
            self._gap_ms = 0.0
            return self._voiced_ms >= self.min_ms
        self._gap_ms += frame_ms
        if self._gap_ms > self.max_gap_ms:
            self._voiced_ms = 0.0
        return False


class TurnTracker:
    """Times each question/answer turn of one call: from the caller going quiet to the agent starting to speak.

    Two signals say when the caller was last speaking: the caller's own audio (voice_heard, called for every
    audibly voiced frame) and the session's user_state events. The audio is the reliable one: on live calls
    Gemini Live has reported "caller started/stopped speaking" late, or only for the first question, which
    would leave later turns unmeasured. Greetings and re-prompts are not turns: nobody was waiting for them.
    The time is measured from the caller's last audible frame, so it can read a little long (the tail of a
    word may fall under the loudness threshold) and it includes the model's own wait for the caller to finish.

    Tool calls are timed by the tool itself and attached to the turn they belong to, including when the model
    says a filler such as "one moment" first and the tool finishes after the agent has already started speaking.

    The framework's built-in e2e_latency metric covered only the STT-LLM-TTS pipeline, not realtime models such as
    Gemini Live, when this was written.
    """

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.turns: List[dict] = []
        self._last_voice: Optional[float] = None    # when the caller was last heard
        self._audio_seen = False                     # the caller's own audio is available, so user_state events are not needed
        self._waiting = False                        # the caller has said something the agent has not answered yet
        self._skip_next_speech = False               # the next agent speech is a re-prompt, not an answer
        self._pending_tools: List[dict] = []         # tools that finished before the agent started speaking
        self._open_turn: Optional[dict] = None       # the latest turn; late tool results are attached to it

    # ---- signals ----------------------------------------------------------------------------
    def voice_heard(self, now: Optional[float] = None) -> None:
        """The caller's audio is audibly speech right now (called for every such frame)."""
        self._last_voice = self.clock() if now is None else now
        self._audio_seen = True
        self._waiting = True
        self._open_turn = None  # the previous answer is finished once the caller speaks again

    def user_state(self, old: str, new: str, now: Optional[float] = None) -> None:
        if self._audio_seen:
            # Once the caller's audio is being measured, these events only add error: Gemini can report them 5-10 s
            # after the fact, and using their time moves the clock forward (observed: a 5.7 s response logged as
            # 4.4 s and a 10.4 s answer as 0.9 s).
            return
        now = self.clock() if now is None else now
        if new == "speaking":
            # the caller is talking (again): anything pending belongs to a turn that will not be answered
            self._pending_tools, self._open_turn, self._waiting = [], None, True
            self._last_voice = now
        elif old == "speaking":
            self._last_voice, self._waiting = now, True

    def reprompt_started(self) -> None:
        """The agent is about to say "are you still there?": that speech must not count as an answer."""
        self._skip_next_speech = True

    def agent_state(self, old: str, new: str, now: Optional[float] = None) -> Optional[dict]:
        """Returns the turn that has just been completed, if any."""
        now = self.clock() if now is None else now
        if new != "speaking":
            return None
        if self._skip_next_speech:
            self._skip_next_speech = False
            return None
        if not self._waiting or self._last_voice is None:
            return None
        turn = {"turn": len(self.turns) + 1, "response_ms": round(max(0.0, now - self._last_voice) * 1000, 1),
                "tools": self._pending_tools}
        self.turns.append(turn)
        self._waiting, self._pending_tools, self._open_turn = False, [], turn
        return turn

    def tool_done(self, name: str, seconds: float) -> None:
        entry = {"name": name, "ms": round(seconds * 1000, 1)}
        if self._waiting:
            self._pending_tools.append(entry)      # the agent has not started speaking yet
        elif self._open_turn is not None:
            self._open_turn["tools"].append(entry)  # finished after a filler phrase had begun
        # otherwise there is no caller turn to attach it to (for example during the greeting)

    # ---- result -----------------------------------------------------------------------------
    @staticmethod
    def rag_ms(turn: dict) -> Optional[float]:
        times = [t["ms"] for t in turn["tools"] if t["name"] == RAG_TOOL]
        return round(sum(times), 1) if times else None

    def summary(self) -> dict:
        """JSON-ready: every turn, plus p50/p95/max of the response time and of the knowledge-base tool time."""
        turns = [{**t, "rag_ms": self.rag_ms(t)} for t in self.turns]
        rag = [t["rag_ms"] for t in turns if t["rag_ms"] is not None]
        return {
            "source": "caller audio (last audible frame) and agent state events: time from the caller going quiet to the agent starting to speak",
            "turns": turns,
            "response_ms": summarize([t["response_ms"] for t in turns]),
            "rag_ms": summarize(rag),
            "turns_with_rag": len(rag),
        }
