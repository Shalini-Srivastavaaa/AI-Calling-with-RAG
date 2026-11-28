import os
import json
import time
import wave
import asyncio
import logging
import sys
import aiohttp
import numpy as np
from dotenv import load_dotenv
from livekit import agents, api, rtc
from livekit.plugins import google
from livekit.agents import AgentSession, AutoSubscribe, Agent, function_tool
from livekit.agents import cli, WorkerOptions
from google.genai import types
from google.genai.types import Modality

load_dotenv()
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from rag.knowledge_base import SEARCH_K, SEARCH_MODE, KnowledgeBase, warm_up_embeddings  # noqa: E402
from rag.latency import RAG_TOOL, SustainedVoice, TurnTracker  # noqa: E402
from rag.prompts import KNOWLEDGE_BASE_PROMPT  # noqa: E402
os.environ["OTEL_SDK_DISABLED"] = "true"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("telephony-agent")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
# Recordings are written by this process (LiveKit Cloud egress cannot write to local disk).
# The backend serves them from the same path, so both must run on the same machine.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RECORDINGS_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, os.getenv("RECORDINGS_DIR") or "recordings"))
RECORDING_SAMPLE_RATE = 16000
# int16 RMS above which a frame of the caller's audio counts as speech. On a live phone line, silence measured
# 0-14 and speech 1,000-4,000, so 300 is well clear of both.
VOICE_LEVEL = 300
# The Gemini Live model that speaks to the caller. Configurable because model names are retired over time.
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL") or "gemini-3.8-live"


_background_tasks = set()  # the event loop only keeps weak references to tasks


class MyAgent(Agent):
    def __init__(self, instructions, tools=None) -> None:
        super().__init__(instructions=instructions, tools=tools or [])


def frame_level(data) -> float:
    """Loudness (RMS) of a frame of 16-bit audio; 0.0 for an empty frame."""
    samples = np.frombuffer(data, dtype=np.int16)
    return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0


def caller_is_silent(now: float, last_voice_at: float, quiet_seconds: float) -> bool:
    """True only if the caller has not been heard for quiet_seconds.

    Gemini reports 'user started speaking' only after it has transcribed the speech, seconds late, so the
    re-prompt timer must not rely on those events: a re-prompt sent while the caller is mid-question makes the
    plugin cancel Gemini's pending answer (generate_reply supersedes any pending generation)."""
    return (now - last_voice_at) >= quiet_seconds


async def record_track(track: rtc.Track, path: str, on_voice=None):
    """Write the caller's audio track to a mono 16-bit WAV file until cancelled. on_voice() is called for every
    frame in which the caller is audibly speaking (brief noises do not count, see SustainedVoice)."""
    stream = rtc.AudioStream(track, sample_rate=RECORDING_SAMPLE_RATE, num_channels=1)
    voice = SustainedVoice()  # a click or a pop is not the caller speaking
    wf = wave.open(path, "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(RECORDING_SAMPLE_RATE)
    try:
        async for event in stream:
            wf.writeframes(event.frame.data.tobytes())
            frame_ms = event.frame.samples_per_channel * 1000 / event.frame.sample_rate
            if voice.update(frame_level(event.frame.data) > VOICE_LEVEL, frame_ms) and on_voice is not None:
                on_voice()
    finally:
        wf.close()
        await stream.aclose()


def build_transcript(session: AgentSession) -> str:
    lines = []
    for item in session.history.items:
        if item.type != "message":
            continue
        text = (item.text_content or "").strip()
        if not text:
            continue
        if item.role == "user":
            lines.append(f"User Speech: {text}")
        elif item.role == "assistant":
            lines.append(f"AI Speech: {text}")
    return "\n".join(lines)


def wire_latency(session, tracker: TurnTracker, log=None):
    """Time every turn: from the caller going quiet to the agent starting to speak. Never allowed to break a call."""
    log = log or logger.info

    def on_user_state(event):
        try:
            tracker.user_state(event.old_state, event.new_state)
        except Exception:
            logger.exception("latency tracking failed (user state)")

    def on_agent_state(event):
        try:
            turn = tracker.agent_state(event.old_state, event.new_state)
            if turn:
                log(f"TURN {turn['turn']}: {turn['response_ms']:.0f} ms from caller silence to agent speech")
        except Exception:
            logger.exception("latency tracking failed (agent state)")

    session.on("user_state_changed", on_user_state)
    session.on("agent_state_changed", on_agent_state)


def wire_timeline(session, log=None):
    """Log what happens in a call, in order: who spoke, what was said, tool calls, state changes. When a call goes
    wrong (for example the agent goes quiet), this is the first thing to read."""
    log = log or logger.info

    def safe(fn):
        def wrapper(event):
            try:
                fn(event)
            except Exception:
                logger.exception("timeline logging failed")
        return wrapper

    session.on("user_state_changed", safe(lambda e: log(f"STATE caller: {e.old_state} -> {e.new_state}")))
    session.on("agent_state_changed", safe(lambda e: log(f"STATE agent: {e.old_state} -> {e.new_state}")))
    session.on("user_input_transcribed", safe(lambda e: e.is_final and log(f"CALLER SAID: {e.transcript!r}")))
    session.on("conversation_item_added", safe(
        lambda e: getattr(e.item, "type", None) == "message" and getattr(e.item, "role", None) == "assistant"
        and log(f"AGENT SAID: {(e.item.text_content or '')[:160]!r}")))
    session.on("function_tools_executed", safe(
        lambda e: log("TOOL: " + ", ".join(c.name for c in e.function_calls))))


def prewarm(proc):
    """Runs once per worker process before it takes calls: load the local embedding model now, so the first
    knowledge-base question in a call does not wait for it (see docs/EVALUATION.md for the search benchmark)."""
    try:
        warm_up_embeddings()
    except Exception:
        logger.exception("Could not load the embedding model; knowledge-base search will use keyword results")


ACCENTS = {
    "en-US": "Speak English with a natural, neutral General American accent (American pronunciation, intonation and rhythm). Never use an Indian or British accent.",
    "en-IN": "Speak English with a natural Indian English accent.",
}


def accent_instruction(language):
    return ACCENTS.get(language, "Use a natural, native accent for this language.")


def build_system_prompt(language, role_prompt, first_message):
    return f"""You are a professional voice assistant for customer service calls.

    === LANGUAGE REQUIREMENTS ===
    - Primary Language: {language}
    - You MUST speak ONLY in {language} throughout the entire conversation
    - DO NOT switch to English, Hindi, or any other language unless the user explicitly requests it
    - All responses, questions, and clarifications must be in {language}
    - {accent_instruction(language)}

    === YOUR ROLE ===
    {role_prompt}

    === CONVERSATION FLOW ===
    1. First Message: You will greet with: "{first_message}"
    2. Listen actively to understand the user's needs
    3. Respond naturally and helpfully
    4. Ask clarifying questions if needed
    5. Provide clear, actionable information"""


def make_search_tool(knowledge_base, assistant_id, latency):
    """The document-search tool the voice model calls (also used by scripts/bench_voice.py)."""
    @function_tool
    async def search_knowledge_base(query: str) -> str:
        """Search the business's documents for facts (prices, hours, policies, procedures).

        Args:
            query: What the caller asked, in their own words. Do not add words or topics they did not mention.
        """
        logger.info(f"RAG search ({SEARCH_MODE}): {query!r}")
        started = time.perf_counter()
        try:
            results = await asyncio.to_thread(knowledge_base.search, query, assistant_id, SEARCH_K)
        except Exception as e:
            logger.error(f"RAG search failed: {e}")
            return "The document search is unavailable right now."
        finally:
            elapsed = time.perf_counter() - started
            latency.tool_done(RAG_TOOL, elapsed)
            logger.info(f"{RAG_TOOL} took {elapsed * 1000:.0f} ms")
        if not results:
            return "No relevant information found."
        return "\n\n---\n\n".join(f"[Source: {r['filename']}]\n{r['text']}" for r in results)

    return search_knowledge_base


def add_knowledge(system_prompt, knowledge_base, assistant_id, latency):
    """If the assistant has documents, give the voice model a tool that searches them during the call (also used by
    scripts/bench_voice.py). Returns (system prompt, tools). The documents themselves never go into the prompt."""
    if not knowledge_base.has_documents(assistant_id):
        return system_prompt, []
    # build the keyword index now, off the call's critical path, so the first lookup is not slower
    warm_up = asyncio.create_task(asyncio.to_thread(knowledge_base.warm_up, assistant_id))
    _background_tasks.add(warm_up)
    warm_up.add_done_callback(_background_tasks.discard)
    tool = make_search_tool(knowledge_base, assistant_id, latency)
    return system_prompt + "\n\n    " + KNOWLEDGE_BASE_PROMPT.replace("\n", "\n    "), [tool]


def greeting_instructions(first_message):
    return f"Say '{first_message}' immediately and warmly. Speak clearly at a moderate pace."


def re_prompt_instructions(phrase):
    return f"Say this EXACT phrase now: '{phrase}'. Say it clearly and warmly, then wait for response."


def build_voice_model(voice, instructions, **overrides):
    """The realtime voice model with the settings used on calls; overrides let scripts/bench_voice.py try others."""
    model = overrides.get("model", LIVE_MODEL)
    settings = dict(
        model=model,
        api_key=os.getenv("GOOGLE_API_KEY"),
        voice=voice,
        temperature=0.0,
        instructions=instructions,
        modalities=[Modality.AUDIO],
        # Set explicitly: google-genai 3.x defaults the Live API to "v1", which answers HTTP 404, and the
        # default has changed between SDK releases before. v1beta is the version the Live API is served on.
        api_version="v1beta",
    )
    if "3.8" in model:
        # The model waits for the search result before answering. Its default (keep talking while the tool runs)
        # was slower in replays: 2.26 s median against 1.86 s. It rejects thinking settings.
        settings["tool_behavior"] = types.Behavior.BLOCKING
    else:
        # Older live models "think" before answering and can send that reasoning along as text, which landed in
        # the transcript as if the agent had said it. Excluding it removed it and was fastest in replays.
        settings["thinking_config"] = types.ThinkingConfig(include_thoughts=False)
    settings.update(overrides)
    return google.beta.realtime.RealtimeModel(**settings)


async def entrypoint(ctx: agents.JobContext):
    logger.info("Raw metadata: %s", ctx.job.metadata)
    try:
        metadata = json.loads(ctx.job.metadata or "{}")
    except json.JSONDecodeError:
        logger.warning("Invalid metadata JSON. Using empty dict.")
        metadata = {}

    system_prompt = metadata.get("system_prompt")
    if not system_prompt:
        raise ValueError("Missing REQUIRED: system_prompt")

    phone_number = metadata.get("phone_number")
    trunk_id = metadata.get("trunk_id")
    caller_id = metadata.get("caller_id", "")
    voice = metadata.get("voice", "Puck")
    language = metadata.get("language", "en-IN")
    first_message = metadata.get("first_message", "").strip()
    silence_timeout = metadata.get("silence_timeout", 30)
    re_prompt_interval = metadata.get("re_prompt_interval", 3)
    re_prompt_phrase = metadata.get("re_prompt_phrase", "").strip()
    summary_prompt = metadata.get("summary_prompt")
    assistant_id = metadata.get("assistant_id")
    logger.info(f"MODE: {'Outbound' if phone_number else 'Inbound'} | Lang: {language}")

    default_re_prompts = {
        "hi-IN": "क्या आप वहाँ हैं? कृपया बोलें।",
        "en-IN": "Are you there? Please speak.",
        "bn-IN": "আপনি কি সেখানে আছেন? দয়া করে বলুন।",
        "ta-IN": "நீங்கள் அங்கே இருக்கிறீர்களா? தயவுசெய்து பேசுங்கள்।",
        "te-IN": "మీరు అక్కడ ఉన్నారా? దయచేసి మాట్లాడండి।",
        "kn-IN": "ನೀವು ಅಲ್ಲಿ ಇದ್ದೀರಾ? ದಯವಿಟ್ಟು ಮಾತನಾಡಿ.",
        "ml-IN": "നിങ്ങൾ അവിടെയുണ്ടോ? ദയവായി സംസാരിക്കൂ.",
        "mr-IN": "तुम्ही तिथे आहात का? कृपया बोला."
    }

    if not re_prompt_phrase:
        re_prompt_phrase = default_re_prompts.get(language, "Are you there? Please speak.")
        logger.info(f"Using default re-prompt for {language}: {re_prompt_phrase}")

    fallback_greetings = {
        "hi-IN": "नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?",
        "en-IN": "Hello, how can I help you?",
        "bn-IN": "নমস্কার, আমি আপনাকে কিভাবে সাহায্য করতে পারি?",
        "ta-IN": "வணக்கம், நான் உங்களுக்கு எப்படி உதவ முடியும்?",
        "te-IN": "హలో, నేను మీకు ఎలా సహాయం చేయగలను?",
        "kn-IN": "ಹಲೋ, ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲು ಸಾಧ್ಯ?",
        "ml-IN": "ഹലോ, ഞാൻ നിങ്ങളെ എങ്ങനെ സഹായിക്കും?",
        "mr-IN": "नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?",
        "gu-IN": "નમસ્તે, હું તમને કેવી રીતે મદદ કરી શકું?",
        "ur-IN": "السلام علیکم، میں آپ کی کیسے مدد کر سکتا ہوں؟"
    }

    if not first_message:
        first_message = fallback_greetings.get(language, "Hello, how can I help you?")
        logger.info(f"Using fallback greeting for {language}: {first_message}")

    system_prompt = build_system_prompt(language, system_prompt, first_message)

    latency = TurnTracker()

    # ---- RAG: a document-search tool, only if this assistant has documents ----------------------
    system_prompt, tools = add_knowledge(system_prompt, KnowledgeBase(), assistant_id, latency)
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_ALL)

    session = AgentSession(
        llm=build_voice_model(voice, system_prompt)
    )
    session_closed = asyncio.Event()  # set if the voice-model session dies (bad endpoint, key, quota)
    session.on("close", lambda ev: session_closed.set())

    wire_latency(session, latency)  # before session.start, so no turn is missed
    wire_timeline(session)

    # ---- local recording of the caller's audio -------------------------------------------
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    recording = {"task": None, "path": None}
    heard = {"at": 0.0}  # when the caller's audio was last audibly speech (from the audio itself, see caller_is_silent)

    def maybe_start_recording(track: rtc.Track, participant: rtc.RemoteParticipant):
        if recording["task"] is not None:
            return
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        if participant.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            return
        path = os.path.join(RECORDINGS_DIR, f"{ctx.room.name}.wav")
        recording["path"] = path
        def on_voice():
            heard["at"] = time.time()
            latency.voice_heard()

        recording["task"] = asyncio.create_task(record_track(track, path, on_voice))
        logger.info(f"Recording caller audio to {path}")

    ctx.room.on(
        "track_subscribed",
        lambda track, publication, participant: maybe_start_recording(track, participant)
    )
    # Inbound: the caller may already be in the room with their track subscribed.
    for p in ctx.room.remote_participants.values():
        for pub in p.track_publications.values():
            if pub.track is not None:
                maybe_start_recording(pub.track, p)

    # ---- report back to the backend when the job ends ------------------------------------
    state = {"answered": False, "answered_at": None}

    async def report_call_complete(reason: str = ""):
        task = recording["task"]
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        duration = int(time.time() - state["answered_at"]) if state["answered_at"] else 0
        payload = {
            "room_name": ctx.room.name,
            "answered": state["answered"],
            "duration": duration,
            "transcript": build_transcript(session),
            "summary_prompt": summary_prompt,
            "recording_path": recording["path"] if state["answered"] else None,
            "latency": latency.summary(),
        }
        resp = payload["latency"]["response_ms"]
        logger.info(f"CALL END ({reason or 'shutdown'}): {duration}s, answered={state['answered']}, "
                    f"turns={len(latency.turns)}" + (f", response p50={resp['p50']:.0f} ms max={resp['max']:.0f} ms" if resp else ""))
        try:
            timeout = aiohttp.ClientTimeout(total=120)
            async with aiohttp.ClientSession(timeout=timeout) as http:
                async with http.post(f"{BACKEND_URL}/api/call_complete", json=payload) as resp:
                    if resp.status != 200:
                        logger.error(f"call_complete returned {resp.status}: {await resp.text()}")
        except Exception as e:
            logger.error(f"Failed to report call completion: {e}")

    ctx.add_shutdown_callback(report_call_complete)

    await session.start(room=ctx.room, agent=MyAgent(instructions=system_prompt, tools=tools))
    logger.info("Agent session started")

    # A connection failure to the voice model (a rejected endpoint, a bad key, no quota) closes the session within a
    # second. Find out before ringing someone's phone rather than after they pick up to silence.
    try:
        await asyncio.wait_for(session_closed.wait(), timeout=1.0)
        logger.error("Voice model session closed right after starting (see the Gemini Live error above); not placing the call.")
        ctx.shutdown(reason="voice model failed to start")
        return
    except asyncio.TimeoutError:
        pass

    if phone_number and trunk_id:
        logger.info(f"OUTBOUND: Dialing {phone_number} via trunk {trunk_id} from {caller_id or 'the trunk number'}...")
        dial_start = time.time()
        try:
            request = api.CreateSIPParticipantRequest(
                room_name=ctx.job.room.name,
                sip_trunk_id=trunk_id,
                sip_call_to=phone_number,
                participant_identity="ai-agent",
                wait_until_answered=True,
                sip_number=caller_id if caller_id else None,
            )
            await ctx.api.sip.create_sip_participant(create=request)
            participant = await asyncio.wait_for(ctx.wait_for_participant(), timeout=30)
            caller_identity = participant.identity
            state["answered"] = True
            state["answered_at"] = time.time()
            logger.info(f"OUTBOUND call answered after {state['answered_at'] - dial_start:.2f}s!")
        except Exception as e:
            # a call LiveKit could not connect carries the SIP status in the error: 401/403 auth or restriction,
            # 402/403 balance, 404 number format, 408 timeout, 480/486/503 destination or provider
            logger.error(f"OUTBOUND SIP Error: {type(e).__name__}: {getattr(e, 'message', e)} | "
                         f"code={getattr(e, 'code', None)} | sip details={getattr(e, 'metadata', None)}")
            ctx.shutdown(reason="outbound dial failed")
            return
        try:
            session.generate_reply(
                instructions=greeting_instructions(first_message)
            )
        except RuntimeError as e:  # the SIP call is fine; the voice model is not
            logger.error(f"Call answered, but the voice model session is not running ({e}); hanging up.")
            ctx.shutdown(reason="voice model failed after answer")
            return
    else:
        logger.info("INBOUND: Waiting for caller...")
        try:
            participant = await asyncio.wait_for(ctx.wait_for_participant(), timeout=60)
            caller_identity = participant.identity
            state["answered"] = True
            state["answered_at"] = time.time()
            logger.info(f"Phone call connected from participant: {participant.identity}")
            session.generate_reply(
                instructions=greeting_instructions(first_message)
            )
            logger.info("INBOUND: First message triggered!")
        except asyncio.TimeoutError:
            logger.error("Timeout waiting for participant to join (60s). Ending call.")
            ctx.shutdown(reason="no caller joined")
            return

    silence_timer = None
    re_prompt_timer = None
    has_reprompted_this_turn = False  # Track per agent turn

    async def trigger_re_prompt():
        nonlocal has_reprompted_this_turn
        if not caller_is_silent(time.time(), heard["at"], re_prompt_interval):
            logger.info(f"Re-prompt skipped: the caller was heard {time.time() - heard['at']:.1f}s ago, so they are not silent")
            start_re_prompt_timer()  # look again after another interval
            return
        if not has_reprompted_this_turn:
            logger.info(f"Re-prompt triggered after {re_prompt_interval}s of silence")
            has_reprompted_this_turn = True
            latency.reprompt_started()  # "are you still there?" is not an answer to the caller's question
            session.generate_reply(
                instructions=re_prompt_instructions(re_prompt_phrase)
            )

    async def end_call():
        logger.info(f"Silence timeout ({silence_timeout}s) - ending call")
        try:
            from livekit.api import RoomParticipantIdentity
            remove_req = RoomParticipantIdentity(room=ctx.room.name, identity=caller_identity)
            await ctx.api.room.remove_participant(remove=remove_req)
        except Exception as e:
            logger.error(f"Error removing participant: {e}")

    def start_re_prompt_timer():
        nonlocal re_prompt_timer
        if re_prompt_timer:
            re_prompt_timer.cancel()
        loop = asyncio.get_event_loop()
        re_prompt_timer = loop.call_later(re_prompt_interval, lambda: loop.create_task(trigger_re_prompt()))
        logger.info(f"Re-prompt timer started: {re_prompt_interval}s")

    def start_silence_timer():
        nonlocal silence_timer
        if silence_timer:
            silence_timer.cancel()
        loop = asyncio.get_event_loop()
        silence_timer = loop.call_later(silence_timeout, lambda: loop.create_task(end_call()))
        logger.info(f"Silence timer started: {silence_timeout}s")

    def cancel_all_timers():
        nonlocal silence_timer, re_prompt_timer
        if silence_timer:
            silence_timer.cancel()
            silence_timer = None
        if re_prompt_timer:
            re_prompt_timer.cancel()
            re_prompt_timer = None

    def on_agent_state_changed(event):
        nonlocal has_reprompted_this_turn
        if event.old_state == 'speaking' and event.new_state != 'speaking':
            logger.info("Agent stopped speaking")
            cancel_all_timers()

            if has_reprompted_this_turn:
                # Agent just spoke the re-prompt - start final silence timer
                logger.info("Re-prompt was spoken, starting final silence timer")
                start_silence_timer()
            else:
                # Normal agent turn - start re-prompt timer
                logger.info("Starting re-prompt timer (waiting for user)")
                start_re_prompt_timer()

    def on_user_state_changed(event):
        nonlocal has_reprompted_this_turn
        if event.new_state == 'speaking':
            logger.info("User started speaking - canceling all timers")
            cancel_all_timers()
            has_reprompted_this_turn = False  # RESET for next agent turn

    session.on("agent_state_changed", on_agent_state_changed)
    session.on("user_state_changed", on_user_state_changed)

    @session.on("close")
    def on_close(event):
        cancel_all_timers()
        ctx.shutdown(reason="session closed")


if __name__ == "__main__":
    missing = [k for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "GOOGLE_API_KEY") if not os.getenv(k)]
    if missing:
        sys.exit(f"Missing in .env: {', '.join(missing)}")
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        prewarm_fnc=prewarm,
        initialize_process_timeout=120,  # the first run without Docker downloads the embedding model (~67 MB)
        agent_name="test-local-agent",
        shutdown_process_timeout=60,  # time allowed for reporting the finished call to the backend
    ))
