"""Business logic that talks to LiveKit and Gemini (kept out of the route handlers)."""
import json
import logging
import os
import re
import uuid
from typing import Optional, Tuple

from livekit.api import (
    CreateAgentDispatchRequest,
    CreateRoomRequest,
    LiveKitAPI,
    RoomAgentDispatch,
    RoomConfiguration,
)
from livekit.protocol.sip import (
    CreateSIPDispatchRuleRequest,
    CreateSIPInboundTrunkRequest,
    ListSIPDispatchRuleRequest,
    ListSIPInboundTrunkRequest,
    SIPDispatchRule,
    SIPDispatchRuleIndividual,
    SIPDispatchRuleInfo,
    SIPInboundTrunkInfo,
)

from database import Assistant, Call, utcnow
from schemas import CallAnalysis
from rag.gemini import generate_text

AGENT_NAME = "test-local-agent"  # must match agent_name in agent/agent/agent.py

logger = logging.getLogger("services")


def livekit_client() -> LiveKitAPI:
    return LiveKitAPI(
        url=os.environ["LIVEKIT_URL"],
        api_key=os.environ["LIVEKIT_API_KEY"],
        api_secret=os.environ["LIVEKIT_API_SECRET"],
    )


PROVIDERS = ("vobiz", "twilio", "pulse", "exotel")
DEFAULT_PROVIDER = "vobiz"  # Twilio's trial accounts block SIP trunking, so Vobiz (an Indian SIP provider) is the default


def trunk_id_for(provider: str):
    """The LiveKit outbound SIP trunk ID for a provider, from <PROVIDER>_TRUNK_ID in .env (None if not set)."""
    return os.getenv(f"{provider.upper()}_TRUNK_ID") if provider in PROVIDERS else None


def normalize_phone(raw: str) -> str:
    """E.164 with a leading '+', which is what Vobiz's own LiveKit example requires (it does no clean-up itself).

    Accepts Indian numbers typed as 9876543210, 09876543210, 919876543210 or +91 98765 43210; anything else
    must already start with '+' and a country code. Raises ValueError with a message fit to show the user."""
    example = "for example +919876543210"
    cleaned = re.sub(r"[\s\-().]", "", raw or "")
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    if not cleaned.startswith("+"):
        if not cleaned.isdigit():
            raise ValueError(f"'{raw}' is not a phone number; use the international format, {example}")
        if len(cleaned) == 10 and cleaned[0] in "6789":
            cleaned = "+91" + cleaned
        elif len(cleaned) == 11 and cleaned[0] == "0" and cleaned[1] in "6789":
            cleaned = "+91" + cleaned[1:]
        elif len(cleaned) == 12 and cleaned.startswith("91"):
            cleaned = "+" + cleaned
        else:
            raise ValueError(f"Cannot tell the country of '{raw}'; use the international format starting with +, {example}")
    digits = cleaned[1:]
    if not digits.isdigit() or digits[0] == "0" or not 8 <= len(digits) <= 15:
        raise ValueError(f"'{raw}' is not a valid international phone number, {example}")
    if digits.startswith("91") and len(digits) != 12:
        raise ValueError(f"Indian numbers have 10 digits after +91; '{raw}' has {len(digits) - 2}")
    return "+" + digits


def assistant_metadata(assistant: Assistant, **extra) -> dict:
    """Settings handed to the voice agent through the room / dispatch metadata."""
    return {
        "assistant_id": assistant.id,
        "system_prompt": assistant.system_prompt,
        "voice": assistant.voice,
        "language": assistant.language,
        "summary_prompt": assistant.summary_prompt,
        "first_message": assistant.first_message or "",
        "silence_timeout": assistant.silence_timeout,
        "re_prompt_interval": assistant.re_prompt_interval,
        "re_prompt_phrase": assistant.re_prompt_phrase or "",
        **extra,
    }


def analyze_call(transcript: str, custom_instruction: str = None) -> str:
    """Summarise a transcript with Gemini, optionally following the assistant's own summary prompt."""
    if not transcript:
        return "No summary available (empty or silent call)"
    if custom_instruction:
        instruction = ("Follow this instruction EXACTLY and output NOTHING ELSE "
                       "(no extra text, explanations, or formatting): " + custom_instruction)
    else:
        instruction = (
            "Summarize ONLY the transcript provided. Do not invent content. "
            "Structure: Summary of conversation (what was the conversation about). Interests of customer (or 'None'). "
            "Customer Sentiment: [positive/negative/neutral or 'N/A']. Overall success: [yes/no, why]."
        )
    return generate_text(transcript, system=instruction)


OPENAI_SYSTEM = (
    "You analyse transcripts of phone calls handled by an AI receptionist. 'AI Speech' is the assistant and 'User Speech' "
    "is the caller. The transcript is automatic: it can contain mistakes, and a word may appear in the wrong script, so "
    "use the context. Report only what is in the transcript and never invent details. Return the structured analysis.")


def summary_provider() -> str:
    """'openai' when a key is set (or SUMMARY_PROVIDER=openai), otherwise 'gemini'."""
    choice = (os.getenv("SUMMARY_PROVIDER") or "auto").lower()
    if choice == "auto":
        return "openai" if os.getenv("OPENAI_API_KEY") else "gemini"
    return choice if choice in ("openai", "gemini") else "gemini"


def analyze_with_openai(transcript: str, custom_instruction: Optional[str] = None, client=None) -> CallAnalysis:
    """Turn a raw transcript into a validated CallAnalysis with OpenAI's Structured Outputs."""
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=60, max_retries=2)
    system = OPENAI_SYSTEM
    if custom_instruction:
        system += f" For the `summary` field, follow this instruction exactly: {custom_instruction}"
    response = client.chat.completions.parse(
        model=os.getenv("OPENAI_SUMMARY_MODEL") or "gpt-4o-mini",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": transcript}],
        response_format=CallAnalysis)
    message = response.choices[0].message
    if getattr(message, "refusal", None):
        raise ValueError(f"OpenAI declined to analyse the transcript: {message.refusal}")
    if message.parsed is None:
        raise ValueError("OpenAI returned no structured analysis")
    return message.parsed


def summarize_transcript(transcript: str, summary_prompt: Optional[str] = None) -> Tuple[str, Optional[dict]]:
    """(summary text, structured analysis or None). OpenAI first when configured; any failure falls back to Gemini."""
    if summary_provider() == "openai":
        try:
            analysis = analyze_with_openai(transcript, summary_prompt)
            return analysis.summary, analysis.model_dump()
        except Exception:
            logger.exception("OpenAI summary failed; falling back to Gemini")
    return analyze_call(transcript, summary_prompt), None


async def dispatch_outbound(db, assistant: Assistant, phone_number: str, trunk_id: str, caller_id: str) -> str:
    """Create the call row, the LiveKit room and the agent dispatch. Returns the room name."""
    room_name = f"room-{uuid.uuid4().hex[:12].upper()}"
    metadata = json.dumps(assistant_metadata(
        assistant, phone_number=phone_number, trunk_id=trunk_id, caller_id=caller_id))

    call = Call(phone_number=phone_number, start_time=utcnow(), language=assistant.language,
                answered=False, room_name=room_name)
    db.add(call)
    db.commit()

    lk = livekit_client()
    try:
        await lk.room.create_room(CreateRoomRequest(
            name=room_name, metadata=metadata, empty_timeout=300, departure_timeout=20))
        await lk.agent_dispatch.create_dispatch(CreateAgentDispatchRequest(
            room=room_name, agent_name=AGENT_NAME, metadata=metadata))
    except Exception as exc:
        call.processed = True
        call.transcript = "Dispatch failed"
        call.summary = f"Dispatch failed: {exc}"
        db.commit()
        raise
    finally:
        await lk.aclose()
    logger.info("Dispatched agent to %s", room_name)
    return room_name


async def assign_inbound_number(assistant: Assistant, phone_number: str) -> None:
    """Make calls to phone_number open a LiveKit room with this assistant's agent in it."""
    trunk_config = {"name": f"Inbound {phone_number}", "numbers": [phone_number]}
    allowed = [ip.strip() for ip in os.getenv("INBOUND_ALLOWED_IPS", "").split(",") if ip.strip()]
    if allowed:
        trunk_config["allowed_addresses"] = allowed

    metadata = json.dumps(assistant_metadata(assistant))
    rule_info = SIPDispatchRuleInfo(
        rule=SIPDispatchRule(dispatch_rule_individual=SIPDispatchRuleIndividual(room_prefix="inbound-")),
        hide_phone_number=False,
        room_config=RoomConfiguration(
            metadata=metadata,
            agents=[RoomAgentDispatch(agent_name=AGENT_NAME, metadata=metadata)],
        ),
    )

    lk = livekit_client()
    try:
        trunks = (await lk.sip.list_sip_inbound_trunk(ListSIPInboundTrunkRequest())).items
        trunk_id = next((t.sip_trunk_id for t in trunks if t.name == trunk_config["name"]), None)
        if not trunk_id:
            created = await lk.sip.create_sip_inbound_trunk(
                CreateSIPInboundTrunkRequest(trunk=SIPInboundTrunkInfo(**trunk_config)))
            trunk_id = created.sip_trunk_id
        rule_info.trunk_ids.append(trunk_id)

        rules = (await lk.sip.list_sip_dispatch_rule(ListSIPDispatchRuleRequest())).items
        existing = next((r for r in rules if trunk_id in r.trunk_ids), None)
        if existing:
            await lk.sip.update_sip_dispatch_rule(existing.sip_dispatch_rule_id, rule_info)
        else:
            await lk.sip.create_sip_dispatch_rule(CreateSIPDispatchRuleRequest(dispatch_rule=rule_info))
    finally:
        await lk.aclose()
