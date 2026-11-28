"""Request / response models. They also drive the interactive docs at /docs."""
import json
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator

# stored as naive UTC; the trailing Z lets the browser convert to the viewer's local time
UtcDateTime = Annotated[datetime, PlainSerializer(lambda v: v.isoformat() + "Z" if v.tzinfo is None else v.isoformat(), return_type=str)]


class AssistantCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    type: Literal["inbound", "outbound"]
    system_prompt: str = Field(min_length=1)
    voice: str = Field(min_length=1, max_length=50)
    language: str = Field(min_length=1, max_length=10)
    summary_prompt: Optional[str] = None
    first_message: Optional[str] = ""
    silence_timeout: int = Field(default=30, ge=1, le=600)
    re_prompt_interval: int = Field(default=3, ge=1, le=120)
    re_prompt_phrase: Optional[str] = ""


class AssistantUpdate(BaseModel):
    """All fields optional: only the ones sent are changed."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    type: Optional[Literal["inbound", "outbound"]] = None
    system_prompt: Optional[str] = Field(default=None, min_length=1)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=50)
    language: Optional[str] = Field(default=None, min_length=1, max_length=10)
    summary_prompt: Optional[str] = None
    first_message: Optional[str] = None
    silence_timeout: Optional[int] = Field(default=None, ge=1, le=600)
    re_prompt_interval: Optional[int] = Field(default=None, ge=1, le=120)
    re_prompt_phrase: Optional[str] = None


class AssistantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    type: str
    system_prompt: str
    first_message: str = ""
    voice: str
    language: str
    summary_prompt: Optional[str] = None
    created_at: UtcDateTime
    silence_timeout: int
    re_prompt_interval: int
    re_prompt_phrase: str = ""

    @field_validator("first_message", "re_prompt_phrase", mode="before")
    @classmethod
    def none_to_empty(cls, v):
        return v or ""


class CallAnalysis(BaseModel):
    """The structured summary OpenAI returns for a call. Every field is required, as OpenAI's strict mode needs."""
    summary: str = Field(description="Two to four plain sentences: what the caller wanted and what happened.")
    caller_intent: str = Field(description="One short phrase for what the caller was trying to do.")
    topics: List[str] = Field(description="Subjects discussed, as short phrases. Empty if none.")
    sentiment: Literal["positive", "neutral", "negative", "mixed"] = Field(description="The caller's overall sentiment.")
    outcome: Literal["resolved", "partially_resolved", "unresolved", "no_conversation"] = Field(
        description="Whether the caller got what they needed; no_conversation if nothing meaningful was said.")
    action_items: List[str] = Field(description="Things someone should do after the call (a callback, a booking). Empty if none.")
    unanswered_questions: List[str] = Field(
        description="Questions the caller asked that the assistant could not answer. Empty if none; useful to find gaps in the documents.")
    follow_up_needed: bool = Field(description="True if a person should follow up with the caller.")


class DispatchRequest(BaseModel):
    assistant_id: int
    phone_number: str = Field(min_length=3, max_length=30)
    provider: str = "vobiz"
    caller_id: str = ""


class AssignInboundRequest(BaseModel):
    assistant_id: int
    phone_number: str = Field(min_length=3, max_length=30)


class CallCompleteRequest(BaseModel):
    """Sent by the voice agent when a call ends."""
    room_name: str = Field(min_length=1)
    answered: bool = False
    duration: int = Field(default=0, ge=0)
    transcript: str = ""
    summary_prompt: Optional[str] = None
    recording_path: Optional[str] = None
    latency: Optional[dict] = None  # TurnTracker.summary() from rag/latency.py


class CallOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    phone_number: str
    start_time: UtcDateTime
    duration: Optional[int] = None
    answered: Optional[bool] = None
    transcript: Optional[str] = None
    summary: Optional[str] = None
    created_at: UtcDateTime
    language: Optional[str] = None
    has_recording: bool = False
    latency: Optional[dict] = None
    analysis: Optional[dict] = None  # CallAnalysis as a plain dict, when OpenAI wrote the summary

    @field_validator("latency", "analysis", mode="before")
    @classmethod
    def parse_latency(cls, v):
        if isinstance(v, str):  # stored as JSON text
            try:
                return json.loads(v)
            except ValueError:
                return None
        return v


class StatsOut(BaseModel):
    total_calls: int
    avg_duration: float
    calls_by_lang: Dict[str, int]


class KnowledgeDocOut(BaseModel):
    doc_id: str
    filename: str
    assistant_id: Optional[int] = None
    chunks: int
    status: Literal["ready", "processing", "failed"] = "ready"
    stage: Optional[str] = None  # while processing: queued / extracting / embedding
    done: int = 0                # chunks embedded so far
    total: int = 0               # chunks to embed (0 until the text has been split)
    error: Optional[str] = None
