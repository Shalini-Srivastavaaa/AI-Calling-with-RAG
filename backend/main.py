"""FastAPI backend: assistants, call dispatch, LiveKit webhook, call history, knowledge base.

Run:  uvicorn main:app --reload --port 8000      (interactive docs at http://localhost:8000/docs)
"""
import json
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from livekit.api import TokenVerifier, WebhookReceiver
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

load_dotenv()
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import schemas  # noqa: E402
import services  # noqa: E402
from database import Assistant, Call, SessionLocal, get_db, init_db, utcnow  # noqa: E402
from rag.knowledge_base import KnowledgeBase, extract_text  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend")

RECORDINGS_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, os.getenv("RECORDINGS_DIR") or "recordings"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_CHUNKS_PER_DOC = int(os.getenv("MAX_CHUNKS_PER_DOC", "60000"))  # about 20 MB of text
ALLOWED_UPLOADS = (".pdf", ".txt", ".md")
knowledge_base = KnowledgeBase()
ingest_jobs: Dict[str, dict] = {}  # documents currently being indexed (or that failed); lost on restart


PENDING_SUMMARY = "Summary pending..."
INTERRUPTED_SUMMARY = "Summary interrupted: the backend restarted before it was written (the transcript is saved)."


def recover_interrupted_summaries() -> int:
    """Summaries are written by a background job, which a restart kills. Without this, those calls would say
    'Summary pending...' forever."""
    with SessionLocal() as db:
        n = db.query(Call).filter(Call.summary == PENDING_SUMMARY).update({Call.summary: INTERRUPTED_SUMMARY})
        db.commit()
    return n


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    stuck = recover_interrupted_summaries()
    if stuck:
        logger.warning("%s call(s) had a summary still being written when the backend last stopped; marked as interrupted", stuck)
    missing = [k for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "GOOGLE_API_KEY") if not os.getenv(k)]
    if missing:
        logger.warning("Not set in .env: %s - calls and summaries will fail until they are filled in", ", ".join(missing))
    yield


app = FastAPI(title="AI Calling with RAG", version="1.0", lifespan=lifespan)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


# If this API is reached through a public tunnel (ngrok / cloudflared add forwarding headers), only the
# signed LiveKit webhook is allowed through, so a tunnel for webhooks does not expose calls, transcripts
# or recordings. Set ALLOW_PUBLIC_API=1 to turn this off.
TUNNEL_HEADERS = ("x-forwarded-for", "x-forwarded-host", "cf-connecting-ip", "cf-ray")


@app.middleware("http")
async def block_public_api(request: Request, call_next):
    via_tunnel = any(h in request.headers for h in TUNNEL_HEADERS)
    if via_tunnel and request.url.path != "/webhook" and os.getenv("ALLOW_PUBLIC_API") != "1":
        return JSONResponse({"error": "This endpoint is only available locally"}, status_code=403)
    return await call_next(request)


# The dashboard reads `data.error` from failed responses, so keep that shape.
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
    return JSONResponse({"error": f"Invalid request - {problems}"}, status_code=400)


def get_or_404(db: Session, model, obj_id: int, what: str):
    obj = db.get(model, obj_id)
    if not obj:
        raise HTTPException(404, f"{what} not found")
    return obj


# ---------------------------------------------------------------- assistants
@app.get("/api/assistants", response_model=List[schemas.AssistantOut])
def list_assistants(db: Session = Depends(get_db)):
    return db.query(Assistant).order_by(Assistant.id).all()


@app.post("/api/assistants", status_code=201)
def create_assistant(body: schemas.AssistantCreate, db: Session = Depends(get_db)):
    assistant = Assistant(**body.model_dump())
    db.add(assistant)
    db.commit()
    return {"message": "Assistant created", "id": assistant.id}


@app.put("/api/assistants/{assistant_id}")
def update_assistant(assistant_id: int, body: schemas.AssistantUpdate, db: Session = Depends(get_db)):
    assistant = get_or_404(db, Assistant, assistant_id, "Assistant")
    for field, value in body.model_dump(exclude_unset=True).items():
        if value is None and field in ("name", "type", "system_prompt", "voice", "language"):
            continue
        setattr(assistant, field, value)
    db.commit()
    return {"message": "Assistant updated"}


@app.delete("/api/assistants/{assistant_id}")
def delete_assistant(assistant_id: int, db: Session = Depends(get_db)):
    db.delete(get_or_404(db, Assistant, assistant_id, "Assistant"))
    db.commit()
    return {"message": "Assistant deleted"}


# ---------------------------------------------------------------- placing / receiving calls
@app.post("/dispatch")
async def dispatch_call(body: schemas.DispatchRequest, db: Session = Depends(get_db)):
    """Start an outbound call: the agent joins a new room and dials the number."""
    if body.provider == "twilio" and not body.caller_id:
        raise HTTPException(400, "Caller ID required for Twilio")
    try:
        phone_number = services.normalize_phone(body.phone_number)
        # optional for Vobiz: empty means LiveKit uses the trunk's own number, which must be one on the Vobiz account
        caller_id = services.normalize_phone(body.caller_id) if body.caller_id.strip() else ""
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    trunk_id = services.trunk_id_for(body.provider)
    if not trunk_id:
        raise HTTPException(400, f"No SIP trunk configured for provider '{body.provider}'. "
                                 f"Set {body.provider.upper()}_TRUNK_ID in .env")
    assistant = db.get(Assistant, body.assistant_id)
    if not assistant or assistant.type != "outbound":
        raise HTTPException(404, "Invalid outbound assistant")
    try:
        room_name = await services.dispatch_outbound(db, assistant, phone_number, trunk_id, caller_id)
    except Exception as exc:
        logger.exception("Dispatch failed")
        raise HTTPException(500, str(exc))
    return {"message": "Call dispatched successfully", "room": room_name}


@app.post("/api/assign_inbound")
async def assign_inbound(body: schemas.AssignInboundRequest, db: Session = Depends(get_db)):
    """Route calls arriving on a phone number to an inbound assistant."""
    assistant = db.get(Assistant, body.assistant_id)
    if not assistant or assistant.type != "inbound":
        raise HTTPException(404, "Invalid inbound assistant")
    try:
        await services.assign_inbound_number(assistant, body.phone_number)
    except Exception as exc:
        logger.exception("Inbound assignment failed")
        raise HTTPException(500, str(exc))
    return {"message": "Assigned successfully"}


def _event_time(event: dict) -> datetime:
    try:
        ts = int(event.get("createdAt") or 0)
        return datetime.fromtimestamp(ts, timezone.utc).replace(tzinfo=None) if ts else utcnow()
    except (ValueError, OverflowError, OSError):
        return utcnow()


def _room_language(room_info: dict) -> str:
    """Inbound rooms carry the assistant's settings in their metadata (set by the dispatch rule)."""
    try:
        return json.loads(room_info.get("metadata") or "{}").get("language") or "en-IN"
    except ValueError:
        return "en-IN"


@app.post("/webhook")
async def livekit_webhook(request: Request, db: Session = Depends(get_db)):
    """LiveKit room events: creates inbound call rows and tracks when a call was answered."""
    body = await request.body()  # LiveKit sends content-type application/webhook+json
    api_key, api_secret = os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET")
    if api_key and api_secret:
        try:
            WebhookReceiver(TokenVerifier(api_key, api_secret)).receive(
                body.decode(), request.headers.get("Authorization", ""))
        except Exception:
            raise HTTPException(401, "Invalid webhook signature")
    event = json.loads(body or b"{}")
    event_type = event.get("event")
    room_info = event.get("room") or {}
    room_name = room_info.get("name")
    if not room_name:
        return JSONResponse(content=None, status_code=200)

    participant = event.get("participant") or {}
    attributes = participant.get("attributes") or {}
    call = db.query(Call).filter_by(room_name=room_name).order_by(Call.id.desc()).first()
    is_active_sip = (participant.get("kind") == "SIP" and participant.get("state") == "ACTIVE")

    if event_type in ("participant_joined", "participant_updated") and is_active_sip:
        if event_type == "participant_updated" and attributes.get("sip.callStatus") != "active":
            return JSONResponse(content=None, status_code=200)
        if not call:  # inbound call: nobody created a row yet
            phone = attributes.get("sip.phoneNumber") or participant.get("name", "Unknown").replace("Phone ", "")
            call = Call(phone_number=phone, start_time=_event_time(event), language=_room_language(room_info),
                        answered=True, room_name=room_name)
            db.add(call)
            logger.info("Inbound call created: %s in %s", phone, room_name)
        call.answered = True
        if not call.joined_time:
            call.joined_time = _event_time(event)
        db.commit()

    elif event_type == "participant_left" and participant.get("identity") == "ai-agent" and call:
        call.left_time = _event_time(event)
        db.commit()

    elif (event_type == "track_published" and participant.get("identity") == "ai-agent"
          and (event.get("track") or {}).get("source") == "MICROPHONE" and call):
        call.joined_time = _event_time(event)
        call.answered = True
        db.commit()

    return JSONResponse(content=None, status_code=200)


def _summarize_call(call_id: int, transcript: str, summary_prompt: Optional[str]):
    """Runs after the response: the agent only has a few seconds to shut down, Gemini can take longer."""
    analysis = None
    try:
        summary, analysis = services.summarize_transcript(transcript, summary_prompt)
    except Exception:
        logger.exception("Summarization failed")
        summary = "Summarization failed"
    with SessionLocal() as db:
        call = db.get(Call, call_id)
        if call:
            call.summary = summary
            call.analysis = json.dumps(analysis) if analysis else None
            db.commit()


@app.post("/api/calls/{call_id}/summarize", status_code=202)
def resummarize_call(call_id: int, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Write the summary again from the stored transcript, for example after adding an OpenAI key or when the first
    attempt failed. A custom summary prompt is not stored with the call, so the default instructions are used."""
    call = get_or_404(db, Call, call_id, "Call")
    if not call.transcript or "Speech:" not in call.transcript:
        raise HTTPException(400, "This call has no conversation transcript to summarise")
    if call.summary == PENDING_SUMMARY:
        raise HTTPException(409, "A summary is already being written for this call")
    call.summary = PENDING_SUMMARY
    db.commit()
    background.add_task(_summarize_call, call.id, call.transcript, None)
    return {"message": "Summarising", "provider": services.summary_provider()}


@app.post("/api/call_complete")
def call_complete(body: schemas.CallCompleteRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Called by the voice agent when a call ends: saves transcript, duration and recording, then summarises."""
    call = db.query(Call).filter_by(room_name=body.room_name).order_by(Call.id.desc()).first()
    if not call:
        raise HTTPException(404, "Call not found")
    if call.processed:
        return {"message": "Already processed"}

    answered = body.answered or bool(call.answered)
    transcript = body.transcript.strip()
    call.answered = answered
    call.end_time = utcnow()
    call.duration = body.duration if answered else 0
    # keep only the file name, so the recording endpoint can never be pointed at an arbitrary file
    call.recording_path = os.path.basename(body.recording_path) if body.recording_path else None
    call.latency = json.dumps(body.latency) if body.latency else None

    summarize = False
    if not answered:
        call.transcript, call.summary = "Call not answered", "Unanswered call"
    elif body.duration < 5 or not transcript:
        call.transcript = transcript or "Short or empty call - no transcription needed."
        call.summary = "Short or empty call."
    else:
        call.transcript = transcript
        call.summary = PENDING_SUMMARY
        summarize = True

    call.processed = True
    db.commit()
    if summarize:
        background.add_task(_summarize_call, call.id, transcript, body.summary_prompt)
    logger.info("Call complete for %s: answered=%s, %ss", body.room_name, answered, body.duration)
    return {"message": "Call saved"}


# ---------------------------------------------------------------- history & stats
@app.get("/api/calls", response_model=List[schemas.CallOut])
def list_calls(db: Session = Depends(get_db)):
    calls = db.query(Call).order_by(Call.id.desc()).all()
    return [schemas.CallOut.model_validate(c).model_copy(update={"has_recording": bool(c.recording_path)})
            for c in calls]


@app.get("/api/calls/{call_id}/recording")
def get_recording(call_id: int, db: Session = Depends(get_db)):
    call = db.get(Call, call_id)
    path = os.path.join(RECORDINGS_DIR, os.path.basename(call.recording_path)) if call and call.recording_path else None
    if not path or not os.path.isfile(path):
        raise HTTPException(404, "Recording not found")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/stats", response_model=schemas.StatsOut)
def get_stats(db: Session = Depends(get_db)):
    by_lang: Dict[str, int] = {
        (lang or "unknown"): n
        for lang, n in db.query(Call.language, func.count(Call.id)).group_by(Call.language).all()
    }
    return {
        "total_calls": db.query(func.count(Call.id)).scalar() or 0,
        "avg_duration": float(db.query(func.avg(Call.duration)).scalar() or 0),
        "calls_by_lang": by_lang,
    }


# ---------------------------------------------------------------- knowledge base (RAG)
@app.get("/api/knowledge", response_model=List[schemas.KnowledgeDocOut])
def list_knowledge():
    """Indexed documents plus any still being processed (or failed), so the dashboard can show progress."""
    docs = [{**d, "status": "ready", "done": d["chunks"], "total": d["chunks"]}
            for d in knowledge_base.list_documents()]
    for doc_id, job in list(ingest_jobs.items()):
        docs.append({"doc_id": doc_id, "filename": job["filename"], "assistant_id": job["assistant_id"],
                     "chunks": job["done"], "status": job["status"], "stage": job["stage"],
                     "done": job["done"], "total": job["total"], "error": job["error"]})
    return docs


def _ingest_document(doc_id: str, filename: str, data: bytes, assistant_id: Optional[int]):
    """Extract, chunk and embed a document in the background; large files can take minutes."""
    job = ingest_jobs[doc_id]

    def progress(done: int, total: int):
        job["done"], job["total"] = done, total

    try:
        job["stage"] = "extracting"
        text = extract_text(filename, data)
        job["stage"] = "embedding"
        knowledge_base.add_document(filename, text, assistant_id, doc_id=doc_id,
                                    progress=progress, max_chunks=MAX_CHUNKS_PER_DOC)
        ingest_jobs.pop(doc_id, None)  # now listed as a normal, searchable document
        logger.info("Indexed %s (%s chunks)", filename, job["total"])
    except Exception as exc:
        logger.exception("Indexing %s failed", filename)
        message = str(exc) or exc.__class__.__name__
        if "no text" in message and filename.lower().endswith(".pdf"):
            message += " (scanned PDFs without a text layer are not supported)"
        job.update(status="failed", stage=None, error=message)


@app.post("/api/knowledge", status_code=202)
def upload_knowledge(background: BackgroundTasks, file: UploadFile = File(...),
                     assistant_id: Optional[str] = Form(None)):
    """Upload a .pdf/.txt/.md file (up to MAX_UPLOAD_MB). Indexing continues in the background:
    poll GET /api/knowledge for progress. assistant_id limits it to one assistant (omit = all)."""
    filename = file.filename or "upload.txt"
    if not filename.lower().endswith(ALLOWED_UPLOADS):
        raise HTTPException(400, "Only .pdf, .txt and .md files are supported")
    try:
        target = int(assistant_id) if assistant_id else None
    except ValueError:
        raise HTTPException(400, "Invalid assistant_id")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB)")
    if not data.strip():
        raise HTTPException(400, "File is empty")

    doc_id = uuid.uuid4().hex[:12]
    ingest_jobs[doc_id] = {"filename": filename, "assistant_id": target, "status": "processing",
                           "stage": "queued", "done": 0, "total": 0, "error": None}
    background.add_task(_ingest_document, doc_id, filename, data, target)
    return {"doc_id": doc_id, "status": "processing"}


@app.delete("/api/knowledge/{doc_id}")
def delete_knowledge(doc_id: str):
    job = ingest_jobs.get(doc_id)
    if job:
        if job["status"] == "processing":
            raise HTTPException(409, "Still being indexed - wait for it to finish")
        ingest_jobs.pop(doc_id, None)  # dismiss a failed upload
        return {"message": "Deleted"}
    if not knowledge_base.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"message": "Deleted"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
