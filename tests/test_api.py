"""API tests: real FastAPI app + throwaway SQLite DB; LiveKit and Gemini are replaced with fakes."""
import base64
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["KNOWLEDGE_DIR"] = os.path.join(_tmp, "knowledge")
os.environ["RECORDINGS_DIR"] = os.path.join(_tmp, "recordings")
os.environ["TWILIO_TRUNK_ID"] = "ST_test"
os.environ["VOBIZ_TRUNK_ID"] = "ST_vobiz_test"
os.environ["SUMMARY_PROVIDER"] = "gemini"  # never reach OpenAI from the tests, even if .env has a key
os.environ["LIVEKIT_URL"] = "wss://example.invalid"
os.environ["LIVEKIT_API_KEY"] = "key"
os.environ["LIVEKIT_API_SECRET"] = "secret"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))

from fastapi.testclient import TestClient  # noqa: E402
from livekit import api as lk_api  # noqa: E402

import main  # noqa: E402
import services  # noqa: E402
from database import Call  # noqa: E402
from tests.test_knowledge_base import fake_embed  # noqa: E402

main.knowledge_base.embed_fn = fake_embed
os.makedirs(main.RECORDINGS_DIR, exist_ok=True)


class FakeLiveKit:
    fail = False
    created = []

    class room:
        @staticmethod
        async def create_room(req):
            if FakeLiveKit.fail:
                raise RuntimeError("livekit down")
            FakeLiveKit.created.append(req)

    class agent_dispatch:
        @staticmethod
        async def create_dispatch(req):
            FakeLiveKit.created.append(req)

    async def aclose(self):
        pass



ASSISTANT = {"name": "Clinic", "type": "outbound", "system_prompt": "Be helpful", "voice": "Puck",
             "language": "en-IN", "summary_prompt": None, "first_message": "", "silence_timeout": 30,
             "re_prompt_interval": 3, "re_prompt_phrase": ""}


def signed_webhook_headers(body: bytes, secret="secret"):
    """Headers LiveKit would send: a JWT carrying the SHA-256 of the body."""
    digest = base64.b64encode(hashlib.sha256(body).digest()).decode()
    token = lk_api.AccessToken("key", secret).with_sha256(digest).to_jwt()
    return {"content-type": "application/webhook+json", "authorization": token}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # temporary patches, so other test files see the real LiveKit / Gemini code
        cls._patches = [
            mock.patch.object(services, "livekit_client", lambda: FakeLiveKit()),
            mock.patch.object(services, "analyze_call", lambda transcript, prompt=None: f"SUMMARY of {len(transcript)} chars"),
        ]
        for p in cls._patches:
            p.start()
        cls._ctx = TestClient(main.app)
        cls.client = cls._ctx.__enter__()  # runs startup (creates tables)

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)
        for p in cls._patches:
            p.stop()

    def make_assistant(self, **over):
        r = self.client.post("/api/assistants", json={**ASSISTANT, **over})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def call_row(self, room):
        from database import SessionLocal
        with SessionLocal() as db:
            return db.query(Call).filter_by(room_name=room).one()

    # ---- assistants
    def test_assistant_crud(self):
        aid = self.make_assistant(first_message="Hello!", summary_prompt="Summarise")
        listed = {a["id"]: a for a in self.client.get("/api/assistants").json()}
        self.assertEqual(listed[aid]["first_message"], "Hello!")
        self.assertEqual(listed[aid]["summary_prompt"], "Summarise")  # must be saved on create, not only on update
        self.assertEqual(self.client.put(f"/api/assistants/{aid}", json={"name": "Renamed", "silence_timeout": 20}).status_code, 200)
        updated = {a["id"]: a for a in self.client.get("/api/assistants").json()}[aid]
        self.assertEqual((updated["name"], updated["silence_timeout"]), ("Renamed", 20))
        self.assertEqual(self.client.delete(f"/api/assistants/{aid}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/assistants/{aid}").status_code, 404)

    def test_validation_errors_use_error_key(self):
        r = self.client.post("/api/assistants", json={**ASSISTANT, "name": ""})
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.json())
        self.assertEqual(self.client.post("/api/assistants", json={**ASSISTANT, "type": "sideways"}).status_code, 400)

    # ---- dispatch
    def test_dispatch_success_creates_call_and_passes_assistant_id(self):
        aid = self.make_assistant()
        FakeLiveKit.created.clear()
        r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "+911234567890", "caller_id": "+15550001111"})
        self.assertEqual(r.status_code, 200, r.text)
        room = r.json()["room"]
        self.assertEqual(self.call_row(room).phone_number, "+911234567890")
        import json
        self.assertEqual(json.loads(FakeLiveKit.created[0].metadata)["assistant_id"], aid)

    def test_vobiz_is_the_default_provider_and_the_caller_id_is_optional(self):
        import json
        aid = self.make_assistant()
        FakeLiveKit.created.clear()
        r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "98765 43210"})  # no provider, no caller id
        self.assertEqual(r.status_code, 200, r.text)
        meta = json.loads(FakeLiveKit.created[0].metadata)
        self.assertEqual((meta["trunk_id"], meta["caller_id"], meta["phone_number"]), ("ST_vobiz_test", "", "+919876543210"))
        self.assertEqual(self.call_row(r.json()["room"]).phone_number, "+919876543210")

    def test_twilio_still_works_and_still_needs_a_caller_id(self):
        import json
        aid = self.make_assistant()
        FakeLiveKit.created.clear()
        r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "+919876543210", "provider": "twilio",
                                                "caller_id": "+15550001111"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(json.loads(FakeLiveKit.created[0].metadata)["trunk_id"], "ST_test")

    def test_bad_phone_numbers_are_rejected_before_anything_is_dialled(self):
        aid = self.make_assistant()
        FakeLiveKit.created.clear()
        for bad in ("12345", "abc", "+91123", "+0123456789", "4155550123", "+9198765432101"):
            r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": bad})
            self.assertEqual(r.status_code, 400, bad)
            self.assertIn("error", r.json())
        r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "+919876543210", "caller_id": "nope"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(FakeLiveKit.created, [])  # nothing was created in LiveKit

    def test_normalize_phone(self):
        n = services.normalize_phone
        for raw in ("9876543210", "09876543210", "919876543210", "+919876543210", "+91 98765 43210", "+91-98765-43210",
                    "(+91) 98765 43210", "00919876543210"):
            self.assertEqual(n(raw), "+919876543210", raw)
        self.assertEqual(n("+14155550123"), "+14155550123")
        self.assertEqual(n("+44 20 7946 0958"), "+442079460958")
        with self.assertRaises(ValueError):
            n("")

    def test_dispatch_rejections(self):
        aid = self.make_assistant()
        inbound = self.make_assistant(type="inbound")
        base = {"assistant_id": aid, "phone_number": "+911234567890", "caller_id": "+911234567891"}
        self.assertEqual(self.client.post("/dispatch", json={**base, "provider": "twilio", "caller_id": ""}).status_code, 400)
        self.assertEqual(self.client.post("/dispatch", json={**base, "provider": "pulse"}).status_code, 400)  # no trunk
        self.assertEqual(self.client.post("/dispatch", json={**base, "assistant_id": inbound}).status_code, 404)

    def test_dispatch_livekit_failure_is_recorded(self):
        aid = self.make_assistant()
        FakeLiveKit.fail = True
        try:
            r = self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "+911234567890", "caller_id": "+911234567891"})
        finally:
            FakeLiveKit.fail = False
        self.assertEqual(r.status_code, 500)
        self.assertIn("livekit down", r.json()["error"])

    # ---- webhook
    def test_webhook_creates_inbound_call_with_language_from_room_metadata(self):
        event = {"event": "participant_joined",
                 "room": {"name": "inbound-abc", "metadata": '{"language": "ta-IN"}'},
                 "participant": {"kind": "SIP", "state": "ACTIVE", "attributes": {"sip.phoneNumber": "+919999999999"}}}
        body = json.dumps(event).encode()
        self.assertEqual(self.client.post("/webhook", content=body, headers=signed_webhook_headers(body)).status_code, 200)
        row = self.call_row("inbound-abc")
        self.assertEqual((row.phone_number, row.language, row.answered), ("+919999999999", "ta-IN", True))

    def test_webhook_rejects_missing_or_wrong_signature(self):
        body = json.dumps({"event": "participant_joined", "room": {"name": "inbound-forged"},
                           "participant": {"kind": "SIP", "state": "ACTIVE"}}).encode()
        self.assertEqual(self.client.post("/webhook", content=body).status_code, 401)
        self.assertEqual(self.client.post("/webhook", content=body, headers=signed_webhook_headers(body, "wrong")).status_code, 401)
        tampered = signed_webhook_headers(b"something else")  # valid signature, different body
        self.assertEqual(self.client.post("/webhook", content=body, headers=tampered).status_code, 401)
        from database import SessionLocal
        with SessionLocal() as db:
            self.assertEqual(db.query(Call).filter_by(room_name="inbound-forged").count(), 0)

    def test_tunnelled_requests_only_reach_the_webhook(self):
        via_tunnel = {"x-forwarded-for": "203.0.113.9"}
        self.assertEqual(self.client.get("/api/calls", headers=via_tunnel).status_code, 403)
        self.assertEqual(self.client.post("/dispatch", json={}, headers=via_tunnel).status_code, 403)
        self.assertEqual(self.client.post("/webhook", content=b"{}", headers=via_tunnel).status_code, 401)  # reaches the signature check
        self.assertEqual(self.client.get("/api/calls").status_code, 200)  # local access unaffected

    # ---- call_complete + recordings
    def new_call(self):
        aid = self.make_assistant()
        return self.client.post("/dispatch", json={"assistant_id": aid, "phone_number": "+919876543210", "caller_id": "+911234567891"}).json()["room"]

    def test_call_complete_unanswered(self):
        room = self.new_call()
        self.assertEqual(self.client.post("/api/call_complete", json={"room_name": room, "answered": False}).status_code, 200)
        row = self.call_row(room)
        self.assertEqual((row.summary, row.duration, row.processed), ("Unanswered call", 0, True))

    def test_call_complete_full_and_idempotent(self):
        room = self.new_call()
        body = {"room_name": room, "answered": True, "duration": 42, "transcript": "AI Speech: hi\nUser Speech: hello"}
        self.client.post("/api/call_complete", json=body)
        row = self.call_row(room)
        self.assertTrue(row.summary.startswith("SUMMARY"))
        self.assertEqual(row.duration, 42)
        self.assertEqual(self.client.post("/api/call_complete", json={**body, "duration": 99}).json()["message"], "Already processed")
        self.assertEqual(self.call_row(room).duration, 42)

    def test_call_complete_short_call_and_unknown_room(self):
        room = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 2, "transcript": "hi"})
        self.assertEqual(self.call_row(room).summary, "Short or empty call.")
        self.assertEqual(self.client.post("/api/call_complete", json={"room_name": "nope"}).status_code, 404)

    def test_recording_served_and_path_traversal_blocked(self):
        room = self.new_call()
        with open(os.path.join(main.RECORDINGS_DIR, f"{room}.wav"), "wb") as f:
            f.write(b"RIFFfake")
        self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 9,
                                                     "transcript": "x", "recording_path": f"/somewhere/else/{room}.wav"})
        call = next(c for c in self.client.get("/api/calls").json() if c["id"] == self.call_row(room).id)
        self.assertTrue(call["has_recording"])
        r = self.client.get(f"/api/calls/{call['id']}/recording")
        self.assertEqual((r.status_code, r.content), (200, b"RIFFfake"))

        evil = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": evil, "answered": True, "duration": 9,
                                                     "transcript": "x", "recording_path": "../../../../etc/passwd"})
        self.assertEqual(self.call_row(evil).recording_path, "passwd")
        self.assertEqual(self.client.get(f"/api/calls/{self.call_row(evil).id}/recording").status_code, 404)

    # ---- stats
    def test_timestamps_are_utc(self):
        self.new_call()
        call = self.client.get("/api/calls").json()[0]
        self.assertTrue(call["start_time"].endswith("Z") and call["created_at"].endswith("Z"))

    def test_latency_summary_is_stored_and_returned_with_the_call(self):
        room = self.new_call()
        latency = {"source": "events", "turns": [{"turn": 1, "response_ms": 812.4, "tools": [], "rag_ms": None},
                                                  {"turn": 2, "response_ms": 1530.2, "rag_ms": 14.2,
                                                   "tools": [{"name": "search_knowledge_base", "ms": 14.2}]}],
                   "response_ms": {"n": 2, "p50": 1171.3, "p95": 1494.3, "p99": 1526.6, "max": 1530.2, "mean": 1171.3},
                   "rag_ms": {"n": 1, "p50": 14.2, "p95": 14.2, "p99": 14.2, "max": 14.2, "mean": 14.2}, "turns_with_rag": 1}
        r = self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 30,
                                                         "transcript": "AI Speech: hi\nUser Speech: hello", "latency": latency})
        self.assertEqual(r.status_code, 200, r.text)
        row = self.client.get("/api/calls").json()
        call = next(c for c in row if c["id"] == self.call_row(room).id)
        self.assertEqual(call["latency"], latency)  # stored as JSON text, returned as an object

    def test_calls_without_latency_return_null(self):
        room = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": room, "answered": False})
        call = next(c for c in self.client.get("/api/calls").json() if c["id"] == self.call_row(room).id)
        self.assertIsNone(call["latency"])

    def test_an_older_database_gets_the_new_nullable_columns_without_losing_calls(self):
        import sqlite3
        import database
        from sqlalchemy import create_engine
        path = os.path.join(tempfile.mkdtemp(), "old.db")
        cols = ["id INTEGER PRIMARY KEY", "phone_number VARCHAR(50)", "start_time DATETIME", "end_time DATETIME", "duration INTEGER",
                "answered BOOLEAN", "transcript TEXT", "summary TEXT", "created_at DATETIME", "language VARCHAR(10)",
                "room_name VARCHAR(100)", "processed BOOLEAN", "webhook_event_id VARCHAR(50)", "joined_time DATETIME",
                "left_time DATETIME", "recording_path VARCHAR(255)"]          # before the latency and analysis columns existed
        with sqlite3.connect(path) as db:
            db.execute(f"CREATE TABLE calls ({', '.join(cols)})")
            db.execute("INSERT INTO calls (id, phone_number, summary) VALUES (1, '+919876543210', 'kept')")
        engine = create_engine(f"sqlite:///{path}")
        self.assertEqual(sorted(database.add_missing_columns(engine)), ["calls.analysis", "calls.latency"])
        database.check_schema(engine)  # nothing left to complain about
        with engine.connect() as conn:
            from sqlalchemy import text
            self.assertEqual(conn.execute(text("SELECT phone_number, summary, latency, analysis FROM calls")).fetchall(),
                             [("+919876543210", "kept", None, None)])  # the old row survived
        self.assertEqual(database.add_missing_columns(engine), [])      # idempotent

    def test_a_database_missing_something_that_cannot_be_added_is_rejected_with_instructions(self):
        import sqlite3
        import database
        from sqlalchemy import create_engine
        path = os.path.join(tempfile.mkdtemp(), "ancient.db")
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE calls (id INTEGER PRIMARY KEY, phone_number VARCHAR(50), start_time DATETIME)")  # no created_at etc.
        engine = create_engine(f"sqlite:///{path}")
        database.add_missing_columns(engine)
        with self.assertRaises(RuntimeError) as ctx:
            database.check_schema(engine)
        self.assertIn("created_at", str(ctx.exception))
        self.assertIn("delete the database file", str(ctx.exception))
        database.check_schema()  # the current test database is fine

    def test_a_summary_cut_off_by_a_restart_is_marked_not_left_pending_forever(self):
        from database import SessionLocal
        room = self.new_call()
        with SessionLocal() as db:
            call = db.query(Call).filter_by(room_name=room).one()
            call.summary, call.processed = main.PENDING_SUMMARY, True  # as if the background job died with the container
            db.commit()
        self.assertGreaterEqual(main.recover_interrupted_summaries(), 1)
        self.assertEqual(self.call_row(room).summary, main.INTERRUPTED_SUMMARY)
        self.assertEqual(main.recover_interrupted_summaries(), 0)  # nothing left to fix; finished summaries are untouched

    def test_structured_openai_analysis_is_stored_and_returned_with_the_call(self):
        from schemas import CallAnalysis
        analysis = {"summary": "Asked about fees and a discount.", "caller_intent": "price", "topics": ["fee"], "sentiment": "neutral",
                    "outcome": "partially_resolved", "action_items": ["call back"], "unanswered_questions": ["discount?"],
                    "follow_up_needed": True}
        room = self.new_call()
        with mock.patch.dict(os.environ, {"SUMMARY_PROVIDER": "openai"}), \
                mock.patch.object(services, "analyze_with_openai", return_value=CallAnalysis(**analysis)):
            self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 30,
                                                         "transcript": "AI Speech: hi\nUser Speech: fees?"})
        call = next(c for c in self.client.get("/api/calls").json() if c["id"] == self.call_row(room).id)
        self.assertEqual(call["summary"], analysis["summary"])
        self.assertEqual(call["analysis"], analysis)

    def test_gemini_summaries_have_no_structured_analysis(self):
        room = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 30, "transcript": "AI Speech: hi\nUser Speech: yo"})
        call = next(c for c in self.client.get("/api/calls").json() if c["id"] == self.call_row(room).id)
        self.assertIsNone(call["analysis"])
        self.assertTrue(call["summary"].startswith("SUMMARY"))

    def test_a_stored_call_can_be_summarised_again(self):
        room = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": room, "answered": True, "duration": 30, "transcript": "AI Speech: hi\nUser Speech: yo"})
        call_id = self.call_row(room).id
        from database import SessionLocal
        with SessionLocal() as db:  # pretend the first attempt failed
            db.get(Call, call_id).summary = "Summarization failed"
            db.commit()
        r = self.client.post(f"/api/calls/{call_id}/summarize")
        self.assertEqual((r.status_code, r.json()["provider"]), (202, "gemini"))
        self.assertTrue(self.call_row(room).summary.startswith("SUMMARY"))  # the background job has run by now

    def test_resummarize_rejects_calls_without_a_conversation_and_a_summary_already_in_progress(self):
        unanswered = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": unanswered, "answered": False})
        self.assertEqual(self.client.post(f"/api/calls/{self.call_row(unanswered).id}/summarize").status_code, 400)
        self.assertEqual(self.client.post("/api/calls/999999/summarize").status_code, 404)
        busy = self.new_call()
        self.client.post("/api/call_complete", json={"room_name": busy, "answered": True, "duration": 30, "transcript": "AI Speech: hi\nUser Speech: yo"})
        from database import SessionLocal
        with SessionLocal() as db:
            db.get(Call, self.call_row(busy).id).summary = main.PENDING_SUMMARY
            db.commit()
        self.assertEqual(self.client.post(f"/api/calls/{self.call_row(busy).id}/summarize").status_code, 409)

    def test_stats_shape(self):
        self.new_call()
        s = self.client.get("/api/stats").json()
        self.assertGreaterEqual(s["total_calls"], 1)
        self.assertIsInstance(s["avg_duration"], float)
        self.assertIn("en-IN", s["calls_by_lang"])

    # ---- knowledge base
    def upload(self, name, data, **form):
        return self.client.post("/api/knowledge", files={"file": (name, io.BytesIO(data))}, data=form)

    def kb_docs(self):
        return {d["doc_id"]: d for d in self.client.get("/api/knowledge").json()}

    def test_knowledge_upload_list_delete(self):
        doc = open(os.path.join(ROOT, "sample_docs", "clinic_faq.md"), "rb").read()
        r = self.upload("clinic_faq.md", doc, assistant_id="7")
        self.assertEqual(r.status_code, 202, r.text)
        doc_id = r.json()["doc_id"]
        d = self.kb_docs()[doc_id]  # indexing runs in the background and has finished by now
        self.assertEqual((d["status"], d["assistant_id"], d["done"] == d["total"] > 0), ("ready", 7, True))
        self.assertEqual(self.client.delete(f"/api/knowledge/{doc_id}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/knowledge/{doc_id}").status_code, 404)

    def test_knowledge_upload_rejections(self):
        self.assertEqual(self.upload("a.md", b"x", assistant_id="abc").status_code, 400)
        self.assertEqual(self.upload("empty.md", b"   ").status_code, 400)
        self.assertEqual(self.upload("notes.docx", b"hello").status_code, 400)
        old = main.MAX_UPLOAD_BYTES
        main.MAX_UPLOAD_BYTES = 100
        try:
            r = self.upload("big.txt", b"x" * 101)
        finally:
            main.MAX_UPLOAD_BYTES = old
        self.assertEqual(r.status_code, 413)
        self.assertIn("too large", r.json()["error"])

    def test_large_document_is_indexed_and_searchable(self):
        paragraphs = [f"Section {i}. Fee for service number {i} is {i * 7} rupees and takes {i % 9} days." for i in range(6000)]
        paragraphs.insert(3141, "The night pharmacist is Mr. Tarun Bhalla who works from eight in the evening.")
        data = "\n\n".join(paragraphs).encode()
        self.assertGreater(len(data), 400_000)
        doc_id = self.upload("large.txt", data, assistant_id="55").json()["doc_id"]
        d = self.kb_docs()[doc_id]
        self.assertEqual(d["status"], "ready")
        self.assertGreater(d["chunks"], 300)
        top = main.knowledge_base.search("who is the night pharmacist", assistant_id=55, k=1)[0]
        self.assertIn("Tarun Bhalla", top["text"])
        self.client.delete(f"/api/knowledge/{doc_id}")

    def test_too_many_chunks_fails_cleanly_and_can_be_dismissed(self):
        old = main.MAX_CHUNKS_PER_DOC
        main.MAX_CHUNKS_PER_DOC = 3
        try:
            doc_id = self.upload("long.txt", ("word " * 5000).encode()).json()["doc_id"]
        finally:
            main.MAX_CHUNKS_PER_DOC = old
        d = self.kb_docs()[doc_id]
        self.assertEqual(d["status"], "failed")
        self.assertIn("too large", d["error"])
        self.assertEqual(main.knowledge_base.search("word", k=1), [])  # nothing half-indexed
        self.assertEqual(self.client.delete(f"/api/knowledge/{doc_id}").status_code, 200)
        self.assertNotIn(doc_id, self.kb_docs())

    def test_embedding_failure_leaves_no_partial_document(self):
        calls = {"n": 0}

        def flaky(texts, task_type):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("quota exhausted")
            return fake_embed(texts, task_type)

        main.knowledge_base.embed_fn = flaky
        try:
            doc_id = self.upload("flaky.txt", ("\n\n".join(f"paragraph {i} " * 40 for i in range(300))).encode()).json()["doc_id"]
        finally:
            main.knowledge_base.embed_fn = fake_embed
        d = self.kb_docs()[doc_id]
        self.assertEqual(d["status"], "failed")
        self.assertIn("quota exhausted", d["error"])
        self.assertTrue(0 < d["done"] < d["total"])  # progress was reported before it failed
        self.assertEqual(main.knowledge_base.search("paragraph", k=1), [])
        self.client.delete(f"/api/knowledge/{doc_id}")

    def test_processing_documents_are_listed_and_cannot_be_deleted(self):
        main.ingest_jobs["job123"] = {"filename": "slow.pdf", "assistant_id": None, "status": "processing",
                                      "stage": "embedding", "done": 50, "total": 200, "error": None}
        try:
            d = self.kb_docs()["job123"]
            self.assertEqual((d["status"], d["done"], d["total"]), ("processing", 50, 200))
            self.assertEqual(self.client.delete("/api/knowledge/job123").status_code, 409)
        finally:
            main.ingest_jobs.pop("job123", None)


if __name__ == "__main__":
    unittest.main()
