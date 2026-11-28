"""Database engine, session dependency and models. SQLite by default; set DATABASE_URL for MySQL."""
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

def utcnow() -> datetime:
    """Naive UTC time. Everything is stored in UTC; the API adds a 'Z' and the browser localises it."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{os.path.join(PROJECT_ROOT, 'call_contact.db')}"

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


class Call(Base):
    __tablename__ = "calls"
    id = Column(Integer, primary_key=True)
    phone_number = Column(String(50), nullable=False)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime)
    duration = Column(Integer)
    answered = Column(Boolean, default=False)
    transcript = Column(Text)
    summary = Column(Text)
    created_at = Column(DateTime, default=utcnow)
    language = Column(String(10))
    room_name = Column(String(100), index=True)
    processed = Column(Boolean, default=False)
    webhook_event_id = Column(String(50))
    joined_time = Column(DateTime, nullable=True)
    left_time = Column(DateTime, nullable=True)
    recording_path = Column(String(255), nullable=True)  # file name inside RECORDINGS_DIR
    latency = Column(Text, nullable=True)  # JSON: per-turn response times reported by the agent (rag/latency.py)
    analysis = Column(Text, nullable=True)  # JSON: structured summary written by OpenAI (schemas.CallAnalysis)


class Assistant(Base):
    __tablename__ = "assistants"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    type = Column(String(20), nullable=False)  # 'inbound' or 'outbound'
    system_prompt = Column(Text, nullable=False)
    voice = Column(String(50), nullable=False)
    language = Column(String(10), nullable=False)
    summary_prompt = Column(Text, nullable=True)
    first_message = Column(Text, nullable=True)
    silence_timeout = Column(Integer, default=30)
    re_prompt_interval = Column(Integer, default=3)
    re_prompt_phrase = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)


def check_schema(bind=None):
    """There are no migrations and create_all never alters an existing table, so a database file from an older
    version silently lacks new columns and every call to it fails with an unclear error. Say what to do instead."""
    from sqlalchemy import inspect
    inspector = inspect(bind or engine)
    problems = []
    for table in Base.metadata.sorted_tables:
        if not inspector.has_table(table.name):
            continue
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        missing = [c.name for c in table.columns if c.name not in existing]
        if missing:
            problems.append(f"{table.name}: {', '.join(missing)}")
    if problems:
        raise RuntimeError(
            "The database was created by an older version and is missing columns (" + "; ".join(problems) + "). "
            "There are no migrations: stop the app, delete the database file (call_contact.db, or data/call_contact.db "
            "under Docker) and start again. Existing call history is lost when you do.")


def add_missing_columns(bind=None):
    """Add plain nullable columns that an older database file lacks (ALTER TABLE ADD COLUMN), so adding a field to a
    model no longer means deleting the database and losing the call history. Anything else (a NOT NULL column, one with
    a default) is left for check_schema to report. Returns the names added."""
    from sqlalchemy import inspect, text
    eng = bind or engine
    inspector = inspect(eng)
    added = []
    for table in Base.metadata.sorted_tables:
        if not inspector.has_table(table.name):
            continue
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        for col in table.columns:
            if col.name not in existing and col.nullable and col.default is None and col.server_default is None:
                with eng.begin() as conn:
                    conn.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(dialect=eng.dialect)}"))
                added.append(f"{table.name}.{col.name}")
    return added


def init_db():
    Base.metadata.create_all(bind=engine)
    add_missing_columns()
    check_schema()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
