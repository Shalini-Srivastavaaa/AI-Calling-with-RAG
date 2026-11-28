"""Tiny file-based knowledge base for RAG.

Documents are split into chunks, embedded (by default with a small local model, no API key or quota;
optionally with Gemini), and stored as a JSON file (text + metadata)
plus a numpy file (embeddings). Search compares the query with every chunk, which is fast enough
for thousands of chunks. No server or extra database is needed, and the backend (writer) and the
voice agent (reader) share the same folder.
"""
import json
import logging
import os
import re
import threading
import time
import uuid

import numpy as np

from rag.hybrid import BM25

logger = logging.getLogger("rag")

# 'local' (default): BAAI/bge-small-en-v1.5 run on the CPU with fastembed. Free, no quota, works offline once the
# model is downloaded (about 67 MB, baked into the Docker image), and a query takes milliseconds instead of a
# 0.4-0.75 s API round trip. English only. 'gemini': Google's embedding API (multilingual, free tier capped
# at 1,000 texts per day). Switching provider or model means deleting knowledge_store/ and re-uploading.
EMBEDDING_PROVIDER = (os.getenv("EMBEDDING_PROVIDER") or "local").lower()
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5"
# where the local model is downloaded to (git-ignored models/ folder; the Docker image bakes it into /app/models)
LOCAL_MODEL_DIR = os.getenv("LOCAL_MODEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
# BGE English models retrieve better from short questions when the query carries this instruction
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")  # gemini provider only
# Gemini only: smaller vectors (768 instead of 3072) keep big documents fast and small. 0 = model default.
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
EMBED_BATCH = 25  # chunks per embedding request (also the progress granularity)
# 'hybrid' = vector + keyword search merged with Reciprocal Rank Fusion; 'vector' = vector only
SEARCH_MODE = (os.getenv("RAG_SEARCH_MODE") or "hybrid").lower()
SEARCH_DEPTH = 50  # candidates taken from each ranking before they are merged
RRF_K = 60         # standard Reciprocal Rank Fusion constant
SEARCH_K = 5       # passages the voice agent receives for one search
MAX_PER_DOC = 3    # of those, at most this many from one document while other documents have matches
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def default_store_dir() -> str:
    return os.path.abspath(os.path.join(PROJECT_ROOT, os.getenv("KNOWLEDGE_DIR") or "knowledge_store"))


class EmbeddingQuotaExceeded(RuntimeError):
    """The embedding quota is used up for a long time (for example the free tier's daily limit)."""


def _retry_seconds(exc):
    """Seconds Google says to wait, parsed from the error text (None if it does not say)."""
    match = re.search(r"seconds:\s*(\d+)", str(exc))
    return int(match.group(1)) if match else None


def gemini_embed(texts, task_type):
    """Embed a list of strings with Gemini. task_type: 'retrieval_document' or 'retrieval_query'.

    Free-tier keys hit rate limits quickly when a big document is indexed, so rate-limit and temporary
    server errors are retried with a growing pause. Queries made during a live call retry only briefly.
    """
    import google.generativeai as genai
    from google.api_core import exceptions as gexc
    from rag.gemini import configure

    configure()  # once per process; reconfiguring on every call adds about 2 s to each lookup
    retryable = (gexc.ResourceExhausted, gexc.ServiceUnavailable, gexc.DeadlineExceeded, gexc.InternalServerError)
    attempts = 7 if task_type == "retrieval_document" else 2
    extra = {"output_dimensionality": EMBEDDING_DIMENSIONS} if EMBEDDING_DIMENSIONS > 0 else {}

    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        for attempt in range(attempts):
            try:
                result = genai.embed_content(model=EMBEDDING_MODEL, content=batch, task_type=task_type, **extra)
                break
            except retryable as exc:
                wait = _retry_seconds(exc)
                daily = "PerDay" in str(exc) or "per day" in str(exc)
                if isinstance(exc, gexc.ResourceExhausted) and (daily or (wait or 0) > 120):
                    # waiting will not help (the free tier allows 1,000 embedded texts per day per model)
                    hours = f" It resets in about {wait / 3600:.0f} h." if wait else ""
                    raise EmbeddingQuotaExceeded(
                        "The Gemini embedding quota is used up (the free tier allows 1,000 embedded texts per day "
                        f"per model).{hours} Enable billing on the Google project, try again later, or set "
                        "EMBEDDING_MODEL to another embedding model and re-upload.") from exc
                if attempt == attempts - 1:
                    raise
                time.sleep(min(wait if wait else 2 ** (attempt + 1), 60))
        vectors.extend(result["embedding"])
    return np.array(vectors, dtype=np.float32)


_local_model = None
_local_lock = threading.Lock()


def load_local_model():
    """Load the local embedding model once per process (downloads it on first use if it is not cached)."""
    global _local_model
    if _local_model is None:
        with _local_lock:
            if _local_model is None:
                from fastembed import TextEmbedding
                started = time.time()
                _local_model = TextEmbedding(LOCAL_EMBEDDING_MODEL, cache_dir=LOCAL_MODEL_DIR)
                logger.info("Loaded local embedding model %s in %.1f s", LOCAL_EMBEDDING_MODEL, time.time() - started)
    return _local_model


def local_embed(texts, task_type):
    """Embed a list of strings on the CPU. task_type: 'retrieval_document' or 'retrieval_query'."""
    model = load_local_model()
    if task_type == "retrieval_query" and LOCAL_EMBEDDING_MODEL.lower().startswith("baai/bge-") \
            and "-en" in LOCAL_EMBEDDING_MODEL.lower():
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    return np.array(list(model.embed(list(texts), batch_size=32)), dtype=np.float32)


def default_embed(texts, task_type):
    """The embedding function chosen by EMBEDDING_PROVIDER (looked up per call, so tests can change it)."""
    if EMBEDDING_PROVIDER == "gemini":
        return gemini_embed(texts, task_type)
    if EMBEDDING_PROVIDER == "local":
        return local_embed(texts, task_type)
    raise ValueError(f"unknown EMBEDDING_PROVIDER {EMBEDDING_PROVIDER!r} (use 'local' or 'gemini')")


def embedding_label():
    """Human-readable name of the active embedding setup (used by the evals and their cache)."""
    if EMBEDDING_PROVIDER == "gemini":
        return f"{EMBEDDING_MODEL} ({EMBEDDING_DIMENSIONS} dims)"
    return f"local {LOCAL_EMBEDDING_MODEL}"


def warm_up_embeddings():
    """Load the local model ahead of the first call so the first question in a call is not slow. No-op for Gemini."""
    if EMBEDDING_PROVIDER == "local":
        local_embed(["warm up"], "retrieval_query")


def _hard_wrap(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def _split_long(paragraph, size):
    """Split an over-long paragraph on sentence boundaries (including the Hindi danda)."""
    pieces, cur = [], ""
    for sentence in re.split(r"(?<=[.!?।])\s+", paragraph):
        if len(sentence) > size:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(_hard_wrap(sentence, size))
        elif cur and len(cur) + len(sentence) + 1 > size:
            pieces.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    if cur:
        pieces.append(cur)
    return pieces


CHUNK_SIZE = 400      # characters; 1200 scored far worse in the offline eval (see evals/results)
CHUNK_OVERLAP = 50


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into ~size-character chunks on paragraph boundaries, with a small overlap."""
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not text:
        return []
    chunks, cur = [], ""
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        for piece in ([paragraph] if len(paragraph) <= size else _split_long(paragraph, size)):
            if cur and len(cur) + len(piece) + 2 > size:
                chunks.append(cur)
                tail = cur[-overlap:] if overlap else ""
                tail = tail[tail.find(" ") + 1:] if " " in tail else ""
                cur = f"{tail}\n\n{piece}" if tail else piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$", re.MULTILINE)


def split_sections(text):
    """[(heading path, body)] for a text with Markdown headings, e.g. (["Clinic FAQ", "Opening hours"], "...").
    Text without headings is one section with an empty path."""
    sections, path, start = [], [], 0
    for match in _HEADING.finditer(text or ""):
        body = text[start:match.start()].strip()
        if body:
            sections.append(([title for _, title in path], body))
        level = len(match.group(1))
        path = [(l, t) for l, t in path if l < level] + [(level, match.group(2).strip())]
        start = match.end()
    body = (text or "")[start:].strip()
    if body:
        sections.append(([title for _, title in path], body))
    return sections


def contextual_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Chunks that never run across a heading and start with the headings they sit under ("FAQ > Opening hours").

    A bare passage such as "a consultation costs 2,177 rupees" says nothing about whose price it is; the heading
    tells both the search and the voice model which document and section it came from.
    """
    pieces = []
    for path, body in split_sections(text):
        header = " > ".join(path)
        pieces.extend(f"{header}\n{chunk}" if header else chunk for chunk in chunk_text(body, size, overlap))
    return pieces


class KnowledgeBase:
    def __init__(self, store_dir=None, embed_fn=default_embed):
        self.store_dir = store_dir or default_store_dir()
        self.embed_fn = embed_fn
        self._index_path = os.path.join(self.store_dir, "index.json")
        self._emb_path = os.path.join(self.store_dir, "embeddings.npy")
        self._lock = threading.Lock()
        self._chunks = []
        self._embeddings = np.zeros((0, 1), dtype=np.float32)
        self._loaded_mtime = None
        self._lexical_cache = {}   # (assistant_id) -> BM25, valid for one version of the index file
        self._lexical_mtime = None

    # ---- persistence -------------------------------------------------------------------
    def _reload_if_changed(self):
        """Pick up writes made by another process (the backend adds docs while the agent runs)."""
        try:
            mtime = self._file_version()
        except OSError:
            self._chunks, self._loaded_mtime = [], None
            return
        if mtime == self._loaded_mtime:
            return
        try:
            with open(self._index_path, encoding="utf-8") as f:
                chunks = json.load(f)["chunks"]
            embeddings = np.load(self._emb_path)
        except Exception:
            return  # file mid-write; keep the previous in-memory copy
        if len(chunks) != len(embeddings):
            return
        self._chunks, self._embeddings, self._loaded_mtime = chunks, embeddings, mtime

    def _save(self):
        os.makedirs(self.store_dir, exist_ok=True)
        tmp_emb, tmp_idx = self._emb_path + ".tmp", self._index_path + ".tmp"
        with open(tmp_emb, "wb") as f:
            np.save(f, self._embeddings)
        with open(tmp_idx, "w", encoding="utf-8") as f:
            json.dump({"chunks": self._chunks}, f, ensure_ascii=False)
        os.replace(tmp_emb, self._emb_path)
        os.replace(tmp_idx, self._index_path)  # index last: readers key off its mtime
        self._loaded_mtime = self._file_version()

    def _file_version(self):
        """Identity of the index file's current version. mtime alone is not enough: on filesystems with coarse
        timestamps two quick saves share one mtime. Every save is a rename of a new file, so the inode changes."""
        st = os.stat(self._index_path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    # ---- public API ---------------------------------------------------------------------
    def add_document(self, filename, text, assistant_id=None, doc_id=None, progress=None, max_chunks=None,
                     chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
        """Chunk, embed and store a document. assistant_id=None means every assistant can use it.

        progress(done, total) is called after each embedding batch. The document only becomes
        searchable once every chunk is embedded, so a failure part-way leaves nothing behind.
        """
        pieces = contextual_chunks(text, chunk_size, overlap)
        if not pieces:
            raise ValueError("Document has no text")
        total = len(pieces)
        if max_chunks and total > max_chunks:
            raise ValueError(f"Document is too large ({total:,} chunks; the limit is {max_chunks:,}). "
                             "Split it into smaller files.")
        if progress:
            progress(0, total)
        parts = []
        for i in range(0, total, EMBED_BATCH):
            batch = pieces[i:i + EMBED_BATCH]
            parts.append(self._normalize(self.embed_fn(batch, "retrieval_document")))
            if progress:
                progress(min(i + len(batch), total), total)
        vectors = np.vstack(parts)

        doc_id = doc_id or uuid.uuid4().hex[:12]
        with self._lock:
            self._reload_if_changed()
            if len(self._embeddings) and self._embeddings.shape[1] != vectors.shape[1]:
                raise ValueError("The embedding size changed since earlier documents were added. "
                                 "Delete the existing documents (or the knowledge_store folder) and re-upload.")
            self._chunks.extend(
                {"doc_id": doc_id, "filename": filename, "assistant_id": assistant_id, "text": p}
                for p in pieces
            )
            self._embeddings = (
                vectors if len(self._embeddings) == 0 else np.vstack([self._embeddings, vectors])
            )
            self._save()
        return doc_id, total

    def list_documents(self):
        with self._lock:
            self._reload_if_changed()
            docs = {}
            for c in self._chunks:
                d = docs.setdefault(c["doc_id"], {
                    "doc_id": c["doc_id"], "filename": c["filename"],
                    "assistant_id": c["assistant_id"], "chunks": 0,
                })
                d["chunks"] += 1
            return list(docs.values())

    def delete_document(self, doc_id):
        with self._lock:
            self._reload_if_changed()
            keep = [i for i, c in enumerate(self._chunks) if c["doc_id"] != doc_id]
            if len(keep) == len(self._chunks):
                return False
            self._chunks = [self._chunks[i] for i in keep]
            self._embeddings = self._embeddings[keep] if keep else np.zeros((0, 1), dtype=np.float32)
            self._save()
            return True

    def all_chunks(self, assistant_id=None):
        """Every chunk visible to this assistant (used by the evals for keyword search)."""
        with self._lock:
            self._reload_if_changed()
            return [dict(c) for c in self._chunks if c["assistant_id"] in (None, assistant_id)]

    def has_documents(self, assistant_id=None):
        with self._lock:
            self._reload_if_changed()
            return any(c["assistant_id"] in (None, assistant_id) for c in self._chunks)

    def _lexical_index(self, assistant_id, chunks):
        """BM25 over the chunks this assistant can see; rebuilt only when the index file changes. Call with the lock held."""
        if self._lexical_mtime != self._loaded_mtime:
            self._lexical_cache, self._lexical_mtime = {}, self._loaded_mtime
        if assistant_id not in self._lexical_cache:
            self._lexical_cache[assistant_id] = BM25([c["text"] for c in chunks])
        return self._lexical_cache[assistant_id]

    def warm_up(self, assistant_id=None):
        """Build the keyword index ahead of the first question, so the first lookup in a call is not slower."""
        with self._lock:
            self._reload_if_changed()
            chunks = [c for c in self._chunks if c["assistant_id"] in (None, assistant_id)]
            if chunks:
                self._lexical_index(assistant_id, chunks)

    def search(self, query, assistant_id=None, k=3, mode=None):
        """Top-k chunks visible to this assistant, as dicts with text, filename and score.

        mode 'hybrid' (default, see RAG_SEARCH_MODE) merges vector and keyword rankings; if the embedding call
        fails it falls back to keyword results instead of failing the lookup. mode 'vector' is vector only.
        Identical chunks (repeated boilerplate) are returned once. One document fills at most MAX_PER_DOC places
        while others have matches, so a large file cannot crowd a small one out. score is the fused rank score
        in hybrid mode and the cosine similarity in vector mode.
        """
        mode = (mode or SEARCH_MODE).lower()
        if mode not in ("hybrid", "vector"):
            raise ValueError(f"unknown search mode {mode!r} (use 'hybrid' or 'vector')")
        with self._lock:
            self._reload_if_changed()
            visible = [i for i, c in enumerate(self._chunks) if c["assistant_id"] in (None, assistant_id)]
            if not visible:
                return []
            chunks = [self._chunks[i] for i in visible]
            matrix = self._embeddings[visible]
            lexical = self._lexical_index(assistant_id, chunks) if mode == "hybrid" else None

        depth = max(SEARCH_DEPTH, k)
        rankings, cosine = [], None
        if lexical is not None:
            rankings.append([i for i, _ in lexical.top(query, depth)])
        try:
            q = self._normalize(self.embed_fn([query], "retrieval_query"))[0]
            if matrix.shape[1] != q.shape[0]:
                raise ValueError(f"Stored vectors have {matrix.shape[1]} dimensions but the current embedding model "
                                 f"gives {q.shape[0]}; the embedding model changed. Delete knowledge_store/ and "
                                 "re-upload the documents.")
            cosine = matrix @ q
            rankings.append([int(i) for i in np.argsort(-cosine)[:depth]])
        except Exception:
            if lexical is None:
                raise
            logger.warning("Embedding failed during search; using keyword results only", exc_info=True)

        fused = {}  # chunk text -> [rrf score, chunk index]; each text counts once per ranking
        for ranking in rankings:
            seen = set()
            for rank, i in enumerate(ranking, 1):
                text = chunks[i]["text"]
                if text in seen:
                    continue
                seen.add(text)
                entry = fused.setdefault(text, [0.0, i])
                entry[0] += 1.0 / (RRF_K + rank)
        best, spill, used = [], [], {}
        for entry in sorted(fused.values(), key=lambda e: -e[0]):
            doc = chunks[entry[1]]["doc_id"]
            if used.get(doc, 0) < MAX_PER_DOC:
                used[doc] = used.get(doc, 0) + 1
                best.append(entry)
                if len(best) == k:
                    break
            else:
                spill.append(entry)
        best = sorted(best + spill[:k - len(best)], key=lambda e: -e[0])  # fill up if there were too few documents
        return [{"text": chunks[i]["text"], "filename": chunks[i]["filename"],
                 "score": float(cosine[i]) if mode == "vector" else float(score)} for score, i in best]

    @staticmethod
    def _normalize(vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


def extract_text(filename, data: bytes) -> str:
    """Get plain text out of an uploaded .pdf / .txt / .md file."""
    if filename.lower().endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")
