# Architecture

## Components

| Component | Location | Responsibility |
|---|---|---|
| Dashboard | `frontend/call-dashboard/` | Static React app served by nginx, which forwards `/api` and `/dispatch` to the backend |
| Backend | `backend/` | REST API, call dispatch, LiveKit webhook, document indexing, call history, summaries |
| Agent worker | `agent/agent/agent.py` | Joins a LiveKit room, runs the voice conversation, searches documents, records the caller, reports the call |
| Retrieval library | `rag/` | Chunking, embeddings, storage, hybrid search, shared prompt rules, latency helpers |
| Evaluation | `evals/`, `scripts/` | Retrieval, live-model and Ragas evaluation; benchmarks |

External services: LiveKit Cloud (media and SIP), a SIP provider (phone network), Google Gemini (voice model, fallback summaries) and, optionally, OpenAI (summaries and the Ragas judge).

The backend and the agent run as separate processes from the same image. They share two folders: the knowledge store (written by the backend, read by the agent) and recordings (written by the agent, served by the backend).

## Call flow

### Outbound

1. The dashboard sends `POST /dispatch` with an assistant, a phone number and a provider.
2. The backend normalises the number, creates a call record and a LiveKit room, and dispatches the agent with the assistant's settings as metadata.
3. The agent builds the system prompt, adds a search tool if the assistant has documents, and starts the voice session.
4. If the voice session closes within one second, the agent does not dial.
5. The agent asks LiveKit to dial through the SIP trunk and waits for an answer, then greets the callee.
6. For factual questions the model calls `search_knowledge_base` and answers from the returned passages.
7. After a period of silence the agent asks whether the caller is still there; if silence continues, it ends the call.
8. The agent sends the transcript, duration, recording name and per-turn timings to `POST /api/call_complete`.
9. The backend stores the call and writes a summary in the background.

### Inbound

`POST /api/assign_inbound` creates or updates a LiveKit inbound trunk and a dispatch rule that places each call in a new room with the agent. Call records for inbound calls are created from the LiveKit webhook, so the webhook must be reachable. This path has not been tested on a live line.

## Voice agent

- **Model:** `gemini-3.8-live`, temperature 0, audio output, with the search tool declared as blocking. The API version is set explicitly.
- **Prompt:** language and accent rules, the assistant's role prompt, conversation flow and, when documents exist, the rules in `rag/prompts.py`. Document contents are never placed in the prompt.
- **Silence detection:** based on the caller's audio. A frame counts as speech above an RMS threshold, and only after 100 ms of sound (dips up to 60 ms allowed), so clicks are ignored. The model's own speech events are not relied on for the re-prompt because they can arrive late.
- **Recording:** the caller's track only, as 16 kHz mono WAV.
- **Timing:** each turn records the time from the caller going quiet to the agent starting to speak, measured at the agent. It does not include the phone network.

## Retrieval design

### Indexing

1. Text is extracted from PDF, TXT or Markdown. Scanned PDFs without a text layer are not supported.
2. The text is split into sections at Markdown headings, then into chunks of about 400 characters with 50 characters of overlap, respecting paragraphs and sentences. A chunk never crosses a heading and begins with its heading path, for example `FAQ > Opening hours`.
3. Chunks are embedded locally with `BAAI/bge-small-en-v1.5` (384 dimensions) and normalised.
4. Text and metadata are saved to `index.json`, vectors to `embeddings.npy`. Files are written to temporary names and renamed, so readers never see a partial index. A document becomes searchable only when it is fully indexed.

Documents indexed by an earlier version keep their earlier chunks until they are uploaded again.

### Search

1. Only chunks visible to the assistant (shared or its own) are considered.
2. A BM25 ranking (k1 = 1.5, b = 0.75) and a cosine-similarity ranking are computed.
3. The top 50 of each are merged with reciprocal rank fusion: each chunk scores the sum of `1 / (60 + rank)`.
4. Identical chunk texts count once.
5. Five passages are returned, with at most three from one document while other documents have matches. Each is labelled with its source file.

If the query cannot be embedded, keyword results are used alone. The keyword index is built in the background when a call starts.

### Answering rules

The agent is instructed to search before answering, answer only from the passages, say when information is missing, treat unmentioned facts as unknown, keep answers short, avoid generalising from a passage about one particular case, and ask for clarification when particular cases differ and nothing answers generally.

## Summaries

With `OPENAI_API_KEY` set, the transcript is sent to OpenAI and returned as validated fields: summary, caller intent, topics, sentiment, outcome, action items, unanswered questions and whether follow-up is needed. Otherwise, or if that fails, Gemini writes a plain-text summary. Interrupted summaries are marked at start-up and can be regenerated with `POST /api/calls/{id}/summarize`.

## Data

- `assistants`: type, prompts, greeting, voice, language and silence settings.
- `calls`: number, times, duration, answered flag, transcript, summary, language, room, recording file name, timings and structured analysis.
- Knowledge chunks are stored as files, not in the database.

There is no migration tool. At start-up, missing nullable columns are added; other schema differences stop the application with an explanation.

## Security measures

- LiveKit webhook signatures are verified.
- Requests arriving through a public tunnel are refused except `/webhook` (`ALLOW_PUBLIC_API=1` disables this).
- Recording paths are reduced to a file name.
- CORS is limited to the local dashboard by default.
- A repeated report for the same call is ignored.

There is no user authentication.

## Design decisions and trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Speech-to-speech model (Gemini Live) instead of separate speech-to-text, language model and text-to-speech | Less code and fewer network hops; natural turn taking | Less control over turn detection, transcripts and timing; each search adds a model step |
| LiveKit for media and SIP | Handles transport, rooms, dispatch and the phone bridge | Depends on a hosted service and its SDK versions |
| Local embedding model instead of an embedding API | No quota, no per-query network call, low latency | English only; the model is built into the image and uses local CPU |
| File-based index (JSON and numpy) instead of a hosted vector database | No extra service; exact search is fast at thousands of chunks | Linear search; the file is rewritten on each change; one writing process at a time |
| Hybrid search | Handles exact terms and paraphrases; keeps working if embedding fails | More code than vector search alone, and not the best method at every chunk size (see [EVALUATION.md](EVALUATION.md)) |
| Per-document result limit | A large document cannot crowd out a small one | Can include a weaker passage in place of a stronger one |
| Agent records audio itself | Recordings stay on local disk | Caller side only; backend and agent must share storage |
| SQLite by default | No database server | Single writer; set `DATABASE_URL` for MySQL |
