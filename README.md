# AI Calling with RAG

A voice agent that makes phone calls over SIP and answers questions from uploaded documents, using hybrid retrieval while the caller is on the line.

**Call recording:** _link to be added_

## Features

- Outbound phone calls through a SIP trunk (Vobiz tested; Twilio, Pulse and Exotel selectable). Inbound routing is implemented but has not been tested on a live line.
- Speech-to-speech conversation with Gemini Live, with configurable greeting, voice, language, accent and silence handling.
- Retrieval-augmented answers from PDF, TXT and Markdown documents: BM25 plus local embeddings, merged with reciprocal rank fusion.
- Background document indexing with progress reporting; new documents are searchable without a restart.
- After each call: transcript, summary (structured when an OpenAI key is set), duration and a recording of the caller's audio.
- React dashboard for assistants, documents, call history and basic analytics.
- Evaluation harness for retrieval, live model answers and Ragas, plus search and voice replay benchmarks.
- One-command setup with Docker Compose.

## Architecture

```mermaid
flowchart LR
    Browser --> Dashboard["Dashboard<br/>React + nginx"]
    Dashboard --> API["Backend<br/>FastAPI"]
    API --> DB[("SQLite")]
    API -->|index documents| Store[("Knowledge store")]
    API -->|summaries| LLM["OpenAI or Gemini"]
    API -->|create room, dispatch agent| LiveKit["LiveKit Cloud"]
    Phone <--> Provider["SIP provider"]
    Provider <-->|SIP| LiveKit
    LiveKit <-->|audio| Agent["Agent worker"]
    Agent <--> Gemini["Gemini Live"]
    Agent -->|search| Store
    Agent --> Recordings[("Recordings")]
    Agent -->|call report| API
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

| Measure | Result | Caveats |
|---|---|---|
| Voice response on a real phone call, with live retrieval | about 2–3 s heard (2.07–2.91 s, median 2.69 s) | One six-question call, one phone and network; timed by hand from a recording; before the latest retrieval changes |
| Same call, logged by the agent | 1.39–2.28 s, median 1.84 s | Excludes the phone network |
| Document search, 14,956 chunks (5 MB) | median about 40 ms (p95 67 ms) | Search only, inside Docker on an Apple M5 |
| Retrieval Hit@3 after chunk-size tuning | 70% → 89% (1,200 → 400 characters) | 27 questions; measured with the earlier chunker, before section headings were added |
| Key-fact accuracy of the voice model, FAQ only | 34 of 34 | Typed questions, single run; includes questions used for tuning |
| Key-fact accuracy with 1 MB of distractor content | 36 of 39 | As above |
| Unanswerable questions declined | 8 of 8 in each setup | Typed questions, single run |
| Ragas faithfulness | 0.97–0.98 | gpt-4o-mini judge, single run, ~47 questions; does not measure answer correctness |
| Automated tests | 221 Python and 5 dashboard tests | 7 of the Python tests need the evaluation image |

Methodology and full tables: [docs/EVALUATION.md](docs/EVALUATION.md).

## Tech stack

| Area | Technology |
|---|---|
| Voice model | Gemini Live (`gemini-3.8-live`) |
| Realtime and telephony | LiveKit Cloud, LiveKit Agents, SIP |
| Backend | Python 3.11, FastAPI, SQLAlchemy, Pydantic, SQLite (MySQL optional) |
| Retrieval | `BAAI/bge-small-en-v1.5` via fastembed, BM25, reciprocal rank fusion, numpy |
| Summaries | OpenAI Structured Outputs, with Gemini as fallback |
| Frontend | React 18, React Router, react-table, Chart.js |
| Deployment | Docker Compose, nginx |

## Quick start

Requirements: Docker, a LiveKit Cloud project, a Google AI Studio API key and, for phone calls, a SIP trunk.

```bash
cp .env.example .env
```

Fill in the values in `.env` (see [docs/SETUP.md](docs/SETUP.md)), then start the services:

```bash
docker compose up --build
```

- Dashboard: <http://localhost:3000>
- API documentation: <http://localhost:8000/docs>

## Known limitations

- Single user, no authentication or rate limiting. Do not expose the service to the internet as it is.
- Only the caller's side of a call is recorded.
- The default embedding model is English only.
- Inbound calls, several simultaneous calls and non-Apple-Silicon Docker hosts are untested.
- With many similar documents, retrieval can miss the right passage; the agent then declines or asks for clarification.
- Search compares each query with every chunk, so it slows as the corpus grows.
- The silence hang-up relies partly on speech events from the voice model, which can arrive late.
- The agent answers questions only; it performs no actions such as bookings.
- Call recording and processing may require the other party's consent. Check the rules that apply before calling anyone.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Setup](docs/SETUP.md)
- [Evaluation](docs/EVALUATION.md)

## License

[MIT](LICENSE)
