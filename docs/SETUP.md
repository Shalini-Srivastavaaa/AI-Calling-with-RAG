# Setup

## Requirements

- Docker with Compose (tested with Docker Desktop on Apple Silicon)
- A LiveKit Cloud project
- A Google AI Studio API key
- For phone calls: a SIP provider account with a phone number (Vobiz tested)
- Optional: an OpenAI API key for structured summaries and the Ragas judge

## Run with Docker

```bash
cp .env.example .env
```

Fill in `.env`, then:

```bash
docker compose up --build
```

| Service | Purpose | Address |
|---|---|---|
| `frontend` | Dashboard | <http://localhost:3000> |
| `backend` | API | <http://localhost:8000> (`/docs` for interactive documentation) |
| `agent` | Voice agent worker; connects outward to LiveKit | no port |

Data is kept in `./data`, `./recordings` and `./knowledge_store`. `docker compose down` keeps these folders.

Code is built into the images. After changing code, run:

```bash
docker compose up -d --build
```

To add the sample document:

```bash
docker compose exec -w /app backend python -m rag.ingest sample_docs/clinic_faq.md
```

### Checking retrieval

To index the sample document into a temporary store and print the best passage and search time for a few questions:

```bash
docker compose run --rm --no-deps -v "$PWD/scripts:/app/scripts:ro" -w /app backend python scripts/check_embeddings.py
```

To generate a fictional 5 MB handbook containing a few unusual facts, saved as `sample_docs/large_test_doc.txt`:

```bash
docker compose run --rm --no-deps -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/evals:/app/evals:ro" -v "$PWD/sample_docs:/app/sample_docs" -w /app backend python scripts/make_large_test_doc.py --size-mb 5
```

Upload that file on the Knowledge Base page, then ask the agent the questions the script prints.

## Environment variables

Never commit `.env`.

### Required

| Variable | Description |
|---|---|
| `LIVEKIT_URL` | LiveKit project URL, `wss://your-project.livekit.cloud` |
| `LIVEKIT_API_KEY` | LiveKit API key |
| `LIVEKIT_API_SECRET` | LiveKit API secret |
| `GOOGLE_API_KEY` | Voice model and fallback summaries |

### Telephony

| Variable | Description |
|---|---|
| `VOBIZ_TRUNK_ID` | LiveKit outbound SIP trunk ID for Vobiz (default provider) |
| `TWILIO_TRUNK_ID`, `PULSE_TRUNK_ID`, `EXOTEL_TRUNK_ID` | Trunk IDs for other providers, if used |
| `INBOUND_ALLOWED_IPS` | Optional list of addresses allowed to send inbound calls |

### Optional

| Variable | Default | Description |
|---|---|---|
| `GEMINI_LIVE_MODEL` | `gemini-3.8-live` | Voice model |
| `OPENAI_API_KEY` | empty | Enables structured summaries |
| `OPENAI_SUMMARY_MODEL` | `gpt-4o-mini` | Summary model |
| `SUMMARY_PROVIDER` | `auto` | `auto`, `openai` or `gemini` |
| `GEMINI_TEXT_MODELS` | built-in list | Text models tried in order |
| `EMBEDDING_PROVIDER` | `local` | `local` or `gemini` |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | | Gemini embeddings only |
| `RAG_SEARCH_MODE` | `hybrid` | `hybrid` or `vector` |
| `KNOWLEDGE_DIR` | `knowledge_store` | Index folder |
| `RECORDINGS_DIR` | `./recordings` | Recording folder |
| `MAX_UPLOAD_MB` | `50` | Upload size limit (nginx allows up to 60 MB) |
| `MAX_CHUNKS_PER_DOC` | `60000` | Chunk limit per document |
| `DATABASE_URL` | SQLite file | MySQL connection string, if wanted (needs `mysql-connector-python`) |
| `BACKEND_URL` | `http://localhost:8000` | Where the agent reports calls; set automatically in Docker |
| `CORS_ORIGINS` | local dashboard | Allowed browser origins |
| `ALLOW_PUBLIC_API` | `0` | Set to `1` only to expose the whole API through a tunnel |

With OpenAI summaries enabled, call transcripts are sent to OpenAI. Free tiers of model providers may use submitted data to improve their products; do not send sensitive information through them.

## SIP provider: Vobiz and LiveKit

All values below are placeholders.

1. **Vobiz console:** obtain a phone number and create an outbound SIP trunk with username and password authentication. Note the trunk's domain, `<your-trunk-id>.sip.vobiz.ai`.
2. **LiveKit Cloud, Telephony, outbound trunk:**
   - Address: `<your-trunk-id>.sip.vobiz.ai`
   - Numbers: `+91XXXXXXXXXX` (the number on the Vobiz account)
   - Authentication: the same username and password
3. Copy the LiveKit trunk ID into `.env` as `VOBIZ_TRUNK_ID=ST_xxxxxxxxxxxx`.
4. Restart the services: `docker compose up -d --build --force-recreate`.
5. In the dashboard, choose an outbound assistant, enter a destination number and dispatch. Leave the caller ID empty to use the trunk's number.

Indian numbers may be entered with or without `+91`; other numbers need `+` and a country code.

## Webhook (needed for inbound calls)

LiveKit sends call events to `/webhook`. Expose the backend with a tunnel (for example `ngrok http 8000`) and set `https://<your-tunnel-domain>/webhook` as the webhook URL in the LiveKit project. Other API routes are refused through the tunnel.

## Run without Docker

Docker is the tested path. For development, with Python 3.11 and Node 20, run each command in its own terminal from the repository root:

```bash
pip install -r backend/requirements.txt
```

```bash
cd backend && uvicorn main:app --reload --port 8000
```

```bash
python agent/agent/agent.py dev
```

```bash
cd frontend/call-dashboard && npm install && npm start
```

## Troubleshooting

| Symptom | Likely cause and remedy |
|---|---|
| Dialling fails with `403 Forbidden` | The caller number or credentials do not match the provider account. Compare the provider's number and trunk settings with the LiveKit outbound trunk |
| `No SIP trunk configured` | Set the provider's `*_TRUNK_ID` and recreate the services |
| Log says the voice model session closed and the call is not placed | Check `GOOGLE_API_KEY`, the model name and quota |
| Voice model returns HTTP 404 | Keep the pinned `google-genai` version; the agent sets the API version explicitly |
| A call ends unexpectedly | Download the call's packet capture from LiveKit Cloud and check which side sent the SIP `BYE` and its `Reason` header |
| Summary stays interrupted or failed | Call `POST /api/calls/{id}/summarize` |
| Search fails after changing the embedding model | Delete `knowledge_store/` and upload the documents again |
| Inbound calls do not appear | Check the webhook URL and tunnel |
| Agent changes have no effect | Rebuild with `docker compose up -d --build` |

Follow a call with:

```bash
docker compose logs -f agent
```
