# Search latency benchmark

Each section below is one run of `scripts/bench_latency.py`. Every number was measured on the machine described in that section; nothing is estimated. Runs differ in how callers behave: the stress test asks the next question immediately, the realistic run pauses between questions like a person.

## Run: stress test (no pause between questions)

_Generated 2026-11-22T17:50:15 by `scripts/bench_latency.py`. Every number below was measured on the machine described here; nothing is estimated._

### Machine

| | |
|---|---|
| CPU | Apple M5 |
| Cores | 10 logical, 10 physical |
| RAM | 16.0 GB |
| OS | macOS-27.2.1-arm64-arm-64bit |
| Python | 3.11.18 |
| onnxruntime | 1.32.0 (providers: ['CoreMLExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']) |
| fastembed / numpy | 0.9.1 / 2.4.6 |
| Embedding | local BAAI/bge-small-en-v1.5 |
| Search mode | hybrid |
| Load average at start | [2.17, 2.03, 1.9] |
| OMP_NUM_THREADS | not set |
| Inside a container | no |

### Model load

| | ms |
|---|---|
| First load in this process (files already on disk) | 345 |
| Fresh reload from disk | 30 |
| Model files actually loaded | Qdrant/bge-small-en-v1.5-onnx-Q (model_optimized.onnx) |
| ONNX providers the session really uses | ['CPUExecutionProvider'] |
| First query after loading (ONNX warm-up) | 3 |

The agent loads the model once per worker process (`prewarm`), before it takes calls, so this is not paid during a call.

### Corpus 1.0 MB (1,211 chunks)

300 queries (after 20 warm-up) drawn from 32 distinct English questions (`evals/data/clinic_golden.jsonl` plus the synthetic handbook's questions), reshuffled each round. Indexing took 34.07 s (35.5 chunks/s); opening the index from disk and building the keyword index took 41.5 ms (done in the background when a call starts).

#### Per step (milliseconds)

| Step | p50 | p95 | p99 | max | mean |
|---|---|---|---|---|---|
| Query embedding | 3.1 | 4.1 | 4.5 | 4.5 | 3.2 |
| Keyword search (BM25) | 0.5 | 1.0 | 1.4 | 1.5 | 0.5 |
| Vector search (matrix + ranking) | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| Full KnowledgeBase.search (hybrid) | 3.8 | 5.4 | 5.9 | 6.2 | 3.9 |

#### Simultaneous calls (50 searches per call, 0 ms pause between questions)

| Calls | Queries | Throughput (queries/s) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|---|
| 1 | 50 | 196.8 | 5.1 | 6.0 | 6.4 | 6.8 |
| 5 | 250 | 548.6 | 8.9 | 11.0 | 12.3 | 13.4 |
| 10 | 500 | 502.4 | 18.3 | 34.0 | 44.3 | 59.5 |
| 20 | 1000 | 482.1 | 38.7 | 65.2 | 78.5 | 109.5 |

Each simulated call asks its next question the moment the previous answer returns, which is far busier than a real caller, so treat this as a stress test. Searches run through `asyncio.to_thread`, as in the agent, so at most 14 run at the same time and the rest wait in the executor's queue (that wait is included in the latency).

### What this does not measure

- Telephony and network between the caller and LiveKit.
- The Gemini realtime model (speech understanding, deciding to call the tool, speaking).
- The round trip of the tool call through the model. The agent records per-turn timings on live calls instead (see docs/EVALUATION.md).
- Other load on this machine (see the load average above), and the first call after a cold start of the agent process.

## Run: large documents (5 MB, 400-character chunks)

_Generated 2026-11-27T12:13:56 by `scripts/bench_latency.py`. Every number below was measured on the machine described here; nothing is estimated._

### Machine

| | |
|---|---|
| CPU | unknown |
| Cores | 10 logical, unknown physical |
| RAM | 7.7 GB |
| OS | Linux-7.0.14-linuxkit-aarch64-with-glibc2.41 |
| Python | 3.11.18 |
| onnxruntime | 1.32.0 (providers: ['AzureExecutionProvider', 'CPUExecutionProvider']) |
| fastembed / numpy | 0.9.1 / 2.4.6 |
| Embedding | local BAAI/bge-small-en-v1.5 |
| Search mode | hybrid |
| Load average at start | [0.21, 0.13, 0.11] |
| OMP_NUM_THREADS | not set |
| Inside a container | yes |
| Note | Run inside the agent container on Docker Desktop on an Apple M5 Mac, with 400-character chunks. |

### Model load

| | ms |
|---|---|
| First load in this process (files already on disk) | 231 |
| Fresh reload from disk | 49 |
| Model files actually loaded | Qdrant/bge-small-en-v1.5-onnx-Q (model_optimized.onnx) |
| ONNX providers the session really uses | ['CPUExecutionProvider'] |
| First query after loading (ONNX warm-up) | 4 |

The agent loads the model once per worker process (`prewarm`), before it takes calls, so this is not paid during a call.

### Corpus 5.0 MB (14,956 chunks)

200 queries (after 20 warm-up) drawn from 32 distinct English questions (`evals/data/clinic_golden.jsonl` plus the synthetic handbook's questions), reshuffled each round. Indexing took 172.54 s (86.7 chunks/s); opening the index from disk and building the keyword index took 301.1 ms (done in the background when a call starts).

#### Per step (milliseconds)

| Step | p50 | p95 | p99 | max | mean |
|---|---|---|---|---|---|
| Query embedding | 19.1 | 34.1 | 61.2 | 85.7 | 20.7 |
| Keyword search (BM25) | 20.9 | 35.4 | 51.0 | 69.8 | 18.1 |
| Vector search (matrix + ranking) | 3.7 | 10.5 | 34.7 | 91.2 | 5.2 |
| Full KnowledgeBase.search (hybrid) | 39.4 | 67.4 | 97.2 | 104.2 | 41.5 |

#### Simultaneous calls (20 searches per call, 3000 ms pause between questions)

| Calls | Queries | Throughput (queries/s) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|---|
| 1 | 20 | 0.3 | 41.5 | 57.4 | 59.1 | 59.5 |
| 5 | 100 | 1.6 | 41.8 | 67.3 | 85.6 | 108.2 |

Each simulated call starts at a random moment within the first 3000 ms and then pauses a random 0.5x-1.5x 3000 ms (average 3000 ms) between questions, so callers do not search in lock-step. Queries per second therefore track how many callers there are, not how fast the machine is. Searches run through `asyncio.to_thread`, as in the agent, so at most 14 run at the same time and the rest wait in the executor's queue (that wait is included in the latency).

### What this does not measure

- Telephony and network between the caller and LiveKit.
- The Gemini realtime model (speech understanding, deciding to call the tool, speaking).
- The round trip of the tool call through the model. The agent records per-turn timings on live calls instead (see docs/EVALUATION.md).
- Other load on this machine (see the load average above), and the first call after a cold start of the agent process.

## Run: realistic (3 s think time)

_Generated 2026-11-24T12:35:50 by `scripts/bench_latency.py`. Every number below was measured on the machine described here; nothing is estimated._

### Machine

| | |
|---|---|
| CPU | unknown |
| Cores | 10 logical, unknown physical |
| RAM | 7.7 GB |
| OS | Linux-7.0.14-linuxkit-aarch64-with-glibc2.41 |
| Python | 3.11.18 |
| onnxruntime | 1.32.0 (providers: ['AzureExecutionProvider', 'CPUExecutionProvider']) |
| fastembed / numpy | 0.9.1 / 2.4.6 |
| Embedding | local BAAI/bge-small-en-v1.5 |
| Search mode | hybrid |
| Load average at start | [4.69, 3.87, 2.06] |
| OMP_NUM_THREADS | not set |
| Inside a container | yes |
| Note | Run inside the agent image (Python 3.11) on Docker Desktop's Linux VM on an Apple M5 Mac: the VM was given 10 CPUs and 7.7 GiB RAM. The backend, agent (4 idle worker processes) and frontend containers were running but idle. |

### Model load

| | ms |
|---|---|
| First load in this process (files already on disk) | 225 |
| Fresh reload from disk | 58 |
| Model files actually loaded | Qdrant/bge-small-en-v1.5-onnx-Q (model_optimized.onnx) |
| ONNX providers the session really uses | ['CPUExecutionProvider'] |
| First query after loading (ONNX warm-up) | 4 |

The agent loads the model once per worker process (`prewarm`), before it takes calls, so this is not paid during a call.

### Corpus 1.0 MB (1,211 chunks)

300 queries (after 20 warm-up) drawn from 32 distinct English questions (`evals/data/clinic_golden.jsonl` plus the synthetic handbook's questions), reshuffled each round. Indexing took 33.95 s (35.7 chunks/s); opening the index from disk and building the keyword index took 59.0 ms (done in the background when a call starts).

#### Per step (milliseconds)

| Step | p50 | p95 | p99 | max | mean |
|---|---|---|---|---|---|
| Query embedding | 17.2 | 29.0 | 35.9 | 89.6 | 17.8 |
| Keyword search (BM25) | 1.1 | 5.1 | 6.0 | 9.8 | 1.9 |
| Vector search (matrix + ranking) | 4.3 | 6.0 | 9.1 | 11.6 | 4.2 |
| Full KnowledgeBase.search (hybrid) | 24.1 | 37.1 | 47.3 | 60.1 | 24.8 |

#### Simultaneous calls (50 searches per call, 3000 ms pause between questions)

| Calls | Queries | Throughput (queries/s) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|---|
| 1 | 50 | 0.3 | 23.7 | 32.0 | 39.0 | 42.8 |
| 20 | 1000 | 6.2 | 21.7 | 41.4 | 55.5 | 94.9 |
| 50 | 2500 | 15.3 | 24.2 | 46.9 | 59.9 | 113.2 |

Each simulated call starts at a random moment within the first 3000 ms and then pauses a random 0.5x-1.5x 3000 ms (average 3000 ms) between questions, so callers do not search in lock-step. Queries per second therefore track how many callers there are, not how fast the machine is. Searches run through `asyncio.to_thread`, as in the agent, so at most 14 run at the same time and the rest wait in the executor's queue (that wait is included in the latency).

### What this does not measure

- Telephony and network between the caller and LiveKit.
- The Gemini realtime model (speech understanding, deciding to call the tool, speaking).
- The round trip of the tool call through the model. The agent records per-turn timings on live calls instead (see docs/EVALUATION.md).
- Other load on this machine (see the load average above), and the first call after a cold start of the agent process.

