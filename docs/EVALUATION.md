# Evaluation

Unit tests check that the code behaves as written. The evaluations below measure retrieval quality, the answers of the voice model and search speed.

All figures come from single runs. Result files referenced here are in [`evals/results/`](../evals/results/).

## Datasets

| Set | File | Contents |
|---|---|---|
| Golden | `evals/data/clinic_golden.jsonl` plus `evals/synthetic.py` | 32 English questions: 22 answerable from the sample FAQ, 5 about facts hidden in a synthetic handbook, 5 unanswerable. **Used for tuning.** The file also holds non-English questions that are excluded by default |
| Held-out | `evals/data/clinic_heldout.jsonl` | 15 questions: 12 answerable, 3 unanswerable. **Written before the retrieval fixes, but seen during tuning** |
| Expected facts | `evals/data/live_facts.json` | Facts each golden answer must contain |
| Documents | `sample_docs/clinic_faq.md` | A fictional clinic FAQ |
| Distractors | `evals/synthetic.py` | About 1 MB of generated handbook text with similar departments, prices and times (seed 42 for golden, 7 for held-out runs) |

Results are reported for two setups: **FAQ only** (42 records; the hidden-fact questions need the handbook) and **FAQ plus 1 MB of distractors** (47 records).

## Metrics

| Metric | Meaning | Judge model |
|---|---|---|
| Hit@k | Share of answerable questions whose answering passage is in the top k | no |
| MRR | Mean of 1/rank of that passage | no |
| Key-fact accuracy | The spoken answer's transcript contains the expected facts. **Primary correctness measure** | no |
| Correct refusal | An unanswerable question is declined without invented figures | no |
| False refusal | An answerable question is declined | no |
| Search call rate | The model searched before answering | no |
| Unsupported numbers | A figure in the answer that is not in the retrieved text or the question | no |
| Ragas faithfulness | Share of the answer's claims supported by the retrieved passages | yes |
| Ragas context recall | Share of the reference answer covered by the passages | yes |
| Ragas context precision | Whether useful passages rank above useless ones | yes |

The key-fact and refusal checks are string checks. Unusual wording can be marked wrong, so failures should be read.

## Running the evaluations

Run from the repository root after `cp .env.example .env` and `docker compose build`.

### Retrieval (local, no API key)

```bash
docker compose run --rm --no-deps -v "$PWD/evals:/app/evals" -w /app backend python -m evals.run
```

Options: `--chunk-sizes 200,400,1200`, `--heldout --seed 7`, `--out <file>`. Without `--out`, `evals/results/latest.json` is overwritten.

### Live voice model (uses the Google API quota)

Typed questions are sent to the voice model with the agent's own prompt and search tool, and the transcript of each spoken answer is checked.

```bash
docker compose run --rm --no-deps -v "$PWD/evals:/app/evals" -w /app agent python -m evals.live_eval --corpus-mb 0,1 --label my-run
```

Add `--heldout --seed 7` for the held-out set. Give a new `--label` or `--out` to avoid replacing saved runs. Results: `evals/results/live.json` and `LIVE.md`.

### Ragas

Ragas runs in a separate image so that it is not part of the application.

```bash
docker build -f backend/Dockerfile -t ai-voice-calling-backend .
```

```bash
docker build -f evals/Dockerfile -t ai-voice-calling-evals .
```

Estimate calls, tokens and cost without sending anything:

```bash
docker run --rm --network none -v "$PWD/evals:/app/evals" -w /app ai-voice-calling-evals python -m evals.ragas_live --estimate
```

Run it (paid; a spending cap of 2 US dollars applies):

```bash
docker run --rm --env-file .env -v "$PWD/evals:/app/evals" -w /app ai-voice-calling-evals python -m evals.ragas_live --full --approve-spend --out-dir evals/results/my-run
```

### Search benchmark

```bash
docker compose run --rm --no-deps -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/evals:/app/evals" agent python scripts/bench_latency.py --corpus-mb 5 --think-ms 3000 --out-dir /tmp/bench
```

### Voice replay

`scripts/bench_voice.py` plays the caller side of a recording into the voice model and times the answers. It needs a recording made by the agent; none is published.

## Results

### Chunk size

Offline retrieval on the golden set (27 answerable questions) with 1 MB of distractors. File: `ablation-chunks.json`.

| Chunk size | Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| 200 | vector | 89% | 93% | 93% | 0.91 |
| 200 | BM25 | 67% | 67% | 74% | 0.68 |
| 200 | hybrid | 70% | 81% | 85% | 0.77 |
| 400 | vector | 85% | 85% | 85% | 0.85 |
| 400 | BM25 | 81% | 89% | 93% | 0.86 |
| 400 | hybrid | 85% | 89% | 93% | 0.88 |
| 1200 | vector | 44% | 48% | 52% | 0.46 |
| 1200 | BM25 | 74% | 89% | 89% | 0.81 |
| 1200 | hybrid | 56% | 70% | 81% | 0.64 |

Reducing chunks from 1,200 to 400 characters raised hybrid Hit@3 from 70% to 89%. At 400, hybrid ties BM25 on Hit@3 and Hit@5. Vector search at 200 scored higher on Hit@1, Hit@3 and MRR; this has not been explored further. This comparison was made **before** section headings were added to chunks and before the distractor handbook's title changed, so it does not reproduce exactly with the current code.

### Retrieval before and after section-aware chunking

Hybrid search with 1 MB of distractors. The agent previously received three passages and now receives five. Files: `retrieval-*-before.json`, `retrieval-*-after.json`.

| Set | Version | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| Golden (27) | before | 85% | 93% | 93% | 0.88 |
| Golden (27) | after | 89% | 89% | 100% | 0.91 |
| Held-out (12) | before | 50% | 67% | 75% | 0.60 |
| Held-out (12) | after | 67% | 67% | 92% | 0.72 |

Hit@3 fell on the golden set while Hit@5, which matches what the agent now receives, rose. The five-passage, three-per-document setting was chosen after comparing options on both sets. The per-document limit benefits from this test's shape: one small authoritative file next to one large file.

### Live voice model: answer correctness

Files: `live.json`, `LIVE.md`, `ragas-full.json` (records of the current version).

| Setup | All answerable | Golden (tuned on) | Held-out (seen during tuning) | Unanswerable declined |
|---|---|---|---|---|
| FAQ only | 34 of 34 | 22 of 22 | 12 of 12 | 8 of 8 |
| FAQ plus 1 MB | 36 of 39 | 26 of 27 | 10 of 12 | 8 of 8 |

Before the retrieval and prompt changes, the 1 MB setup scored 23 of 27 (golden) and 9 of 12 (held-out). An intermediate version scored 11 of 12 on held-out questions, which shows run-to-run variation: the model writes its own search query. On the FAQ, one early automated failure was a correct answer worded differently; the rule was widened and the saved answers re-scored.

### Ragas

Judge: `gpt-4o-mini` at temperature 0, single run over 89 saved records. **None of these three metrics measures whether an answer is correct**; they complement key-fact accuracy. Files: `ragas-full.json`, `ragas-audit.json`, `ragas-spend.json`.

| Metric | Setup | All | Golden (tuned on) | Held-out (seen during tuning) |
|---|---|---|---|---|
| Faithfulness | FAQ only | 0.98 (n=34) | 0.98 (n=22) | 0.96 (n=12) |
| Faithfulness | FAQ plus 1 MB | 0.97 (n=37) | 0.98 (n=27) | 0.95 (n=10) |
| Context recall | FAQ only | 1.00 (n=34) | 1.00 (n=22) | 1.00 (n=12) |
| Context recall | FAQ plus 1 MB | 0.95 (n=39) | 1.00 (n=27) | 0.83 (n=12) |
| Context precision | FAQ only | 0.94 (n=34) | 0.93 (n=22) | 0.96 (n=12) |
| Context precision | FAQ plus 1 MB | 0.85 (n=39) | 0.91 (n=27) | 0.71 (n=12) |

**Which records are scored**

- Unanswerable questions have no reference answer, so recall and precision do not apply. A correct refusal contains no claim to verify, so it gets no faithfulness score. These records are reported only as refusals.
- Answerable questions that were declined are scored for retrieval, not faithfulness.
- Faithfulness penalises questions and callback offers inside an answer. 19 of 89 answers contain one; one was scored (0.50) and the other 18 are unscored refusals.

**Judge audit**

An audit and review of the judge were carried out, producing the figures below. I checked the saved audit records in this repository, with the earlier verdicts visible.

| Check | Result |
|---|---|
| Random sample, verdicts decided before seeing the judge's: context precision | agreed on 20 of 20 (only 3 were judged useful) |
| Random sample: faithfulness | agreed on 9 of 10 (all 10 were judged supported) |
| Targeted check, not random or blind: "useful" verdicts on look-alike passages | 10 of 19 were wrong |
| Context precision for FAQ plus 1 MB with those 10 corrected, for comparison | 0.88 instead of 0.85 |

The judge over-credits look-alike passages, for example accepting another department's opening hours as useful. Treat context precision under near-duplicate content as a rough signal.

The full run used 580 judge calls (559,086 input and 36,096 output tokens) and cost 0.1055 US dollars; with a three-record trial the total was 0.1089.

### Search speed

| Corpus | p50 | p95 | Conditions | File |
|---|---|---|---|---|
| 5 MB, 14,956 chunks of 400 characters | 39 ms | 67 ms | Paced like a caller, in a container; 5 simultaneous callers 42 ms and 67 ms | `latency-large.json` |
| 1 MB, 1,211 chunks of 1,200 characters | 24 ms | 37 ms | Paced like a caller, in a container, earlier chunk size | `latency-realistic.json` |

`LATENCY.md` is generated from these files and `latency.json`, a back-to-back stress run on the host that measures much faster than paced queries. Machine details are recorded in each file. These benchmarks cover search only and predate the five-passage result limit.

### Voice response on a real phone call

File: `phone-call-latency.json`. One six-question call with `gemini-3.8-live` and live retrieval.

- **At the agent:** logged by the agent, from the caller going quiet to the agent starting to speak. It excludes the phone network.
- **Heard on the phone:** the same gap as experienced by the person called, timed by hand from a recording of the call.

| Question | New search | At the agent | Heard on the phone |
|---|---|---|---|
| Specialist consultation fee | yes | 2.07 s | 2.89 s |
| Cancelling one hour before | no | 1.39 s | 2.07 s |
| Blood test time and fasting | yes | 2.28 s | 2.91 s |
| Special test report | no | 1.53 s | 2.08 s |
| Follow-up visit | no | 1.92 s | 2.79 s |
| Pharmacy (not in the document) | yes | 1.77 s | 2.59 s |
| **Average** | | **1.83 s** | **2.56 s** |
| **Median** | | **1.84 s** | **2.69 s** |

On a phone call, response latency was ~2 s at the agent and about 2.5 s as heard on call.

Responses were heard 0.55 to 0.87 seconds later than the agent logged them. "No" under new search means the model answered from passages retrieved earlier in the call. This is one call on one phone and network, measured before section-aware chunking and the five-passage result limit; treat it as an observation, not a benchmark.

## Limitations of these evaluations

- Small question sets; differences of a few questions are noise.
- Single runs, with no estimate of variation.
- Golden questions were used for tuning; held-out questions were seen during tuning.
- Live and Ragas evaluations use typed questions: speech recognition, accents, interruptions and latency are not covered.
- The judge is a language model, can be wrong, and comes from a different model family than the voice model.
- The documents are fictional and small.

## Tests

```bash
docker compose run --rm --no-deps -v "$PWD/tests:/app/tests:ro" -v "$PWD/evals:/app/evals:ro" -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/frontend:/app/frontend:ro" -v "$PWD/.env.example:/app/.env.example:ro" -w /app backend python -m unittest discover -s tests -p "test_*.py"
```

Seven tests that exercise Ragas are skipped in the application image. After building the evaluation image (see Ragas above), run all tests, with networking off, using:

```bash
docker run --rm --network none -v "$PWD/tests:/app/tests:ro" -v "$PWD/evals:/app/evals:ro" -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/frontend:/app/frontend:ro" -v "$PWD/.env.example:/app/.env.example:ro" -w /app ai-voice-calling-evals python -m unittest discover -s tests -p "test_*.py"
```

```bash
cd frontend/call-dashboard && npm ci && CI=true npm test -- --watchAll=false
```

Tests use stand-ins for LiveKit and the model providers; no keys or phone line are needed.
