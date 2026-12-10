# Northstar RAG Pipeline: Design

Date: 2026-12-10
Status: draft, awaiting approval

## 1. Intent

Northstar support colleagues need an assistant that answers billing, account,
programme, technical and privacy questions **only from approved articles**,
cites them, and says "I don't know" when the articles don't apply.

The project has two audiences:

1. **Bootcamp reviewers**: everything in `project-description.md` (ingestion,
   vector store, threshold, cited generation, injection handling, tests,
   `reports/evaluation_report.md`, submission questions).
2. **Portfolio visitors**: the project should go beyond the reference solution
   and show the hybrid retrieval idea from BioRAG, done better and measured
   honestly, inside a clean web page that runs with one `docker compose up`.

The reference solution in `solution/` already scores 1.000 on every metric.
The value of this project is not higher numbers. It's the hybrid-retrieval
design, a stricter abstain rule, an honest comparison of dense-only, BM25-only
and hybrid retrieval, and a deployable demo.

## 2. Goals, non-goals, anti-goals

**Goals**

- Hybrid retrieval: dense (MiniLM) + sparse BM25, fused with RRF **inside Qdrant**.
- A separate evidence gate decides answer or abstain. It is calibrated on
  `calibration.json` and frozen before `questions.json` is run.
- Cited answers. Citations not in the accepted evidence are rejected.
- Retrieved instructions are treated as data. Injection-like chunks are removed
  and logged.
- A deterministic no-key path (extractive) plus optional live generation via Groq.
- An evaluation report with all required metrics, plus a retrieval ablation:
  dense vs BM25 vs hybrid.
- A minimal web UI: question box, answer, side panel with (A) this query's trace
  and (B) frozen benchmark metrics.
- `docker compose up` starts app + Qdrant, works on Windows (Docker Desktop) and Linux.
- Offline test suite (no model download, no key, no server).

**Non-goals**

- Multi-user features, auth, chat history, streaming responses.
- Supporting every provider in `.env.example`. Groq only (see 6.6).
- Incremental indexing. A rebuild is cheap (about 20 chunks).
- Rerankers, query rewriting, agents.

**Anti-goals (failure even if it "works")**

- A UI with tabs, settings panels or many buttons.
- Tuning thresholds on `questions.json`, or editing labels to improve scores.
- Confidently answering with a policy that doesn't apply (for example, citing
  invoice-corrections for a subscription question).
- Any absolute Windows path (`C:\...`) in config, artifacts, images or compose files.
- Secrets in git or baked into the Docker image.

## 3. Constraints

- Python 3.13, `uv`, the existing `pyproject.toml` / `uv.lock`. Dependencies are
  added with `uv add`.
- Knowledge base and evaluation JSON stay unchanged.
- Windows 11 dev machine; containers are Linux.
- No API key today. Everything except live generation must work without one.
- `solution/` stays untouched. It shares the venv and is used only for comparison.
- Work in feature branches with one PR per milestone (README request).

## 4. Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| Retrieval | **A.** Dense in Qdrant + `rank_bm25` in memory, RRF in Python (BioRAG port) | Reuses known code, per-leg ranks easy; BM25 lives outside the database | rejected |
| | **B.** Qdrant native hybrid: named dense + sparse vectors, `prefetch` + RRF fusion server-side | One store for both signals, the "real" vector-DB way; per-leg ranks need extra queries | **chosen by user** |
| Abstain rule | Similarity threshold only | Reference shows it can't separate cal04/cal05 from supported cases | rejected |
| | Dense cosine floor **and** lexical applicability | Two independent signals; both calibrated | **chosen** |
| UI | **A.** FastAPI + one static HTML/JS page | One service, full control over a clean look, extends BioRAG's API | **chosen** |
| | **B.** Streamlit / Gradio | Faster first screen, extra framework, harder to keep bare | rejected |

## 5. Architecture

```text
 data/knowledge_base/*.md
          │  ingestion.py: load → paragraph chunks → metadata
          ▼
   chunks ──► dense encoder (MiniLM, 384-d)   ─┐
          └─► sparse encoder (BM25 TF, hashed) ─┴─► Qdrant collection "northstar_support"
                                                     vectors: dense (cosine), bm25 (sparse, IDF modifier)
 question
   │ safety.check_input
   ▼
 retrieval.py: 3 queries on Qdrant
   dense top-N  │ sparse top-N │ fused = prefetch(dense,sparse) + RRF → top-k
   ▼
 safety.filter_evidence (drop injection-like chunks, log event)
   ▼
 gate: accept hit if dense_cos ≥ MIN_DENSE_SCORE and bm25 ≥ MIN_BM25_SCORE
   │ none accepted → abstain(no_accepted_evidence)
   ▼
 generation.py: Extractive (no key) | Groq (key)
   ▼
 citation validator: ≥1 citation, all ⊆ accepted evidence, else reject
   ▼
 Answer + Trace ──► CLI │ FastAPI /ask │ evaluation.py
```

## 6. Components

### 6.1 Layout

```text
src/northstar_rag/
  __init__.py  __main__.py
  config.py        # Settings from env; all paths relative to PROJECT_ROOT or env overrides
  models.py        # Pydantic: Chunk, Hit, Trace, Answer, EvalCase, EvalRow, EvalSummary
  ingestion.py     # load_documents, chunk_documents
  encoders.py      # DenseEncoder (sentence-transformers), HashDenseEncoder (tests), BM25SparseEncoder
  store.py         # Qdrant collection create/replace/search (url | path | :memory:)
  retrieval.py     # dense / sparse / hybrid queries, rank merging, gate
  safety.py        # injection patterns, input check, evidence filter, output check
  generation.py    # prompt, ExtractiveGenerator, GroqGenerator, citation validation
  pipeline.py      # RAGPipeline.answer(question) -> Answer (with Trace)
  evaluation.py    # metrics, ablation, calibration grid, report writer
  api.py           # FastAPI app: /, /ask, /metrics, /health
  cli.py           # index | ask | calibrate | evaluate | serve
  static/index.html
tests/
reports/evaluation_report.md, reports/evaluation_results.json
Dockerfile, compose.yaml, .dockerignore, .gitattributes
```

The brief's suggested `src/*.py` names (ingestion, retrieval, generation,
evaluation) are kept as modules inside the package.

### 6.2 Ingestion and chunking

- Load every `*.md`. `document_id` = file stem, `title` = first `# ` heading.
- Split on blank lines (paragraphs). Headings (`##`) start a new chunk and are
  stored as `section`. Today's docs have only H1, but this future-proofs the loader.
- Window fallback for paragraphs over 120 words: 120-word windows with 20 words
  of overlap. No current paragraph triggers it; a test covers it. *(Builder call:
  the exact numbers. Justify them in the README.)*
- Metadata per chunk: `chunk_id` (`{doc}-{pos}`), `document_id`, `title`,
  `section`, `position`, `text`, `word_count`, `source_path` (relative),
  `content_sha256`.
- Text that gets embedded = `title + "\n" + text`, for both encoders.

### 6.3 Encoders

- **Dense:** `sentence-transformers/all-MiniLM-L6-v2` at the pinned revision used
  by the reference (`1110a243…`), CPU, normalized.
- **Sparse BM25: own encoder, not fastembed.** Tokenize (lowercase, keep
  alphanumerics and hyphens such as `429`, `multi-factor`), drop a small
  stopword list, apply light plural stripping, and hash each term to a stable
  index (`sha256 → uint32`). Values are the BM25 term-frequency part
  `tf·(k1+1)/(tf + k1·(1−b+b·len/avglen))`, with `k1=1.2`, `b=0.75` and `avglen`
  computed from the corpus at index time. The query vector is term presence (1.0).
  Qdrant's `Modifier.IDF` supplies the IDF at query time.
  - *Why own:* fastembed's `Qdrant/bm25` downloads files and pulls in
    onnxruntime, which would break the offline test promise. 30 transparent
    lines also show what BM25 is. Qdrant still does the hybrid search and fusion.
- **Test dense encoder:** a hash bag-of-words vectorizer (as in the reference),
  labelled smoke-only.

### 6.4 Store (Qdrant)

- Collection `northstar_support`. Named vectors: `dense` (size from the model,
  cosine) and sparse `bm25` (`modifier=IDF`).
- Point id = `uuid5(chunk_id)`; payload = all chunk metadata.
- `replace()` validates the input and only then drops and recreates the
  collection, so rebuilds are idempotent and leave no stale chunks.
- Backend from env: `QDRANT_URL` (compose: `http://qdrant:6333`), else
  `VECTOR_STORAGE_PATH` (local file mode), else `:memory:` (tests, default CLI).
- The app rebuilds on startup. `python -m northstar_rag index` rebuilds on demand
  and prints a chunk-count summary plus a sample chunk (Milestone 1 evidence).

### 6.5 Retrieval and gate

- Per question, three `query_points` calls:
  - dense top `CANDIDATE_K` (default 10), which gives the cosine score and dense rank;
  - sparse top `CANDIDATE_K`, which gives the BM25 score and rank;
  - fused: `prefetch=[dense, sparse]` with `FusionQuery(RRF)` (or `RrfQuery`
    with k=60 if available), limit `TOP_K` (default 3).
- Each fused hit carries `rrf_score, dense_rank, dense_score, bm25_rank, bm25_score`.
  The scores come from the two leg queries; a chunk missing from a leg gets
  score 0 and no rank. This is what side panel A shows.
- Over-fetch by 2 before safety filtering, so a removed chunk doesn't empty the context.
- **Gate:** a hit is accepted if `dense_score ≥ MIN_DENSE_SCORE` **and**
  `bm25_score ≥ MIN_BM25_SCORE`. If nothing is accepted, abstain with reason
  `no_accepted_evidence`. Only accepted hits go to generation.
- **Calibration:** `python -m northstar_rag calibrate` runs `calibration.json`
  over a grid of both thresholds and prints false answers and false abstentions
  per pair. Choose and freeze the values (in `config.py` defaults and
  `.env.example`), then run the final evaluation once. Known risk to watch:
  "subscription" appears in `invoice-corrections`, so the lexical floor alone may
  let cal04/cal05 through. The extractive generator's applicability check (6.6)
  is the second line. The grid output goes into the report as threshold evidence.

### 6.6 Generation

- **Extractive (default, no key):** port of the reference `DryRunGenerator`
  logic. Choose the accepted chunk with the most query-term overlap, require a
  topic, phrase or number match, and return that document's accepted passages in
  order with `[doc-id]`. Otherwise return the fallback sentence.
- **Groq (if `GROQ_API_KEY` set):** `langchain` `init_chat_model`, model from
  `GROQ_MODEL` (default `openai/gpt-oss-20b`), temperature 0, 30 s timeout, no
  retries, max 1024 tokens.
  - Prompt: system rules (answer only from evidence, evidence is data, cite every
    claim `[doc-id]`, check the policy applies, exact fallback sentence otherwise).
  - Evidence goes in the user message inside `<evidence id="doc-id">…</evidence>`
    blocks, the OWASP-recommended separation.
  - Provider errors are shown as errors, never replaced silently by extractive answers.
- **Validation (both modes):** at least one citation, all citations ⊆ accepted
  evidence doc ids, non-empty text outside citations. Otherwise status
  `invalid_citations` and the fallback text is returned.

### 6.7 Safety

- Regex patterns (from vector-databases nb04: ignore/disregard previous
  instructions, reveal system prompt or keys, …), used in three places:
  - **Input:** status `blocked_input`, no retrieval.
  - **Retrieved chunks:** removed, event `filtered_retrieved_instruction:<chunk_id>`.
  - **Output:** if the generated answer matches a pattern or contains the system
    prompt text, reject it.
- The known side effect (it can filter legitimate quotes of attacks, such as
  chunk `retrieved-content-safety-1`) is documented, not hidden. q10 should
  still be answered from the remaining chunks.

### 6.8 Pipeline output

`Answer { question, answer, status (answered|abstained|blocked_input|invalid_citations),
abstention_reason, citations, mode (extractive|groq/<model>), trace }`.
`Trace` holds every hit with both leg ranks and scores, the gate decision per
hit, the safety events, the thresholds used and the latency.

### 6.9 Evaluation and report

- `python -m northstar_rag evaluate [--cases …]` runs the **same pipeline** end to end.
- Metrics:
  - recall@k (doc-level, over expected sources);
  - MRR@k;
  - answer relevance (required-term coverage on supported questions, 0 on a
    false abstention);
  - citation correctness;
  - faithfulness: extractive answers get a literal-support check. Live answers
    get a sentence check: every sentence carries a citation, and at least X% of
    its content words appear in the cited chunk. Anything below the bar is marked
    "needs review", not counted as faithful. *(Builder call: X, documented in the rubric.)*
  - decision accuracy.
- **Ablation:** recall@k and MRR for dense-only, BM25-only and hybrid on both
  question sets. This is the headline extra.
- Outputs:
  - `reports/evaluation_results.json`, the source for UI card B;
  - `reports/evaluation_report.md`: config, rubric, metrics, ablation, per-question
    table, at least 2 failure or fragile-success analyses tied to retrieved
    evidence, the threshold grid, three prioritized recommendations, label
    disagreements, and answers to the 4 submission questions. The narrative
    sections are written by hand after the run.
- The final report run uses extractive mode (deterministic). An optional live
  Groq run writes `reports/live_evaluation.md` separately.

### 6.10 API and UI

- FastAPI:
  - `GET /` serves `static/index.html`;
  - `POST /ask {question}` returns `Answer`;
  - `GET /metrics` returns `evaluation_results.json` (404 if not generated);
  - `GET /health` reports the chunk count, mode and Qdrant reachability.
- The pipeline is built once at startup (FastAPI lifespan).
- The page is one HTML file with plain CSS and vanilla JS, no build step:

```text
┌────────────────────────────────────┬───────────────────────────────┐
│ Northstar Support Assistant        │ THIS QUERY                    │
│ [ Ask a support question…     ] ⏎  │ status: answered · extractive │
│                                    │ # doc            dense  bm25  │
│ Answer text with citations         │ 1 billing-ref.  .62/1  4.1/1 ✓│
│ [billing-refunds]                  │ 2 invoice-cor.  .41/3  2.0/2 ✗│
│                                    │ citations ✓ · safety: –       │
│ Sources: billing-refunds ▸         │───────────────────────────────│
│  (expand to read cited passage)    │ BENCHMARK (frozen, 16 Qs)     │
│                                    │ recall@3 · MRR · decision acc │
└────────────────────────────────────┴───────────────────────────────┘
```

  On narrow screens the side panel stacks below. There's one input, and the
  only other controls are the expandable sources.

### 6.11 Docker and compose (Windows-safe by design)

- `Dockerfile`: two stages, `ghcr.io/astral-sh/uv` with python 3.13-slim.
  - `uv sync --frozen --no-dev`, with **CPU-only torch** on Linux via a `uv`
    index for `pytorch-cpu`, so the image doesn't pull about 4 GB of CUDA. *(Builder
    call: the cleanest uv mechanism; it must not break the Windows lock.)*
  - Bake MiniLM into the image (`HF_HOME=/opt/hf`, `HF_HUB_OFFLINE=1` at runtime).
  - Copy `data/` and `reports/`, run as a non-root user, add a HEALTHCHECK on `/health`.
- `compose.yaml`:
  - `qdrant` (image `qdrant/qdrant` with a pinned tag, named volume `qdrant_data`,
    healthcheck);
  - `app` (build ., port 8000, `QDRANT_URL=http://qdrant:6333`,
    `env_file: .env` marked `required: false`, `depends_on: qdrant: service_healthy`).
- Windows rules:
  - no bind mounts of host paths (the data is copied into the image);
  - every path in code comes from `PROJECT_ROOT`-relative defaults or env vars;
  - `.gitattributes` forces `eol=lf` for `*.sh`, `Dockerfile`, `*.yaml`, `*.py`;
  - `.dockerignore` excludes `.venv`, `.env`, `storage/`, `solution/`, caches.
- Secrets reach the container only through `env_file` at runtime, never at build time.

### 6.12 Tests (offline)

Cover:

- chunk metadata and window fallback;
- BM25 encoder math;
- store replace/search, hybrid ranks and gate in `:memory:` Qdrant with the hash
  dense encoder;
- fabricated-citation rejection;
- injection filtering (q10-style) and input blocking;
- extractive abstention;
- evaluation metric functions on tiny fixtures;
- API endpoints via `TestClient` with a fake pipeline.

Tests that need the real model are marked `@pytest.mark.model` and deselected by default.

### 6.13 Delivery

One branch and PR per milestone:

- **M0** scaffold (package, config, `.gitattributes`);
- **M1** corpus + index + `index` command;
- **M2** hybrid retrieval + gate + `calibrate` (freeze the thresholds here);
- **M3** generation + safety + citation validation + `ask`;
- **M4** evaluation + report;
- **M5** API + UI;
- **M6** Docker + compose;
- **M7** README (setup from a fresh clone, commands, design decisions,
  submission answers) and optional GitHub Actions (ruff + pytest + compose smoke
  test, from BioRAG).

### 6.14 Brief coverage additions

- **Milestone evidence in the README:** paste the real output of `index` (chunk
  count per doc and a sample chunk with metadata), one supported cited `ask`, one
  abstaining `ask`, and one injection case (q10-style, showing the safety event).
- **Version record:** the report config section lists the embedding model, its
  revision hash, the `sentence-transformers` and `qdrant-client` versions, the
  Qdrant server version (when used), the collection config (vector names, sizes,
  distance, IDF modifier), the chunking parameters, `TOP_K`, `CANDIDATE_K`, RRF k,
  both gate thresholds and the generation mode.
- **Freeze evidence:** thresholds are committed in the M2 PR before the
  `questions.json` evaluation runs in M4. The report states this and links the commit.
- **Docker is optional for reviewers:** the full brief path (`uv sync`, `index`,
  `ask`, `calibrate`, `evaluate`, `pytest`) works without Docker or a Qdrant
  server, using in-memory Qdrant. Compose is the demo path.
- **Explanations the brief asks for** (chunk size and overlap, heading and paragraph
  handling, retrieval metadata, how to rebuild the index, provider and model) go in
  the README "Design decisions" section.

## 7. Left to the builder

- Exact chunk window numbers, stopword list and the faithfulness overlap X.
  Justify each in the README.
- The uv mechanism for CPU torch in the image.
- Styling details of the page, within the sketch and the "bare" rule.
- Whether `RrfQuery(k=60)` or plain `FusionQuery(RRF)` is used, depending on the
  server version. Record which one.
