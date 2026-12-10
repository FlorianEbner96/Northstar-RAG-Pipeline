# Northstar RAG: Presentation Notes

Running notes, updated after every implementation step. Each section has
**what**, **why** and a **concrete example** you can show on a slide.

---

## The project in one minute

- **Problem:** Northstar support colleagues answer questions about billing,
  accounts, programmes, technical incidents and privacy. The answers are spread
  across internal articles, and an LLM on its own would invent policies.
- **Goal:** an assistant that
  - answers **only from 10 approved articles**,
  - **cites** them (`[billing-refunds]`),
  - says **"I don't know"** when the articles don't apply,
  - **ignores instructions hidden in documents** (prompt injection).
- **What goes beyond the bootcamp brief:**
  - **Hybrid search:** semantic (MiniLM vectors) and keyword (BM25), merged with
    Reciprocal Rank Fusion **inside Qdrant**. The idea comes from my earlier
    BioRAG project.
  - A **calibrated abstain rule**: the answer needs both enough semantic
    similarity *and* real keyword overlap.
  - An **honest comparison**: dense-only vs BM25-only vs hybrid.
  - A **minimal web UI**: question → answer, plus a side panel explaining why.
  - **One-command deployment** with `docker compose`, designed to be Windows-safe.

### Architecture (the full pipeline)

```text
10 Markdown docs → chunks → dense vector (MiniLM) + BM25 vector → Qdrant
question → safety check → hybrid search (dense + BM25, RRF) → filter injected chunks
        → evidence gate (answer or abstain?) → generate answer with [citations]
        → check citations → answer + explanation (UI / CLI / evaluation report)
```

### How I work

- **Test-driven:** each piece starts with a failing test, then just enough code
  to make it pass. Everything runs offline: no model download, no API key.
- **One milestone = one branch + pull request.** Seven milestones in total.

---

## Step 1: Project setup, configuration, data models

**What:**
- Made the code an installable Python package (`src/northstar_rag/`).
- Put every setting in one place: `Settings` in `config.py`.
- Described the records that move through the pipeline: `models.py`.

**Why it matters:**
- **Settings layering:** environment variables win over the `.env` file, which
  wins over the code defaults. Docker can configure the app without code changes.
- **No absolute paths, ever.** Every path is built from the project root:
  - on my Windows PC: `C:\...\Northstar-RAG-Pipeline\data\knowledge_base`;
  - in Docker: `/app/data/knowledge_base` (via `NORTHSTAR_ROOT=/app`).

  *Lesson from a previous project:* MLflow stored Windows paths that a Linux
  container could not resolve.
- **`.gitattributes`** forces Linux line endings (LF). Windows line endings
  (CRLF) silently break scripts inside Linux containers.
- **Fail fast:** `TOP_K=0` or `MIN_DENSE_SCORE=1.5` is rejected at startup.
- **Secret hygiene:** the Groq API key is hidden when the settings are printed,
  so it never ends up in logs.

**Example: the answer record every part of the system shares**

```python
Answer(question="How quickly does a password reset link expire?",
       answer="Each reset link expires after 20 minutes ... [account-password]",
       status="answered",         # or abstained / blocked_input / invalid_citations / blocked_output
       citations=["account-password"],
       mode="extractive",
       trace=...)                 # every retrieved chunk with its scores → the UI side panel
```

**Tests:** 5 (defaults, env overrides, invalid values, key hidden).

---

## Step 2: Loading documents and chunking

**What:** the 10 Markdown files become **22 chunks**. Each chunk carries the
metadata needed to cite it.

**Chunking decision: one paragraph = one chunk.**
- Policy paragraphs keep a **rule together with its condition**. Example from
  `billing-refunds`, paragraph 0: *"refunds duplicate payments … must provide the
  invoice number and both payment references **within 30 calendar days**"*.
- A fixed 50-word cut could separate the rule from its deadline.
- The paragraphs are short (29–41 words), so each one is already a precise
  search unit.

**Safety nets for future documents** (they don't fire on today's corpus):
- `## Headings` start a new section, stored as `section`.
- Paragraphs over 120 words become **overlapping windows**: 120 words each,
  sharing 20 words with the next window, so a sentence cut at an edge still
  appears whole in the next window.

**Metadata per chunk** (the brief requires the first three):

| Field | Example | Purpose |
|---|---|---|
| `document_id` | `billing-refunds` | The citation ID → `[billing-refunds]` |
| `title` | `Refunds And Duplicate Payments` | Display + embedding context |
| `position` | `0` | Order inside the document |
| `chunk_id` | `billing-refunds-0` | Unique key in the vector DB |
| `section` | `None` | From `##` headings |
| `source_path` | `data/knowledge_base/billing-refunds.md` | Relative, always `/` |
| `word_count`, `content_sha256` | `32`, `3f9a…` | Summary stats, change detection |

**Title + text is what gets embedded.** A paragraph like *"Finance reviews a
complete request within three business days"* doesn't say what it's about.
Prefixing the title "Refunds And Duplicate Payments" fixes that, for both
semantic and keyword search.

**Tests:** 8 (all 10 docs load, metadata complete, 22 chunks, headings, window overlap, bad files rejected).

---

## Step 3: Encoders, turning text into vectors

Two kinds of vector per chunk, because the two searches catch different things.

### Dense vectors (semantic search): MiniLM

- Model: `sentence-transformers/all-MiniLM-L6-v2`, **pinned to a fixed version**
  so the results are reproducible. It runs on CPU and gives 384 numbers per text.
- It captures **meaning, not exact words**. Real example:

  | Question "I was charged twice for the same invoice" vs | Cosine similarity |
  |---|---|
  | "Refunds and duplicate payments" | **0.45** |
  | "Password reset links" | 0.07 |

  "Charged twice" matches "duplicate payments" even though no word is shared.

### Sparse vectors (keyword search): BM25, written by hand

- Each word gets a weight; words that don't appear are zero, hence "sparse".
- BM25 rewards a match on a **rare** word ("backoff", "429") much more than on a
  common one. It also has two built-in corrections:
  - **Saturation:** mentioning "refund" 5 times isn't 5× better than once.
  - **Length normalization:** a match in a short paragraph counts more than the
    same match in a long one.
- **How the work is split:**
  - my code stores term frequency + saturation + length correction;
  - **Qdrant adds the "rarity" part (IDF) at search time**, because it knows the
    whole collection.
- **Why not a ready-made library (fastembed)?** It downloads files and pulls in
  onnxruntime, which would break the "all tests offline" rule. About 30 lines of
  my own code also make BM25 explainable.

**Tokenizer details that matter for this corpus:**
- **Negations are kept:** `never`, `not`, `no`, `does`. Answers like *"Never
  include passwords in a prompt"* or *"Sending a request **does not** change the
  deadline"* depend on them. Many standard stopword lists would delete them.
- **Codes are kept whole:** `429`, `multi-factor`.
- **Light plural stripping:** `tokens` → `token`, but `does` and `status` stay
  as they are. The first version turned "does" into "doe"; a test caught it.
- **Example:**

  ```text
  "Can I send authentication tokens to a model while debugging?"
  → ['send', 'authentication', 'token', 'model', 'while', 'debugging']
  ```

**Test-only encoder:** `HashDenseEncoder`, a simple word-hashing vectorizer. The
tests use it so they run in milliseconds without downloading MiniLM. It's
clearly labelled "test only" and never used for reported numbers.

**Tests:** 5 offline + 1 with the real model (dimension 384, vectors normalized).

---

## Running numbers (for the summary slide)

- Documents: 10 · Chunks: 22 · Dense dimension: 384
- Tests so far: 18 offline + 1 model test, all passing
