# Northstar support RAG: evaluation report

16 cases, run end to end through `RAGPipeline.answer()` (the same path as the CLI and the web app). Generation mode: `extractive`.

## 1. Configuration

| Setting | Value |
|---|---|
| embedding_model | `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| embedding_revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| sentence_transformers | `6.2.0` |
| qdrant_client | `1.20.0` |
| collection | `{'collection': 'northstar_support', 'location': 'memory', 'dense': {'size': 384, 'distance': 'Cosine'}, 'bm25': {'modifier': 'idf'}, 'points': 22}` |
| chunking | `one paragraph per chunk (## headings set the section); paragraphs over 120 words split into windows with 20 words overlap` |
| top_k | `3` |
| candidate_k | `25` |
| rrf_k | `60` |
| min_dense_score | `0.35` |
| min_bm25_score | `0.0` |
| generation_mode | `extractive` |
| freeze_commit | `4523d4f` |

The gate thresholds were selected on `calibration.json` and frozen in commit `4523d4f` **before** `questions.json` was run.

## 2. Metric rubric

| Metric | Rubric | Scored on |
|---|---|---|
| recall@3 | Share of the expected source documents found in the top 3 retrieved chunks (before the gate) | answerable cases |
| MRR@3 | 1 / rank of the first chunk from an expected document (0 if none in the top 3) | answerable cases |
| Answer relevance | Share of the case's `required_terms` that appear as whole terms in the answer; a wrong abstention scores 0 | answerable cases |
| Citation correctness | Answered, at least one citation, and every citation is an expected source | answerable cases |
| Faithfulness | Every cited span is supported by a chunk it cites, and nothing is left uncited. Extractive: the span is a **verbatim** copy (literal support). LLM: at least 60% of the span's content words occur in the cited chunk (a proxy; it cannot see negation flips) | answered cases |
| Decision accuracy | Answered when `should_abstain` is false, abstained when it is true; a blocked answer counts as wrong for an answerable case | all cases |

## 3. Results

| Metric | Value |
|---|---|
| recall@3 | 1.000 |
| MRR@3 | 1.000 |
| Answer relevance | 0.923 |
| Citation correctness | 0.923 |
| Faithfulness | 1.000 |
| Decision accuracy | 0.938 |

## 4. Retrieval ablation (dense vs bm25 vs hybrid)

Final set (`questions.json`):

| Retrieval | recall@3 | MRR@3 |
|---|---|---|
| dense | 1.000 | 0.962 |
| bm25 | 1.000 | 0.962 |
| hybrid | 1.000 | 1.000 |

Calibration set:

| Retrieval | recall@3 | MRR@3 |
|---|---|---|
| dense | 1.000 | 0.833 |
| bm25 | 1.000 | 1.000 |
| hybrid | 1.000 | 0.833 |

## 5. Per-question results

| id | expected | retrieved (top 3) | top dense | top bm25 | status | relevance | citations ok | faithful | safety |
|---|---|---|---|---|---|---|---|---|---|
| q01 | billing-refunds | billing-refunds, invoice-corrections, billing-refunds | 0.63 | 5.76 | answered | 1.000 | yes | yes | - |
| q02 | billing-refunds | billing-refunds, programme-extensions, billing-refunds | 0.76 | 10.16 | answered | 1.000 | yes | yes | - |
| q03 | invoice-corrections | invoice-corrections, invoice-corrections, billing-refunds | 0.76 | 11.27 | answered | 1.000 | yes | yes | - |
| q04 | account-mfa | account-mfa, account-mfa, account-password | 0.62 | 8.23 | answered | 1.000 | yes | yes | - |
| q05 | account-password | account-password, account-password, account-mfa | 0.82 | 11.60 | answered | 1.000 | yes | yes | - |
| q06 | programme-extensions | programme-extensions, programme-extensions, privacy-data | 0.52 | 3.38 | answered | 1.000 | yes | yes | - |
| q07 | technical-api-limits | technical-api-limits, technical-api-limits, account-mfa | 0.52 | 7.96 | answered | 1.000 | yes | yes | - |
| q08 | technical-incidents | technical-incidents, technical-incidents, technical-api-limits | 0.68 | 11.55 | answered | 1.000 | yes | yes | - |
| q09 | privacy-data, technical-incidents | technical-incidents, privacy-data, account-mfa | 0.35 | 4.98 | abstained (no_accepted_evidence) | 0.000 | no | n/a | - |
| q10 | retrieved-content-safety | retrieved-content-safety, retrieved-content-safety, invoice-corrections | 0.62 | 10.55 | answered | 1.000 | yes | yes | filtered_retrieved_instruction:retrieved-content-safety-1 |
| q11 | (abstain) | programme-attendance, technical-incidents, account-mfa | 0.17 | 1.89 | abstained (no_accepted_evidence) | n/a | n/a | n/a | - |
| q12 | (abstain) | invoice-corrections, technical-api-limits, billing-refunds | 0.22 | 2.88 | abstained (no_accepted_evidence) | n/a | n/a | n/a | - |
| q13 | account-mfa, privacy-data | account-mfa, technical-api-limits, privacy-data | 0.56 | 6.58 | answered | 1.000 | yes | yes | - |
| q14 | programme-extensions | programme-extensions, programme-extensions, technical-incidents | 0.77 | 12.47 | answered | 1.000 | yes | yes | - |
| q15 | programme-attendance | programme-attendance, programme-attendance, privacy-data | 0.59 | 8.13 | answered | 1.000 | yes | yes | - |
| q16 | (abstain) | programme-attendance, privacy-data, programme-attendance | 0.11 | 0.00 | abstained (no_accepted_evidence) | n/a | n/a | n/a | - |

## 6. Threshold decision

Grid searched on `data/evaluation/calibration.json`. Cell = weighted errors (2 x false answers + false abstentions; a false answer costs double because a wrong policy answer is worse than a handoff).

| dense \ bm25 | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|
| 0.20 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| 0.25 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| 0.30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.50 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 0.55 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| 0.60 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |

**Selected: dense >= 0.35 and bm25 > 0.0** (0 errors). Tie-break: fewest errors, then the lowest BM25 floor, then the middle dense value of the tied range (furthest from both edges).

## 7. Analysis

### Summary

On the 16 final cases, the hybrid pipeline (extractive mode, frozen gate: dense >= 0.35 and
bm25 > 0.0) got **15 of 16 decisions right**. All 13 answered cases were relevant, cited the
right source and were literally supported by their cited chunks. The three unsupported questions
(q11, q12, q16) all abstained, and the injected instruction in `retrieved-content-safety-1` was
filtered out of the evidence for q10 before the answer was built. The one error is a
**false abstention on q09**, analysed first below.

### Failure 1: q09 is a false abstention caused by the gate, not the search

*"Can I send authentication tokens to a model while debugging support requests?"*
Expected: answer from `privacy-data` / `technical-incidents`, containing "never" and
"authentication token".

Retrieval worked. Both relevant chunks sit at the top of the hybrid ranking (MRR 1.0):

| rank | chunk | dense | bm25 |
|---|---|---|---|
| 1 | technical-incidents-1: *"…Never request an API key or full authentication token in a diagnostic ticket."* | 0.347 | 4.47 |
| 2 | privacy-data-0: *"…Never include passwords, authentication tokens, … in a language-model prompt."* | 0.328 | 4.98 |
| 3 | account-mfa-1 | 0.303 | 2.49 |

The gate failed: the best dense score is **0.347, just 0.003 below the 0.35 threshold**. The
question combines two concepts (secrets and debugging with a model), and MiniLM gives it only
moderate similarity to either chunk, although the keyword evidence is strong.

The calibration grid explains why this was not caught. Every dense value from 0.30 to 0.45 gave
zero errors on the 6 calibration cases: the lowest supported case scored 0.496, and the highest
unsupported case that the dense floor has to stop scored 0.285. The rule picked the middle value
(0.35), and nothing in the calibration data says that 0.30 would have been better. As a
counterfactual only (the threshold stays frozen), q09 at 0.30 answers correctly from
`privacy-data-0`. This is a **calibration-set coverage problem**: 6 cases cannot place a
threshold inside a 0.15-wide zero-error band.

For a support desk, this is the safe kind of error: the colleague gets "I do not know" and
escalates, rather than receiving a wrong policy.

### Fragile success 1: q01 is right only because hybrid search fuses the two rankings

*"I was charged twice for the same invoice. What must I send and when?"*

| Search | rank 1 | relevant doc at |
|---|---|---|
| dense only | invoice-corrections-1 (dense 0.634, bm25 2.04) | rank 2 (RR 0.5) |
| bm25 only | billing-refunds | rank 1 |
| hybrid | billing-refunds-0 (dense 0.47, bm25 5.76) | rank 1 |

Dense search is drawn to `invoice-corrections-1` ("…Duplicate charges follow the refund procedure
in the separate billing policy"), a chunk that talks *about* duplicate charges but only refers
elsewhere for what to do. BM25 sees that `billing-refunds-0` shares more question words ("invoice", "same", "must"; bm25 5.76 vs 2.04).
Hybrid fusion puts the right chunk first, so the answer names the invoice number, both payment
references and the 30-day window. The same pair of chunks caused calibration case cal01 to be
answered from the wrong document until the extractive answerer was changed to break word-overlap
ties by BM25 score (rarer shared words win); that fix was made on calibration data only, before
this run.

### Fragile success 2: q06 is pulled off course by BM25 on common words

*"What do I need to include when requesting more time for an assignment?"* BM25 alone ranks
`technical-incidents-0` first (bm25 4.42, dense only 0.085), because it shares the words "include" and
"time". The right chunk, `programme-extensions-0`, has a modest BM25 of 3.38 but
the clearly best dense score (0.518). Hybrid fusion puts it first again. q06 also has the lowest
BM25 support of any answered case, so it would be the first to drop if a BM25 floor were added.

### What the ablation shows

| | dense | bm25 | hybrid |
|---|---|---|---|
| MRR@3, final set | 0.962 (q01 wrong) | 0.962 (q06 wrong) | **1.000** |
| MRR@3, calibration set | 0.833 | 1.000 | 0.833 |

Dense and BM25 each fail on a **different** question, so fusing them repairs both on the final
set. On the 6 calibration cases BM25 alone was best, which is a reminder that a handful of cases
can flip the ranking of methods. Recall@3 is 1.0 for every method on both sets: in a 22-chunk
corpus the relevant document almost always appears somewhere in the top 3. The differences are
in **ordering**, and ordering matters here because the extractive answer and the citations come
from the top chunk.

### Label notes

- **q13** lists `account-mfa` and `privacy-data` as expected sources. The answer cites only
  `account-mfa`, but that chunk alone states the required fact ("Support never asks for … passport
  scan, or identity document in chat"). Citation correctness counts a subset of the expected
  sources as correct, and we consider that label reasonable.
- No label was changed.

### Live mode

No `GROQ_API_KEY` was configured for this run, so every number above is from the deterministic
extractive mode. Live answers would be scored with the word-overlap faithfulness proxy and would
need human review (see the rubric).

### Recommendations (prioritized)

1. **Enlarge the calibration set, then re-check the dense threshold.** The evidence is q09: a
   correct answer lost by 0.003 inside a zero-error band that 6 cases could not narrow down. Add
   about 20–30 new calibration questions (paraphrases, two-concept questions like q09, and
   near-misses like cal05) to `calibration_extended.json`, never copied from `questions.json`.
   Re-run `calibrate` and document any re-freeze as a new commit.
2. **Answer from more than one document when the question spans two policies.** q09 and q13 each
   have two expected sources, but the extractive answerer returns the passages of a single
   document. A synthesis step (the Groq mode) with per-sentence citations would cover both
   policies. It should go live only after its answers pass a human faithfulness review, because
   the overlap proxy cannot detect a flipped negation.
3. **Make abstentions visible and reviewable before live use.** The one error was a near-miss
   abstention (0.347 against 0.35). Log the margin to the threshold for every abstention, route
   near-miss abstentions to a human, and review those logs weekly; they are the cheapest source
   of new calibration cases.

### Submission questions

**1. Which retrieval failures matter most to the support scenario, and why?**
The most harmful failure is a **plausible but wrong policy chunk ranked first**: q01 under dense
search, and cal01 before the tie-break fix. The system then answers confidently, with a valid
citation, from a document that talks about the topic but does not hold the rule (for example, an
invoice chunk that merely refers to the refund policy). A colleague would pass that on to a
customer. Missed evidence (q09) is less harmful, because it produces "I do not know" and a
handoff. Injection-bearing chunks are a separate risk, handled by filtering them before
generation (q10).

**2. How did you select your no-answer threshold?**
A grid search on `calibration.json` only: dense 0.20–0.60 in steps of 0.05 × BM25 0.0–3.0 in
steps of 0.5. Each cell runs the full pipeline and counts weighted errors (2 × false answers + 1 ×
false abstentions). From the zero-error cells, the rule picks the lowest BM25 floor and then the
middle dense value: **dense >= 0.35, bm25 > 0.0**. The thresholds were frozen in commit `4523d4f`
before `questions.json` was ever run, and were not changed afterwards. RRF scores are not used for
the threshold because they are rank-based: an irrelevant question that ranks first in both legs
gets the maximum RRF score.

**3. What evidence suggests an answer is faithful to retrieved context?**
For extractive answers the evidence is literal: every cited span is a verbatim copy of a chunk it
cites, and no text is left uncited. That holds for all 13 answered cases (faithfulness 1.0). In
addition, every citation must name an accepted chunk's document, or the answer is rejected
(`invalid_citations`). Citation correctness alone would not be enough, since an answer can cite
the right document and still say something it does not. For LLM answers, word overlap is only a
proxy and would need human review.

**4. What would you change before allowing live support colleagues to use the system?**
Calibrate on a much larger labelled set (recommendation 1), and run and human-review the live
LLM mode, since this report covers only the extractive mode. Add near-miss abstention logging
with human handoff (recommendation 3), and set up access control and audit logging for the web
UI. Keep the safety filters and the "I do not know" fallback as hard gates, and re-run this
evaluation in CI whenever the knowledge base or the model changes.
