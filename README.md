# rag-retrieval-benchmark

## Exercise 1 status

The 15 raw articles and their manifest have been downloaded (reported by the
project owner). Corpus preparation is implemented in `src/preprocessing.py` with
standard-library tests and an inspection notebook at `notebooks/01_corpus.ipynb`.
The existing `data/processed/corpus.json` was successfully loaded and validated
as input to Exercise 2: 15 nonempty documents. Preprocessing was not rerun during
Exercise 2.

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_preprocessing.py -v
.\.venv\Scripts\python.exe -m src.preprocessing
```

The second command requires exactly 15 nonempty UTF-8 documents matching the
manifest, preserves all document metadata, writes the cleaned JSON, and verifies
its round trip. It does not change raw documents or download anything.

## Exercise 2 status

Completed with the Python standard library: all 13 configurations in
`configs/chunking.json` were executed on the 15 existing cleaned documents.
The run produced **11,761 chunks across configurations**, with one JSON per
configuration in `data/processed/chunks/` and descriptive statistics in
`results/metrics/chunking_statistics.csv`. P1 produced 610 chunks, each at most
1,000 characters. These counts include repeated content across configurations
and overlap; they are not counts of distinct source passages.

All 13 targeted tests passed. Saved outputs were checked for exact text slices,
exclusive character offsets, full coverage, unique IDs, preserved source
metadata and sections, size/overlap limits, and agreement with the CSV. The
source corpus remained byte-for-byte unchanged.

`notebooks/02_chunking.ipynb` contains the methods and limitations, computed
statistics, three representative chunks per configuration, the six academic
answers, and saved outputs from sequential execution of its pure Python cells
using the standard library (no Jupyter kernel required for that execution).
Sentence segmentation uses a simple punctuation heuristic, not a linguistic
model; words are whitespace-delimited units. No retrieval quality is inferred.

To reproduce from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_chunking.py -v
.\.venv\Scripts\python.exe -m src.chunking
```

## Exercise 3 — Embeddings (completed)

All three models have saved results for the 13 chunk configurations:
**39 experiments and 35,283 normalized float32 chunk vectors**, with
11,761 vectors per model. Nine additional vectors represent the three exact
assignment sentences for each model; they are excluded from the chunk totals.

The finalization loaded only saved CSV/NumPy/JSON artifacts. No model or
tokenizer was loaded, and no encoding, installation, or download was performed.
All 39 matrices were checked for dimensions, finite values, L2 norms, artifact
hashes, ordered chunk IDs, source text slices, corpus/configuration signatures,
model identity and CSV agreement. Observed norms range from 0.999999821 to
1.000000119, within the float32 tolerance. All 147 protected source/result files
remained unchanged. All **31 existing unit tests passed** (9 preprocessing,
13 chunking, 9 embeddings).

| Model | Dimension | Token limit | Raw vector bytes | Recorded encoding total (s) | Truncated chunks | Weighted truncation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | 384 | 256 | 18,064,896 | 880.923 | 2478/11761 | 21.0696% |
| Multilingual E5-base | 768 | 512 | 36,129,792 | 4,383.651 | 39/11761 | 0.3316% |
| BGE-M3 (dense) | 1024 | 8192 | 48,173,056 | 20,497.908 | 0/11761 | 0.0000% |

Raw vector storage totals **102,367,744 bytes** across the three models,
excluding NumPy headers, IDs, metadata, weights and sentence vectors. Float32
storage per vector is 1,536 / 3,072 / 4,096 bytes respectively. E5 uses twice
MiniLM's raw vector storage; BGE-M3 uses approximately 2.67 times as much.
Truncation rates are weighted by chunk count across the 13 configurations,
not averages of configuration percentages. They count affected chunks rather
than the fraction of tokens removed. Token lengths were measured with the
real tokenizer during the original encodings; finalization verifies those
saved measurements without running a tokenizer. Alternative configurations
and overlaps repeat source text, so these are not independent passages.

Encoding times exclude model loading, token-count measurement and file writes.
They are recorded observations for different workloads, not a controlled,
repeated speed benchmark. **BGE-M3 timings vary markedly:** S1 takes 422.049 s
and W3 takes 5,869.919 s (13.91 times as much). W3 takes 12.60 times W2's total
time for 1.24 times as many chunks, with close mean input lengths (170.002 vs
169.323 tokens); its time per vector is 10.15 times W2's. These counts and mean
lengths do not establish a cause for the discrepancy. No repeated timings or
system telemetry are recorded, so the cause remains undetermined. These values
must not be replaced by invented corrected times or generalized as usual speed.

| Model | Cosine A–B | Cosine A–C | Cosine B–C |
| --- | ---: | ---: | ---: |
| MiniLM | 0.58822203 | 0.26492876 | 0.21570733 |
| Multilingual E5-base | 0.94571543 | 0.78415930 | 0.79296112 |
| BGE-M3 (dense) | 0.81578910 | 0.41996586 | 0.35834071 |

A–B is the most similar pair for all three models on these examples. E5 also
assigns high scores to the unrelated pairs with C, so the largest absolute
A–B score does not establish the best model. Three sentences do not measure
retrieval quality or justify a shared similarity threshold. None of the nine
sentence inputs was truncated.

`notebooks/03_embeddings.ipynb` compares dimensions, timing, storage, cosine
scores and truncation, including the BGE-M3 timing dispersion. Its seven Python
cells were executed sequentially with saved outputs. It reads only saved
artifacts and does not access model weights or the Hugging Face cache.

The existing producer `src/embeddings.py` uses the local cache configured in
`configs/embeddings.json`, CPU, four compute threads, one inter-op thread,
batch size 16, float32 and L2 normalization. E5 uses `passage: ` and `query: `;
chunks and semantic examples were encoded as passages. MiniLM and BGE-M3 use
empty prefixes. BGE-M3 is used for dense representations only.

Per-model results live under `data/processed/embeddings/{minilm,e5,bge_m3}/`.
Each configuration has `embeddings.npy`, ordered `chunk_ids.json` and
`metadata.json`. Resume rejects mismatched or incomplete artifacts after
validating corpus/chunk hashes, texts/IDs, model snapshot identity, settings,
library versions, shape, dtype and normalization. CSV updates preserve rows
for other models. Generated embeddings remain excluded from Git.

To rerun the existing tests without loading a model:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Exercise 4 — FAISS (completed)

All **39 `IndexFlatIP` indexes** were built from the existing normalized
embeddings, with **35,283 vectors** and dimensions 384 / 768 / 1024. No corpus
text was re-encoded. Each serialized index was read back and every stored
vector reconstructed and compared exactly with its source embedding, in order.
Dimensions, norms, ordered IDs, source metadata, signatures, artifact hashes
and `index.ntotal` were verified. All **10 targeted retrieval tests passed**
with synthetic vectors and a fake query encoder, without downloads.

| Model | Indexes | Dimension | Total vectors | Index construction (s) | Serialized index bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| minilm | 13 | 384 | 11,761 | 0.004222 | 18,065,481 |
| e5 | 13 | 768 | 11,761 | 0.008283 | 36,130,377 |
| bge_m3 | 13 | 1024 | 11,761 | 0.011245 | 48,173,641 |

The 39 index files total **102,369,499 bytes**, excluding IDs and metadata.
`results/metrics/indexing_statistics.csv` reports per-index timings and sizes.
Timing measures `IndexFlatIP` construction and vector insertion only, excluding
input loading/validation, serialization and disk writes; it is not an end-to-end
runtime or a repeated benchmark. Compatible existing indexes are validated and
reused with their original indexing times.

`configs/retrieval.json` configures CPU search threads, default K=5, default
E5/W2 and artifact paths. Each index directory under
`data/processed/indexes/{model}/{configuration}/` contains `index.faiss`, ordered
`chunk_ids.json`, and provenance/statistics in `metadata.json`. Generated index
files and sidecars are excluded from Git.

`src/retrieval.py` exposes a reusable `Retriever`: its index is loaded once and
its query model is loaded lazily once, locally and offline. The model snapshot,
dimension, versions, settings and prefixes must match the embeddings used by
the index. Only questions are encoded, as normalized float32 vectors; E5 uses
`query: `. Searches return rank, inner-product/cosine score, chunk/document IDs,
exact text, complete source metadata, and exclusive character offsets. K is
capped to available vectors; invalid K and empty questions are rejected. Scores
are not probabilities, and no LLM generates an answer.

`notebooks/04_faiss.ipynb` was executed with saved outputs. It verifies all indexes
and shows three real E5/W2 Top-5 searches, using a single model and index. The
15 returned passages were checked against original chunks, sources and offsets.
The first results concern unsupervised learning, random forests and natural
language processing respectively. Full demonstrations are saved in
`results/retrieval_demo.json`; compatible notebook reruns reuse them without
encoding the questions again. The notebook answers all four assignment
questions. No quantitative relevance evaluation or subsequent exercise was run.
The corpus, chunks, embeddings and earlier metrics remained unchanged.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_retrieval.py -v
.\.venv\Scripts\python.exe -m src.retrieval build
.\.venv\Scripts\python.exe -m src.retrieval search --model e5 --configuration W2 --k 5 --question "Comment fonctionne une forêt aléatoire ?"
```

Repeat `--question "..."` in the same search invocation to reuse the same
index and model for several questions. Model choices are `minilm`, `e5` and
`bge_m3`; chunk configuration IDs are defined in `configs/chunking.json`.
Index building never loads an embedding model. The required `faiss-cpu==1.16.0`
was already installed; the agent installed nothing and downloaded nothing.

## Exercise 5 — Experimental protocol (approved and frozen)

`configs/experiments.json` freezes a **12-experiment primary matrix**
(E01–E12: C3/W3/S3/P1 × MiniLM/E5/BGE-M3) and **27 complementary experiments**.
Together they cover the 39 existing model/chunking pairs exactly once. All
future experiments share the same corpus, questions, K=5 and IndexFlatIP.
Source/configuration SHA-256 hashes detect changes before validation.

`data/annotations/questions.json` contains **20 French questions**, five each
for definition, functioning, precise information and combining information.
The **40 exact document spans cover all 15 documents**. Every question includes
a reference answer and source references with unique IDs, full provenance,
revision/license/attribution, exact text and exclusive Unicode character offsets.
References were selected from the corpus without consulting chunks or FAISS
rankings. They are independent of chunk boundaries. No source passage was
fabricated. Alaoui Youssef approved all 20 questions and 40 evidence spans
after assisted review; approval was recorded at **2026-12-16T22:52:52+00:00** (UTC).

**Manual review is approved.** The reviewer and actual timezone-aware date are
recorded in `manual_review`, and the questions SHA-256 has been refreshed.
Questions, answers and all reference content remain unchanged. Automatic checks
verify consistency, not semantic completeness. Any later content revision needs
renewed human review and a corresponding fingerprint update.

The future relevance rule requires the same document and at least 50% coverage
of a reference span by one chunk, inclusive at the threshold. Coverage is relative
to the reference's length, with exclusive end offsets. Subthreshold chunks are
not combined to pass the threshold. A reference is counted only once per question
for future Recall, even when overlapping chunks cover it repeatedly. This rule
is documented, not executed; no Precision, Recall or MRR has been computed.

`src/experiments.py` validates annotations, frozen inputs, matrix structure and
existing index alignment. **All 14 targeted tests passed.** The updated
`notebooks/05_experiments.ipynb` exposes all 40 refined evidence spans and the
50% coverage rule with its limitations. The notebook runs structural
validation with `require_reviewed=True`. Final CLI validation also checks the
39 existing indexes in read-only mode, without loading models or encoding.
Final validation passed: 20 questions, 40 references and 35,283 indexed vectors. Shorter evidence reduces length bias but does not guarantee semantic
coverage; subdivision changes the reference count and future Recall denominator.
No retrieval metric or experiment was computed.

Full controls, annotation review guidance and limitations are documented in
[the experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md).

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_experiments.py -v
.\.venv\Scripts\python.exe -m src.experiments validate --require-reviewed
.\.venv\Scripts\python.exe -m src.experiments validate --skip-indexes --require-reviewed
```

Both validation commands now require the recorded human approval.
`--skip-indexes` is available for structural checks only and does not certify
index correspondence. No Exercise 6 execution is included.

## Exercise 6 — Retrieval quality evaluation (completed)

The approved, frozen Ground Truth was reused unchanged. The 39 existing
IndexFlatIP indexes were evaluated in protocol order: **12 primary**, then
**27 complementary configurations**, each with the same 20 questions and K=5.
This produced **780 searches and 3,900 ranked results**. Only the queries were
encoded: one offline CPU call per model for 20 questions, reusing the resulting
60 normalized float32 vectors across the 13 indexes per model. No corpus
embedding or index was rebuilt.

Precision@5 counts relevant chunks; Recall@5 counts distinct covered reference
IDs; MRR averages the first relevant reciprocal rank over all questions,
including misses. Relevance uses the same document and at least 50% coverage
of an annotated source span, with exclusive end offsets. Chunk IDs serve only
for traceability. Reference length, subdivision, missing annotations and redundant
chunks can bias these measures; the threshold is not semantic proof.

On the primary matrix, **E5/S3** obtained Precision@5 **0.2800** and Recall@5
**0.9333**; **E5/P1** obtained the highest primary MRR, **0.8142**. Across all
39 configurations, BGE-M3/W4 and BGE-M3/S4 reached Recall@5 **0.9667**, and
BGE-M3/S2 reached MRR **0.8600**. These are descriptive maxima on the same small
question set, without independent testing or a claim of general superiority.

Saved outputs:

- `results/metrics/evaluation_results.csv`: 780 question/configuration rows.
- `results/metrics/evaluation_summary.csv`: 39 macro summaries.
- `results/metrics/retrieval_timings.csv`: three query-encoding timings and 39 search summaries.
- `results/evaluation_top5.json`: compact evidence trace with ranks, IDs, scores, source positions and covered references.
- `results/evaluation_provenance.json`: frozen signatures and artifact hashes.

Search timing surrounds only the FAISS call and excludes loading, query encoding,
metric calculation and file writes. Query encoding, diagnostic tokenization and
model loading are recorded separately. Single measurements in fixed order are
sensitive to caches and system load and do not establish timing causes.

`src/evaluation.py` rejects unapproved/stale inputs and validates ordered IDs,
normalized vectors, index provenance, trace scores, reference coverage and metric
bounds. Resume was checked with model loading/encoding and FAISS search disabled:
all saved files remained identical. **12 evaluation tests and 14 protocol tests
passed**; all 270 protected previous artifacts, including the Ground Truth,
remained byte-identical. The existing ignore rules exclude query vectors,
checkpoints, models and indexes; only lightweight results are versioned.

`notebooks/06_evaluation.ipynb` contains formulas, a worked example, all primary
results, complementary statistics, category comparisons, timings and limitations.
Its seven code cells were executed sequentially with the existing Python and
IPython, with real stdout and Markdown outputs saved. Jupyter kernel startup
encountered `PermissionError: [WinError 5] Access is denied` while securing its
connection file. The helper below avoids connection files and needs no install;
the notebook itself only reads saved results and never loads a model/index.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_evaluation.py -v
.\.venv\Scripts\python.exe -u -m src.evaluation run
.\.venv\Scripts\python.exe -m src.evaluation validate
.\.venv\Scripts\python.exe scripts/run_evaluation_notebook.py
```

`run` resumes compatible saved computations; `validate` performs no new encoding
or search. See [evaluation methodology](docs/EVALUATION_METHODOLOGY.md) for the
formulas, timing boundaries, provenance and limitations. No following exercise
or generated-answer evaluation is included.

## Exercise 7 — Analysis and interpretation (completed)

`src/analysis.py` validates and joins the five saved metric CSVs without loading
models, embedding arrays or FAISS. It checks all **39 unique configurations**,
**12 primary + 27 complementary experiments**, **780 question/configuration rows**,
metric bounds, model/configuration mappings, chunk counts, truncation rates,
vector sizes, macro aggregations and separate query/search timing stages.
Source CSVs remain byte-identical.

The fixed-factor comparisons use E5 for C3/W3/S3/P1, and S3 for the three models.
Full rankings, overlap contrasts (C2/C3, W2/W3, S2/S3), size comparisons, truncation
correlations and storage/encoding tradeoffs are saved in
`results/analysis/analysis_summary.json`. Size comparisons at zero overlap are
separated from changes that modify size and overlap together.

**E5/S3 (E08)** is a retrospective starting recommendation: Precision@5 **0.2800**,
Recall@5 **0.9333**, MRR **0.7683**, 693 chunks, **2.0303 MiB** of float32 vectors
and **0.1311 ms** mean FAISS search time. The recorded encoding time for its batch
of 20 queries is **0.8602 s**, a separate stage rather than per-query latency.
The rule prioritizes Recall, then Precision and MRR within the primary matrix;
it was not preregistered. BGE-M3/W4 and S4 have higher Recall, BGE-M3/S2 higher
MRR, and BGE-M3/S4 even has fewer vector bytes and a lower observed FAISS duration.
No configuration dominates all criteria, and no independent test validates the choice.

Overlap does not consistently improve quality. Pearson correlations between
truncation and Recall are +0.3331 for MiniLM, +0.1029 for E5, and -0.2254 when
all models are pooled. BGE-M3's coefficient is undefined because its truncation
rate is constant at zero. These descriptive associations are not causal effects.
Historical corpus encoding, batch query encoding and single-shot FAISS durations
are explicitly separated; timing variability is not assigned an unmeasured cause.

Five **300 dpi Matplotlib PNGs** are saved in `results/figures/`:
`recall_by_chunking.png`, `recall_by_embedding.png`, `quality_vs_latency.png`,
`primary_metrics.png`, and `truncation_vs_recall.png`. Their source hashes, code
hash and Matplotlib version are in `results/analysis/figure_manifest.json`.
Matplotlib 3.10.9 was installed manually by the user; no script installs anything
or uses Windows-specific graphics. The PNGs work in Jupyter and LaTeX.

`notebooks/07_analysis.ipynb` contains the real tables, all five embedded figures,
interpretations, protocol limitations and the conditional recommendation.
Its **nine code cells were executed** using the Python method from Exercise 6,
with Markdown and PNG output capture, avoiding the previously blocked Jupyter
connection file. The helper keeps notebook 06 as its default and accepts 07
explicitly. **All 12 analysis tests passed**, including real figure generation.
See [scientific findings](docs/ANALYSIS_FINDINGS.md) for complete reasoning.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m src.analysis --tables-only
.\.venv\Scripts\python.exe -m src.analysis
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_analysis.py -v
.\.venv\Scripts\python.exe scripts/run_evaluation_notebook.py --notebook 07_analysis
```

The analysis does not re-encode, search, change the Ground Truth, or implement
any following exercise. Without Matplotlib, CSV analysis remains available with
`--tables-only`; figures wait for manual installation.

## Exercise 8 — Gemini Free Tier generation and human review preparation

The complete academic report covers Exercises 1–8:
[LaTeX source](report/main.tex), [final PDF](report/DocuMind_Rapport_Final.pdf),
and [build and verification guide](report/README.md). The 54-page PDF includes
the GitHub repository link, authentic screenshots and all 20 archived answers.
Final local verification on 22 December 2026 passed all **177 tests offline**;
no API request, corpus encoding or index reconstruction was performed.

The [archived DocuMind generation evaluation](docs/GENERATION_EVALUATION.md) is
available in `notebooks/08_generation.ipynb` and `results/exercise8/`.
The main sample is explicitly pinned to the completed **Gemini v3 / E5 / S3 /
Top-3 batch of 20 questions**, independent of the active configuration. It contains
17 answers and 3 abstentions (85% answer rate), using 39,813 recorded tokens.
Seven assisted criteria, category summaries, four figures and saved evidence
are available. **Human validation remains pending**; assisted ratings are not
human approval. W2, W3, Top-10 and MMR evidence is reported separately, with missing
generation runs stated explicitly. No new API request or retrieval was run.

An isolated [adaptive retrieval experiment](docs/ADAPTIVE_RETRIEVAL_FINDINGS.md)
compares Top-3, Top-10 and Top-10 → MMR-3 (lambda=0.5) on Q17–Q19. It reuses
saved E5 question/chunk vectors and the S3 index without loading a model or
calling Gemini. Top-10 covers the required facts best in these three cases;
MMR increases vector diversity but loses essential evidence. Production remains
Top-3. Run `python -m src.adaptive_retrieval --show-passages`; full passages stay
local, while summary statistics and provenance are saved separately.

The sole LLM provider is **Gemini Developer API**, using the official
`google-genai==1.75.0` SDK and configured model **`gemini-3.5-flash-lite`**.
Google's [current pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)
lists free input/output for this model. Its availability to this specific project
was not tested live during the migration; saved responses are now evaluated above.
Use a Free Tier project in AI Studio, without enabling
billing. The API key alone cannot prove a project's billing tier; the SDK has no
parameter that forces free billing. There is no paid-provider/model fallback,
Vertex AI, external tool, grounding or server-side batch API.

Architecture: reference question → unchanged **local E5/S3, FAISS Top-3** →
structured French prompt → Gemini → strict citation validation → immediate JSON
save. Reference answers/annotations are never sent to the model. Citations must
use available `[S1]`–`[S3]` labels; exact context-insufficiency abstention remains
allowed. Syntax checks do not establish semantic faithfulness.

**Prompt v5** examines each part of a question and explicitly combines evidence
across passages into a cited synthesis. Abstention is reserved for an essential
fact missing from the entire context; external knowledge remains forbidden.
Version 5 explicitly requires complementary facts to be combined and forbids
abstention solely because those facts occur in separate passages.
E5/S3, Top-3 and citation validation are unchanged. Version, code and configuration
hashes create separate response and batch identities: v3/v4 responses, journals and
human reviews remain available unchanged and are never reused as v5 output.
`--resume` targets the current v5 identity. A future explicit `--live` run may
therefore generate new answers for questions already answered under v3 or v4.
No real generation was run to assess this prompt change; improved answer quality
has not been measured. See [versioning details](docs/GENERATION_GUIDE.md).
Validation: all **154 tests passed offline**. Tests verify that v3 and v4 caches
and journals are preserved and cannot be reused under the v5 identity.

Copy `.env.example` to `.env` only if the file does not exist, then replace its
placeholder once with your key. The loader reads only `GEMINI_API_KEY`, never
executes/interpolates the file, and gives an existing environment value precedence.
`.env` is ignored; no key, authentication header or raw HTTP error is saved.

New responses, journals, pacing state and blank review grids are under ignored
`results/generation/gemini/`. Previous-provider results stay archived unchanged
and are **never reused as Gemini output**. Cache identities bind provider, model,
prompt version, generation parameters, SDK, code, configuration and data hashes.
Only verified Gemini successes are resumed. No scores or answers are fabricated.

`configs/generation_rate_limits.json` defines **local conservative budgets**,
not verified account quotas: 5 RPM, 10,000 input TPM, 20 attempts/day and 13 s
minimum pacing; no assumed token/day limit. Confirm actual project limits in
[AI Studio](https://aistudio.google.com/rate-limit) and adjust these budgets.
HTTP 429 uses `Retry-After` / `google.rpc.RetryInfo`, exponential backoff and up to
3 attempts. Daily or zero-entitlement quotas stop immediately; unknown 429 stays
unknown. Network retries are disabled by default. Input-token reservations are
estimates, replaced by measured prompt usage when available. Timing separates
active API attempts from waiting; cached reads consume no API request.

The SDK was installed in the local environment for this migration. All **149
project tests passed**, including mocked SDK requests, credentials, citations,
quotas, cache and batch recovery. That migration used no real Gemini call. The notebook
now reads the archived v3 evaluation, with no automatic API/retrieval cell.
Historical human grids remain unchanged. Corpus, embeddings, indexes and previous
retrieval evaluations are unchanged.

```powershell
$env:PYTHONUTF8 = '1'
# Safe preview: local retrieval only, no LLM API.
.\.venv\Scripts\python.exe -m src.generation_batch --dry-run --limit 20 --resume
# User-triggered first reference answer, after configuring .env and checking Free Tier.
.\.venv\Scripts\python.exe -m src.generation_batch --live --limit 1 --resume
# User-triggered sequential lot; verified Gemini answers are reused.
.\.venv\Scripts\python.exe -m src.generation_batch --live --limit 20 --resume
# Unit tests without real API requests.
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

`--limit N` selects the first N questions, including cached answers. `--resume`
is required for an existing journal. Use a single batch process at a time.
See [generation](docs/GENERATION_GUIDE.md), [batch/review](docs/GENERATION_BATCH.md)
and [rate limiting](docs/RATE_LIMITING.md).

A reproducible academic benchmark comparing **four chunking techniques** and
**three embedding models** to evaluate retrieval quality with FAISS.

**Course project:** Master 2 ISI, FSSM · Alaoui Youssef · Academic year 2026–2027.

## Scope

Follow the eight exercises of the academic assignment. Implementations, model
choices, evaluation protocols, and metrics will be added as each exercise is
requested. Exercises 2–4 cover chunking, dense representations and exact
FAISS retrieval demonstrations; Exercise 5 defines the protocol and approved, frozen
annotations. Exercise 6 provides measured retrieval quality and timing results;
Exercise 7 interprets the saved results and recommends a conditional starting
configuration. Exercise 8 adds opt-in single-question and batch generation,
with offline tests and a blank human review grid; answer evaluation has not begun.

## Tools and setup

Planned stack: Python, VS Code, Jupyter, FAISS, and Sentence Transformers.
Python 3.11 is preferred. The initial local environment uses Python 3.10.3
because Python 3.11 is unavailable on this machine.

In PowerShell, activate the existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

Alternatively, use `.\.venv\Scripts\python.exe` directly. In VS Code, select
this executable as the Python interpreter. Exercise 3 uses the already installed
versions pinned in `requirements.txt`: torch 2.14.1+cpu, sentence-transformers
6.3.0, and numpy 2.2.6. Exercise 4 uses the already installed faiss-cpu 1.16.0.
The agent did not install dependencies.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/raw/` | Original source documents |
| `data/processed/` | Prepared text and chunks |
| `data/annotations/` | Evaluation queries and relevance annotations |
| `notebooks/` | Requested exploratory notebooks |
| `src/` | Reusable benchmark code |
| `configs/` | Experiment configurations |
| `tests/` | Relevant automated checks |
| `results/metrics/` | Measured retrieval metrics |
| `results/figures/` | Evaluation plots |
| `results/screenshots/` | Evidence for the academic report |
| `report/` | Report sources and deliverables |
| `docs/` | Project documentation |

## Working conventions

Implement only the requested exercise or task, keep code simple and modular,
and record actual measurements with their experiment settings. Never fabricate
results. Obtain approval before large downloads. Keep secrets, downloaded models,
large indexes, the academic assignment, and non-redistributable data out of Git.
Raw and processed data are ignored by default; track annotations only when their
redistribution is permitted. Do not commit or push without explicit authorization.

