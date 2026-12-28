# Auditable RAG & Embedding Pipeline with Automated Evaluation

**Measurable, access-controlled, versioned retrieval infrastructure with evaluation-gated index promotion, canary rollouts, instant rollback, and reproducible latency/reliability benchmarks.**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%3E%3D1.26-013243?logo=numpy&logoColor=white)
![License: Not Specified](https://img.shields.io/badge/status-local%20verified-2ea44f)
![External ML: Optional](https://img.shields.io/badge/ML%20backends-optional%20pluggable-6f42c1)
![CI Workflow: Authored](https://img.shields.io/badge/CI-authored%20(unexecuted)-lightgrey)

> **Environment Transparency:** Local verification was executed offline on Windows 11 (Python 3.12.4, 4 logical CPUs, 8.31 GB RAM, 0.28 GB free disk, no LLM API keys). All benchmark and evaluation numbers in this README come from the **offline baseline pipeline** (`hash256_v1` + `numpy` + `lexical_coverage_v1` + `extractive_v1` + `lexical_baseline`). Real integrations for `sentence-transformers`, `faiss-cpu`, `Qdrant`, `CrossEncoder`, `NLI`, `OpenAI-compatible`, `Anthropic`, and `Ollama` are implemented as selectable backends but were **not live-tested** in this environment.

---

## Table of Contents

1. [Problem and Solution](#1-problem-and-solution)
2. [What This Project Demonstrates](#2-what-this-project-demonstrates)
3. [System Overview](#3-system-overview)
4. [Product Walkthrough](#4-product-walkthrough)
5. [Architecture](#5-architecture)
6. [Document Ingestion & Query Lifecycle](#6-document-ingestion--query-lifecycle)
7. [Key Engineering Decisions](#7-key-engineering-decisions)
8. [Data Layer](#8-data-layer)
9. [Tech Stack](#9-tech-stack)
10. [Security](#10-security)
11. [Testing](#11-testing)
12. [My Learnings](#12-my-learnings)
13. [Known Limitations and Roadmap](#13-known-limitations-and-roadmap)
14. [Contact](#14-contact)

---

## 1. Problem and Solution

### Why Conventional RAG Implementations Fail in Practice

Most demo RAG systems optimize for generating a plausible answer once. When operated as real infrastructure, they routinely break down across nine failure modes:

- **Unreliable document ingestion** — malformed front matter, missing metadata, or parser failures silently pollute the index or crash batch jobs.
- **Inconsistent chunking and embeddings** — changing chunk size, overlap, or embedding models without joint versioning mixes incompatible representations.
- **Poor retrieval quality** — dense-only similarity misses exact identifiers (error codes, policy numbers), while lexical-only search misses phrasing variance.
- **Missing metadata and access-control validation** — filtering after retrieval leaks restricted documents into top-k ranking or IDF statistics, and string-typed ACL tags silently split into characters.
- **Hallucinated answers** — generators extrapolate beyond retrieved evidence without an explicit abstention path.
- **Unverified citations** — displayed citations may reference wrong chunks, superseded versions, or claims absent from the quoted source.
- **No systematic evaluation before promotion** — new indices overwrite active traffic without regression checks across retrieval, grounding, and security.
- **No reliable rollback mechanism** — reverting a bad deployment requires rebuilding an entire index from scratch.
- **Lack of performance and reliability visibility** — no stage-level latency breakdown, burst-concurrency testing, or operational drift alerting.

### The Solution

This project treats RAG as **controlled, auditable retrieval infrastructure** rather than a thin chatbot wrapper. Every document is parsed, validated fail-closed, version-resolved by `effective_date`, chunked, content-hashed into an immutable index version, evaluated against a golden dataset spanning retrieval, generation, and security probes, and promoted only if configurable quality gates pass — with atomic canary routing, append-only audit logs, and zero-rebuild rollback.

---

## 2. What This Project Demonstrates

### Implemented and Executed Locally

- End-to-end RAG pipeline orchestration with full stage-level latency instrumentation (`rag/query.py`).
- Multi-format document ingestion (`.md`, `.html`, `.txt`, plus optional `.pdf`) with fail-closed validation, SHA-256 checksums, version precedence, and quarantine logging (`rag/ingest.py`).
- Content-addressed embedding cache, batching, and strict vector validation rejecting `NaN`, `Inf`, booleans, wrong dimensions, non-1D, and empty vectors (`rag/embeddings.py`).
- Vectorized hybrid retrieval combining **BM25 + dense NumPy inner-product scoring + Reciprocal Rank Fusion (`k=60`)** (`rag/query.py`, `rag/vector_store.py`).
- Strict **pre-retrieval** tenant, ACL, effective-date, and metadata filtering before IDF calculation and scoring.
- Reranking, exact/Jaccard context deduplication, per-document diversity caps, and token-budget-aware context assembly (`rag/rerank.py`).
- Extractive grounded baseline with claim-level citations, version/numeric conflict detection, citation verification, and explicit abstention (`rag/llm.py`, `rag/faithfulness.py`).
- Automated evaluation across retrieval, generation, and security metrics (`evals/golden.jsonl`, `evals/golden_v2.jsonl`, `evals/holdout.py`, `rag/evaluate.py`).
- Joint versioning of content, ACLs, dates, embedding model, chunking strategy, and index hashes (`rag/index.py`).
- Atomic alias swaps, deterministic hash-bucket canary routing, promotion blocking on regression, append-only `audit.jsonl`, and stack-based rollback without rebuilding.
- Reproducible latency profiling (`scripts/benchmark.py`) and 1,250-request live HTTP load/reliability testing (`tests/load/load_test.py`, `tests/reliability/test_reliability.py`).
- HTTP API observability (`/health`, `/ready`, `/metrics`), strict `Bearer ` authentication, per-token rate limiting (`429`), redacted structured JSON logs, HMAC telemetry, and drift/alert checks (`rag/server.py`, `rag/telemetry.py`, `rag/logging_utils.py`).

### Implemented as Selectable Integrations (Not Executed in Offline Environment)

- `SentenceTransformerEmbedder` (`rag/embeddings.py`) — requires `sentence-transformers` and model download.
- `CrossEncoderReranker` (`rag/rerank.py`) — requires `sentence-transformers`.
- `NLIJudge` and `LLMJudge` (`rag/faithfulness.py`) — require `sentence-transformers` or an active LLM provider.
- `FaissVectorStore` and `QdrantVectorStore` (`rag/vector_store.py`) — require `faiss-cpu` or a running Qdrant instance.
- `OpenAIEmbedder`, `OpenAICompatibleProvider`, `AnthropicProvider`, and `OllamaProvider` (`rag/embeddings.py`, `rag/llm.py`) — require API keys or a local Ollama server. *(Retry-on-503 behavior for `OpenAICompatibleProvider` was verified against a local stub HTTP test fixture.)*
- `pdfplumber` PDF parsing, `locust` load testing (`tests/load/locustfile.py`), `Dockerfile` build, `docker-compose.yml` startup, and GitHub Actions CI execution.

---

## 3. System Overview

The system separates **offline indexing**, **online serving**, and **evaluation-gated promotion** around immutable, content-hashed index artifacts.

```mermaid
flowchart TB
    subgraph ING["1. Ingestion & Indexing Path"]
        S["Document Sources (.md, .html, .txt, .pdf*)"] --> P["Parsing (rag/ingest.py)"]
        P --> V["Schema & Metadata Validation"]
        V -->|invalid| Q["Quarantine (var/quarantine.jsonl)"]
        V -->|valid| CDR["Canonical Document Records + Version Filter"]
        CDR --> CH["Chunking (heading_v1)"]
        CH --> EM["Embedding Generation + Cache + Validation"]
        EM --> VI["Immutable Vector Index (idx_sha256)"]
    end

    subgraph EVAL["2. Evaluation & Promotion Path"]
        GD["Golden Dataset (golden.jsonl / golden_v2.jsonl)"] --> RE["Retrieval Evaluation"]
        GD --> GE["Generation Evaluation"]
        GD --> SE["Security & Leakage Evaluation"]
        VI --> RE
        VI --> GE
        VI --> SE
        RE --> QG["Configurable Quality Gates"]
        GE --> QG
        SE --> QG
        QG -->|pass| PR["Atomic Alias / Canary Promotion"]
        QG -->|fail| BL["Promotion Blocked (exit 1)"]
        PR --> AL["Append-Only Audit Log (var/audit.jsonl)"]
        BL --> AL
    end

    subgraph QRY["3. Online Query Path"]
        UQ["User Query + Bearer Token"] --> AU["Auth + Rate Limit (rag/server.py)"]
        AU --> MF["Tenant / ACL / Metadata Pre-Filter"]
        MF --> HY["Dense Vector + BM25 Lexical"]
        HY --> RF["Reciprocal Rank Fusion (k=60)"]
        RF --> RR["Reranking (lexical_coverage_v1 / CrossEncoder*)"]
        RR --> CA["Dedup + Diversity + Token-Budget Assembly"]
        CA --> GN["Generation (extractive_v1 / LLM*)"]
        GN --> CV["Citation Verification & Conflict Check"]
        CV --> RS["Grounded Answer or Abstention"]
    end

    PR -.->|"active / canary pointer"| MF
```

*\*Optional external integrations implemented in code; not live-tested offline.*

### How the Three Paths Interact

1. **Ingestion** produces immutable index versions (`idx_<sha256[:16]>`) and isolates bad records in `var/quarantine.jsonl` without stopping valid documents.
2. **Evaluation** scores candidate indices against the same golden set as the currently active baseline. Promotion swaps `var/alias.json` atomically only when floors, regressions, and zero-leak checks all pass; failures leave traffic untouched and log `promotion_blocked`.
3. **Serving** resolves the active or canary index version via `resolve_version()`, runs tenant/ACL pre-filtering before any scoring or IDF computation, returns verified citations or explicit abstention, and emits privacy-preserving HMAC telemetry for drift monitoring and alerts.

---

## 4. Product Walkthrough

All commands below match the actual CLI in [rag/__main__.py](rag/__main__.py) and scripts in the repository.

### Installation & Environment Configuration

```bash
# Core runtime (verified locally; zero heavy ML downloads)
pip install -r requirements.txt

# Optional ML / vector-DB / PDF / load-test backends (~2+ GB free disk required)
pip install -r requirements-ml.txt

# Configure server-side principal token map (never commit secrets)
cp config/principals.example.json config/principals.json
export RAG_HMAC_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
```

### Generate the Reproducible 52-Case Corpus & Golden Set

```bash
python scripts/generate_eval_corpus.py
# Output: Wrote 18 docs to .../data/corpus_v2 and 52 cases to .../evals/golden_v2.jsonl
```

### Run Ingestion, Indexing, Golden Evaluation & Extended Release Gate

```bash
# Demo corpus (data/docs + evals/golden.jsonl)
python -m rag release --as-of 2026-12-29

# Full 52-case corpus with extended promotion gates
python -m rag release \
  --as-of 2026-12-29 \
  --docs data/corpus_v2 \
  --golden evals/golden_v2.jsonl \
  --extended-gate

# Re-evaluate an existing index without rebuilding
python -m rag evaluate --golden evals/golden_v2.jsonl --extended-gate

# Run un-tuned paraphrase holdout (baseline: 2/7 = 29%)
python -m evals.holdout
```

### Start the API & Query It

```bash
python -m rag serve --host 127.0.0.1 --port 8000
```

Example request:

```bash
curl -s http://127.0.0.1:8000/query \
  -H "Authorization: Bearer demo-eng-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "How long are audit logs retained?", "k": 5}'
```

Illustrative response structure *(exact field names match `rag/server.py` and `rag/query.py`)*:

```json
{
  "index_version_id": "idx_63bca6de11a8e21f",
  "embedding_model_v": "hash256_v1",
  "chunk_strategy_v": "heading_v1",
  "prompt_version": "grounded_v1",
  "llm_provider": "extractive",
  "llm_model": "extractive_v1",
  "evidence_score": 1.0,
  "context_tokens": 27,
  "conflicts": [],
  "abstained": false,
  "has_conflict": false,
  "uncertainty": "none",
  "answer": "Audit logs are retained for 365 days.",
  "citations": [
    {
      "chunk_id": "...",
      "doc_id": "rfc-retention",
      "source_uri": "demo://rfc/retention",
      "effective_date": "2026-03-01",
      "section": "Log retention",
      "checksum": "...",
      "span": [0, 108],
      "quote_parts": ["Audit logs are retained for 365 days."]
    }
  ],
  "timings_ms": {
    "filter_ms": 0.02,
    "bm25_ms": 0.14,
    "dense_ms": 0.21,
    "rrf_ms": 0.04,
    "rerank_ms": 0.05,
    "assembly_ms": 0.04,
    "retrieval_total_ms": 0.52,
    "generation_ms": 0.03,
    "total_ms": 0.56
  },
  "request_id": "...",
  "canary": false
}
```

### Status, Canary Promotion, Rollback, Audit, Telemetry & Alerts

```bash
python -m rag status                                    # active, history, canary
python -m rag audit                                     # append-only lifecycle events
python -m rag canary --version idx_<hash> --weight 0.1  # route 10% to candidate
python -m rag canary --weight 0                         # abort canary atomically
python -m rag promote --version idx_<hash>              # promote without rebuild
python -m rag rollback                                  # pop previous active index
python -m rag drift                                     # telemetry summary
python -m rag alerts                                    # degradation & stale-doc checks
```

### Benchmarks, Load & Reliability Tests

```bash
python -m unittest discover -s tests -t . -v
python -m unittest discover -s tests/reliability -t . -v
python scripts/benchmark.py
python tests/load/load_test.py

# Optional (requires `pip install locust`)
locust -f tests/load/locustfile.py --host=http://127.0.0.1:8000
```

---

## 5. Architecture

### Ingestion Layer

Implemented in [rag/ingest.py](rag/ingest.py):
- **Document parsing**: Markdown YAML-like front matter (`.md`), HTML `<meta>` tags with tag-safe script/style/title skipping (`.html`), sidecar `<file>.meta.json` (`.txt`, optional `.pdf` via `pdfplumber`).
- **Canonical document records**: Frozen `Document` dataclass containing `doc_id`, `tenant_id`, `acl_tags`, `effective_date`, `source_uri`, `text`, and SHA-256 `checksum`.
- **Metadata validation (fail-closed)**: Rejects missing required fields, non-list/empty/non-string `acl_tags`, short text (`< 20` chars), invalid ISO dates, and falsy or mismatched `checksum` values.
- **Document versioning**: Keeps only the newest `effective_date <= as_of` per `(tenant_id, doc_id)`. Future-dated records are held back until a later release; conflicting distinct versions sharing the exact same `effective_date` are quarantined as `CONFLICTING_SAME_DATE`.
- **Quarantine**: Invalid records are written to `var/quarantine.jsonl` with file path and structured failure reasons.
- **Chunking (`heading_v1`)**: Splits on Markdown headings (`#{1,6} `) and windows only oversize sections with configurable `max_chars` (default `900`) and `overlap` (default `120`). Heading context stays attached to each chunk.

### Embedding and Indexing Layer

Implemented in [rag/embeddings.py](rag/embeddings.py), [rag/vector_store.py](rag/vector_store.py), and [rag/index.py](rag/index.py):
- **Configurable embedding providers**: `hash256` (offline baseline), `sentence-transformers` (optional), and `openai` (optional OpenAI-compatible REST endpoint with retries and timeouts).
- **Embedding caching**: Thread-safe, content-addressed float32 disk cache keyed by `(model_id_hash, text_sha256)`.
- **Batch embedding & validation**: Encodes in configurable batches (`RAG_EMBEDDING_BATCH_SIZE=32`); `validate_vector()` rejects non-sequences, empty or non-1D arrays, booleans, non-numeric values, dimension mismatches, `NaN`, and `Inf`.
- **Vector index persistence & backends**:
  - `NumpyVectorStore` (default): float32 L2-normalized matrix (`vectors.f32` + SHA-256 `vector_meta.json`), scoring only `allowed_indices` via BLAS dot product.
  - `FaissVectorStore` (optional): `faiss.IndexFlatIP` with `IDSelectorArray` pre-filtered search and checksum-verified `index.faiss`.
  - `QdrantVectorStore` (optional): REST client creating cosine collections and enforcing `index_version`, `tenant_id`, `acl_tags`, and metadata filters via payload `must` clauses.
- **Index versioning & recovery**: Every index hashes the full serialized body (text, ACLs, dates, source URIs, embedding model, dimension, chunk strategy, backend, and chunking parameters) into `idx_<sha256[:16]>`. Atomic writes (`tmp` + `fsync` + `os.replace` with Windows `PermissionError` retry and `_ALIAS_LOCK`) prevent partial files. Multiple versions coexist on disk.

### Retrieval Layer

Implemented in [rag/query.py](rag/query.py) and [rag/rerank.py](rag/rerank.py):
- **Pre-filtering**: Applies `tenant_id`, `acl_tags`, `effective_date_lte`/`gte`, and caller metadata filters *before* BM25 IDF calculation, dense scoring, RRF, and reranking. Caller `metadata_filter` explicitly ignores `tenant_id` and `acl_tags` keys.
- **Dense + BM25 + RRF**: Scores BM25 over the authorized pool and dense similarity via the vector store, then fuses both ranked lists with Reciprocal Rank Fusion (`1 / (60 + rank)`).
- **Reranking**: `LexicalCoverageReranker` (default offline baseline: IDF coverage + phrase bonus + RRF tie-break) or optional `CrossEncoderReranker`.
- **Context assembly**: Exact normalized-text dedup, Jaccard near-duplicate filtering (`dedup_jaccard=0.90`), diversity cap (`max_chunks_per_doc=3`), and token-budget packing (`max_context_tokens=1200`, estimated at `ceil(len(text)/4)`).
- **Provenance preservation**: Every returned chunk preserves `doc_id`, `chunk_id`, `effective_date`, `source_uri`, `span`, `section`, `tenant_id`, `acl_tags`, `embedding_model_v`, and `chunk_strategy_v`.

### Generation Layer

Implemented in [rag/llm.py](rag/llm.py) and [rag/faithfulness.py](rag/faithfulness.py):
- **Configurable providers**: `ExtractiveProvider` (default offline baseline quoting top-overlap sentences), `OpenAICompatibleProvider`, `AnthropicProvider`, and `OllamaProvider` (all credentials via environment variables, JSON structured output, exponential-backoff retries on `429`/`5xx`/timeouts).
- **Claim-level citations & verification**: `verify_citations()` checks chunk existence, matching `doc_id`, quote substring membership in the cited chunk, citation precision, citation coverage, and unsupported claim rate.
- **Conflict detection**: `detect_conflicts()` flags multiple `effective_date` versions and conflicting numeric policy values sharing the same time unit across versions.
- **Explicit abstention**: Returns `abstained=true` with a deterministic abstention message whenever evidence coverage falls below `MIN_COVERAGE` (`0.6`) or no authorized chunks match.

### Evaluation Layer

Implemented in [rag/evaluate.py](rag/evaluate.py):
- Supports both `evals/golden.jsonl` (8 demo cases) and `evals/golden_v2.jsonl` (52 cases across 10 categories).
- Computes retrieval metrics (`recall_at_1`, `recall_at_5`, `recall_at_10`, `mrr`, `ndcg_at_5`, `ndcg_at_10`, retrieval latency p50/p95), generation metrics (`faithfulness`, `answer_relevance`, `citation_precision`, `citation_coverage`, `unsupported_claim_rate`, `abstention_accuracy`, `answerability_accuracy`), and security metrics (`cross_tenant_leak_rate`, `acl_violation_rate`, `unauthorized_doc_rate`, `leak_count`).
- Emits explicit warnings when dataset size is `< 50` cases or when faithfulness uses the non-semantic `lexical_baseline` proxy.
- Persists versioned evaluation reports under `var/evals/<version>_<ts>.json` and enforces configurable promotion gates (`FLOORS` and `EXTENDED_FLOORS`).

### Deployment and Observability

Implemented in [rag/server.py](rag/server.py), [rag/telemetry.py](rag/telemetry.py), [rag/logging_utils.py](rag/logging_utils.py), [Dockerfile](Dockerfile), and [docker-compose.yml](docker-compose.yml):
- **HTTP server**: `_RAGHTTPServer(ThreadingHTTPServer)` with `request_queue_size=128`, `daemon_threads=True`, socket timeouts, max payload enforcement (`10,000` bytes), and graceful `SIGINT`/`SIGTERM` shutdown.
- **Endpoints**: `GET /health`, `GET /ready` (`503` if no valid index), `GET /metrics`, `POST /query`, `POST /feedback`.
- **Auth & rate limiting**: Strict `Bearer ` prefix, constant-time `hmac.compare_digest` lookup, per-token token-bucket limiter returning `429` + `Retry-After`.
- **Telemetry & alerts**: Thread-safe append-only HMAC log (`var/telemetry.jsonl`) with per-stage latencies, index/model/prompt versions, canary flag, feedback, and asynchronous daemon-thread sampled evaluation. `check_alerts()` monitors abstention spikes, error-rate spikes, latency spikes, retrieval degradation, stale-document retrieval, and groundedness degradation.
- **Canary & blue/green**: Deterministic SHA-256 routing bucket across active and canary indices without rebuilding.

---

## 6. Document Ingestion & Query Lifecycle

### Document Lifecycle

`Source Document → Parsing → Schema Validation → Metadata Validation → Checksum Verification → Chunking → Embedding → Indexing → Index Validation → Evaluation → Promotion`

- **Failure handling**: Parser errors, missing metadata, invalid `acl_tags`, bad ISO dates, checksum mismatches, and conflicting same-date versions quarantine the record into `var/quarantine.jsonl` without corrupting valid documents.
- **Gate & rollback**: Invalid vectors raise `ValueError` during build; tampered index files raise `ValueError` on SHA-256 verification; failed golden/security gates log `promotion_blocked` and leave `var/alias.json` unchanged.

### Query Lifecycle

`Incoming Query → Authentication → Tenant Identification → ACL Filtering → Hybrid Retrieval → Reranking → Context Assembly → Grounded Generation → Citation Verification → Response`

- **Failure handling**: Missing/invalid `Bearer ` tokens return `401`; rate-limit exhaustion returns `429`; malformed JSON or parameters return `400`; missing active index returns `503`; upstream runtime failures return `502` and record an error metric; insufficient evidence triggers explicit abstention rather than guessing.

```mermaid
sequenceDiagram
    participant C as Client
    participant API as HTTP API (rag/server.py)
    participant IDX as Alias/Canary Registry
    participant RET as Retriever & Reranker
    participant GEN as Generator (Baseline/LLM)
    participant TEL as Telemetry & Audit

    C->>API: POST /query (Bearer token, question)
    API->>API: Constant-time auth + token-bucket rate limit
    alt Invalid token or rate limited
        API-->>C: 401 Unauthorized / 429 Too Many Requests
    end
    API->>IDX: resolve_version(hmac(question))
    IDX-->>API: active or canary idx_version
    API->>RET: Pre-filter (tenant, ACL, metadata) -> BM25 + dense -> RRF -> rerank -> assemble
    alt Evidence coverage < MIN_COVERAGE
        RET-->>API: empty/low coverage
        API->>TEL: log_query(abstained=true, stage timings)
        API-->>C: 200 OK (abstained=true, citations=[])
    else Sufficient evidence
        RET-->>API: ranked chunks + conflicts + timings_ms
        API->>GEN: generate(question, hits, conflicts)
        GEN-->>API: answer + claims + citations
        API->>TEL: log_query(abstained=false, stage timings) + optional async sample eval
        API-->>C: 200 OK (answer, citations, conflicts, timings_ms, request_id)
    end
```

---

## 7. Key Engineering Decisions

| Decision | Reasoning & Trade-off |
|---|---|
| **Hybrid retrieval (BM25 + dense) instead of dense-only** | Exact identifiers (`ERR_CONN_RESET`, policy numbers, SKUs) frequently break semantic embeddings; BM25 anchors exact matches while dense search covers lexical variation. Trade-off: two scoring passes and higher CPU cost in unindexed Python BM25. |
| **Joint versioning of embedding model and chunking config** | Changing chunk size, overlap, or embedding model invalidates cross-version similarity comparisons. Hashing all parameters together into `idx_<sha256[:16]>` prevents silent mixing at the cost of storing separate index artifacts. |
| **Immutable index versions** | Content-addressed files enable SHA-256 tamper verification, reproducible evaluations, side-by-side coexistence, canary routing, and instant rollback without rebuilding. Trade-off: higher disk usage until old indices are pruned. |
| **Metadata and ACL filtering before retrieval** | Filtering after scoring leaks restricted documents into top-k slots and pollutes BM25 IDF statistics. Pre-filtering narrows the candidate pool first and ignores `tenant_id`/`acl_tags` inside caller metadata filters. |
| **Reciprocal Rank Fusion (`k=60`)** | BM25 and cosine similarity have incompatible scales and distributions. RRF fuses ranks without score calibration tuning. Trade-off: ignores raw score magnitude differences between hits. |
| **Separate reranking stage** | Bi-encoders/BM25 are fast for candidate generation; cross-encoders capture fine-grained query-passage interaction over a small candidate set (`candidate_k=20`). |
| **Separate retrieval and generation evaluation** | End-to-end answer scores hide whether failures came from missed retrieval or hallucinated synthesis. Splitting metrics localizes regressions quickly. |
| **Claim-level citations and verification** | Displaying chunk links without verifying quote membership and claim coverage creates false confidence. Claim-level checks expose unsupported statements directly. |
| **Explicit abstention** | An accurate "I cannot confirm this" is safer than an invented policy value. Abstention thresholds require calibration per corpus (and can over-abstain on mismatched phrasing, as seen in `evals/holdout.py` and `cv-outdated-backup`). |
| **Blocking index promotion on regressions** | Absolute floors alone can miss subtle drops on strong corpora; re-scoring candidate and active baseline on the exact same golden set blocks regressions automatically. |
| **Append-only audit logs** | Recording `promote`, `rollback`, `set_canary`, `clear_canary`, and `promotion_blocked` events establishes an auditable change trail independent of application logs. |
| **Separating retrieval-only from end-to-end latency** | External LLM generation dominates end-to-end latency (seconds), hiding retrieval regressions (milliseconds). Measuring each stage separately prevents blind spots. |

---

## 8. Data Layer

This repository does **not** require an external database for local operation. Persistence uses atomic, checksum-verified files under `var/` (with optional Qdrant and FAISS backends).

| Record / Artifact | Location | Key Fields |
|---|---|---|
| **Canonical Document** | In-memory (`Document` dataclass) | `doc_id`, `tenant_id`, `acl_tags`, `effective_date`, `source_uri`, `text`, `checksum` |
| **Chunk Record** | `var/idx_<hash>.json` | `chunk_id`, `doc_id`, `tenant_id`, `acl_tags`, `effective_date`, `source_uri`, `section`, `span`, `checksum`, `text`, `vector`, `embedding_model_v`, `chunk_strategy_v` |
| **Vector Matrix** | `var/idx_<hash>_vs/vectors.f32` + `vector_meta.json` | float32 normalized matrix, `backend`, `count`, `dim`, `sha256` |
| **Embedding Cache** | `var/embed_cache/<model_hash>/<prefix>/<sha256>.f32` | Content-addressed float32 vectors |
| **Alias / Canary Pointer** | `var/alias.json` | `active`, `history[]`, `canary: {version, weight}` |
| **Quarantine Log** | `var/quarantine.jsonl` | `file`, `reasons[]` |
| **Evaluation Reports** | `var/report.json`, `var/evals/<ver>_<ts>.json` | `candidate`, `metrics`, `detail`, `promoted`, `reasons` |
| **Audit Log** | `var/audit.jsonl` | `ts`, `event`, `version`, `previous`, `actor`, `reason` |
| **Telemetry Log** | `var/telemetry.jsonl` | `request_id`, `ts`, `tenant`, `query_hmac`, `chunk_ids`, stage latencies, `index`, `embedding_model`, `prompt_version`, `abstained`, `canary`, `error`, `feedback`, `sample_eval` |

```mermaid
erDiagram
    DOCUMENT ||--o{ CHUNK : "splits into (heading_v1)"
    INDEX_VERSION ||--o{ CHUNK : "contains (immutable)"
    INDEX_VERSION ||--|| VECTOR_STORE : "persists as (.f32 / .faiss)"
    INDEX_VERSION ||--o{ EVAL_REPORT : "evaluated by"
    ALIAS_REGISTRY }o--|| INDEX_VERSION : "active / history / canary"
    ALIAS_REGISTRY ||--o{ AUDIT_EVENT : "records transitions"
    INDEX_VERSION ||--o{ TELEMETRY_EVENT : "served queries"

    DOCUMENT {
        string tenant_id PK
        string doc_id PK
        string effective_date
        string[] acl_tags
        string checksum
        string source_uri
    }
    CHUNK {
        string chunk_id PK
        string doc_id FK
        string tenant_id
        string[] acl_tags
        string embedding_model_v
        string chunk_strategy_v
        int[] span
    }
    INDEX_VERSION {
        string version PK
        string embedding_model_v
        int embedding_dim
        string chunk_strategy_v
        string vector_backend
        int max_chars
        int overlap
    }
```

**Identity & boundary enforcement**: `chunk_id` hashes `[tenant_id, doc_id, checksum, CHUNK_STRATEGY, max_chars, overlap, chunk_index]`, preventing cross-tenant ID collisions. Document precedence groups by `(tenant_id, doc_id)` and keeps only the latest `effective_date <= as_of`. Every query checks `tenant_id == caller_tenant` and `set(acl_tags) & set(caller_groups)` before scoring.

---

## 9. Tech Stack

| Category | Active / Verified Locally | Optional / Selectable Integrations (Not Executed Offline) |
|---|---|---|
| **Core implementation** | Python 3.12 stdlib (`http.server`, `hashlib`, `hmac`, `html.parser`, `json`, `threading`), `numpy >= 1.26` | `pdfplumber >= 0.11` (PDF parsing) |
| **Embeddings & reranking** | `hash256_v1` (character-trigram baseline), `lexical_coverage_v1` reranker | `sentence-transformers >= 3.0` (`SentenceTransformerEmbedder`, `CrossEncoderReranker`), OpenAI-compatible embeddings API |
| **Vector databases** | `NumpyVectorStore` (float32 BLAS inner product + SHA-256 manifest) | `faiss-cpu >= 1.8` (`FaissVectorStore`), `qdrant-client` / Qdrant REST (`QdrantVectorStore`) |
| **LLM providers & judges** | `extractive_v1` (non-LLM sentence quoting baseline), `lexical_baseline` evaluation judge | `OpenAICompatibleProvider`, `AnthropicProvider`, `OllamaProvider`, `NLIJudge` (`cross-encoder/nli-deberta-v3-small`), `LLMJudge` |
| **API and deployment** | `_RAGHTTPServer` (`ThreadingHTTPServer` subclass), structured JSON logs | `Dockerfile`, `docker-compose.yml` (with optional `qdrant` & `ollama` profiles) — syntax checked, not built/started |
| **Evaluation and benchmarking** | Custom evaluator (`rag/evaluate.py`), `scripts/benchmark.py`, `psutil >= 5.9` | `locust >= 2.29` (`tests/load/locustfile.py`) |
| **Testing and CI** | Python `unittest`, custom multi-threaded load test (`tests/load/load_test.py`) | `.github/workflows/rag-gate.yml` — YAML validated, not executed on GitHub Actions |

---

## 10. Security

### Controls Implemented

- **Tenant isolation & ACL enforcement**: `tenant_id` and `groups` come exclusively from the server-side principal map (`config/principals.json`), never from client request bodies.
- **Metadata pre-filtering**: Tenant, ACL, and date filters run *before* BM25 IDF calculation, dense vector scoring, RRF, and reranking. Caller-supplied `metadata_filter` cannot override `tenant_id` or `acl_tags`.
- **Fail-closed group validation**: Non-collection `groups` values (such as a raw string `"eng"`) return empty results instead of iterating characters.
- **Strict Bearer authentication**: Rejects headers lacking the exact `Bearer ` prefix; compares tokens using `hmac.compare_digest` (constant-time).
- **Rate limiting**: Thread-safe per-token token-bucket limiter returns HTTP `429` with `Retry-After`.
- **Input validation**: Enforces payload size bounds (`max_body_bytes=10,000`), JSON object structure, non-empty string questions, bounded `k` (`1..50`), and boolean feedback flags.
- **Invalid embedding rejection**: `validate_vector()` rejects `NaN`, `Infinity`, boolean values, wrong dimensions, non-1D arrays, and empty vectors.
- **Secret redaction & telemetry privacy**: `rag/logging_utils.py` redacts `authorization`, `api_key`, `token`, `secret`, `password`, `hmac_key`, `question`, `raw_text`, `text`, `content`, and `document`. Telemetry stores HMAC-SHA256 query hashes and chunk IDs only — no raw queries or document text.
- **Version-aware retrieval & safe promotion**: Tampered JSON or vector store files fail SHA-256 verification on load, promote, and rollback. *Operational warning*: rolling back restores older ACLs and deleted documents; do not roll back past a security revocation without re-releasing.

### Security Test Results

Verified against `evals/golden_v2.jsonl` (52 cases, 440 retrieved chunks checked) and `tests/reliability/test_reliability.py`:

| Security Test | Result |
|---|---:|
| Cross-tenant leakage | `0 / 440` |
| ACL violations | `0 / 440` |
| Unauthorized document retrieval | `0 / 440` |
| Malformed ingestion rejection | `100%` |
| Invalid embedding rejection | `100%` |

*Scope disclosure*: Zero leakage was observed in the tested cases (440 chunk inspections across 5 cross-tenant probes, 5 ACL probes, and 2 quarantined-document probes). Finite testing does **not** provide a mathematical guarantee of security against untested attack vectors.

Malformed embedding cases explicitly tested and rejected: `NaN`, `Infinity`, boolean values (`[True, False]`), wrong dimensions, non-1D vectors (`[[1.0]]`), non-sequence input (`"abc"`), and empty vectors (`[]`).

---

## 11. Testing

Raw artifacts cross-checked for every figure below:
- [benchmarks/results/benchmark_results.json](benchmarks/results/benchmark_results.json)
- [benchmarks/results/benchmark_stages.csv](benchmarks/results/benchmark_stages.csv)
- [benchmarks/results/load_test_results.json](benchmarks/results/load_test_results.json)
- [evals/golden_v2.jsonl](evals/golden_v2.jsonl)

### A. Unit and Integration Testing

Coverage categories: ACL/schema validation, HTML script-tag skipping, checksum verification, tenant-scoped chunk IDs, content-hash versioning, version precedence, tenant/ACL isolation, promotion gate math, rollback stack & tamper detection, API auth/redaction, embedding cache, vector store persistence/tamper, canary routing & audit log, context dedup/diversity/budget, conflict detection, citation verification, HTTP 503 retry stub fixture, telemetry alerts & redaction, and health/readiness/metrics endpoints.

| Suite / Check | Result |
|---|---|
| `python -m unittest discover -s tests -t . -v` *(includes `tests/reliability`)* | **22/22 passing** (`3.137s`) |
| `python -m unittest discover -s tests/reliability -t . -v` | **12/12 passing** (`1.822s`) |
| `python -m rag release --docs data/corpus_v2 --golden evals/golden_v2.jsonl --extended-gate --as-of 2026-12-29` | **exit code 0** (`idx_428786eabaa19072`) |
| Golden dataset (`evals/golden_v2.jsonl`) | **52 cases** (33 answerable, 19 unanswerable/probes) |
| Active documents (`data/corpus_v2/`) | **14** (2 superseded v1 docs excluded) |
| Quarantined malformed documents (`data/corpus_v2/`) | **2** (`bad-date.md`, `bad-missing-acl.md`) |

*Code coverage percentage has not been measured and is not reported.*

### B. Retrieval Evaluation

Measured on `evals/golden_v2.jsonl` (52 cases, 14 active docs, offline `hash256_v1` + `numpy` + BM25 + RRF + `lexical_coverage_v1`):

| Metric | Actual |
|---|---:|
| Recall@1 | `1.000` |
| Recall@5 | `1.000` |
| Recall@10 | `1.000` |
| MRR | `1.000` |
| nDCG@5 | `1.000` |
| nDCG@10 | `1.000` |

*Limitation*: These scores come from the synthetic 52-case `golden_v2.jsonl` and offline lexical-leaning baseline. Generalization is significantly lower on unseen paraphrases — the un-tuned [evals/holdout.py](evals/holdout.py) check scores **`2/7 = 29%`** because `hash256_v1` lacks semantic understanding.

### C. Generation Evaluation

Measured on `evals/golden_v2.jsonl` using offline `extractive_v1` generation and the `lexical_baseline` judge:

| Metric | Actual |
|---|---:|
| Faithfulness | `0.9697` |
| Answer relevance | `0.9697` |
| Citation precision | `0.9697` |
| Citation coverage | `0.9697` |
| Unsupported claim rate | `0.0303` |
| Abstention accuracy | `1.000` |
| Answerability accuracy | `0.9808` |

*Important*: These are **offline baseline/proxy measurements** — `extractive_v1` quotes source sentences and `lexical_baseline` checks lexical overlap. They are **not** semantic LLM-as-a-judge or NLI benchmark results.

- **Single failed golden case**: `cv-outdated-backup` — asked whether PostgreSQL backups run every `12` hours with `14` days retention (superseded v1 values). Because those outdated numbers do not appear in `backup-v2.md`, evidence coverage fell below `MIN_COVERAGE` (`0.6`) and the pipeline abstained rather than citing v2.

### D. Latency and Performance Benchmarking

Executed via `scripts/benchmark.py` (`total_duration_s: 36.27s`; Windows 11, 4 logical CPUs, 8.31 GB RAM, 0.51 GB free during run).

**Retrieval benchmark across corpus sizes (80 warm queries, top-k = 5):**

| Corpus | Cold Start | Retrieval p50 | Retrieval p95 | Retrieval p99 | QPS |
|---|---:|---:|---:|---:|---:|
| 50 docs | 30.49 ms | 3.49 ms | 8.59 ms | 17.05 ms | 225.78 |
| 200 docs | 15.41 ms | 9.56 ms | 15.14 ms | 18.77 ms | 97.98 |
| 500 docs | 24.13 ms | 19.12 ms | 29.93 ms | 96.52 ms | 48.69 |

**HTTP concurrency benchmark (200 synthetic docs, 100 requests per level):**

| Concurrency | RPS | p50 | p95 | Error Rate |
|---|---:|---:|---:|---:|
| 1 | 33.23 | 27.5 ms | 45.5 ms | 0% |
| 5 | 48.21 | 100.3 ms | 143.9 ms | 0% |
| 10 | 51.23 | 150.1 ms | 396.8 ms | 0% |
| 25 | 38.31 | 445.4 ms | 664.5 ms | 0% |

*Backlog fix impact*: Before subclassing `ThreadingHTTPServer` with `request_queue_size=128`, Python's default backlog of `5` caused **4% timeout errors at concurrency 10** (`10.71s`) and **19% timeout errors at concurrency 25** (`10.39s`). Raising the listen backlog reduced both to **0%**. Note that at concurrency 25 on 200 docs, p95 (`664.5 ms`) exceeds the `500 ms` non-LLM API target due to single-process GIL contention and synchronous log writes.

### E. Stage-wise Latency Breakdown

500-document warm benchmark (500 chunks, 80 warm queries, top-k = 5, offline pipeline):

| Stage | p50 | p95 | p99 |
|---|---:|---:|---:|
| Parse + validate | 2.62 ms/doc | 25.15 ms/doc | 58.98 ms/doc |
| Chunking | 0.01 ms/doc | 0.02 ms/doc | 0.06 ms/doc |
| Embedding (`hash256_v1`, uncached) | 0.36 ms/chunk | 0.36 ms/chunk | 0.36 ms/chunk |
| BM25 | 15.29 ms | 24.21 ms | 80.46 ms |
| Dense retrieval (`numpy`) | 0.85 ms | 2.00 ms | 2.73 ms |
| RRF (`k=60`) | 1.09 ms | 2.11 ms | 5.07 ms |
| Reranking (`lexical_coverage_v1`) | 0.52 ms | 1.09 ms | 4.64 ms |
| Context assembly | 0.72 ms | 1.82 ms | 12.14 ms |
| Total retrieval | 19.12 ms | 29.93 ms | 96.52 ms |
| End-to-end offline | 19.5 ms | 30.4 ms | 97.1 ms |

*(Index build + persist over 3 reps at 500 docs: p50 `774.56 ms`, p95 `912.83 ms`. Generation uses `extractive_v1` — p50 `0.00 ms`, p95 `0.09 ms`, p99 `0.24 ms` — **not** LLM generation.)*

### F. Load and Reliability Testing

Executed via `tests/load/load_test.py` against `data/corpus_v2` (14 active docs, which explains higher RPS than the 200-doc concurrency benchmark above).

- **Total normal requests**: `1,250`
- **Successful requests**: `1,250`
- **Success rate**: `100%`
- **Unexpected error rate**: `0%`

| Test | Result |
|---|---|
| Sustained concurrency 10 (300 reqs) | `112.53 RPS` (p50 `71.93 ms`, p95 `179.17 ms`) |
| Sustained concurrency 25 (400 reqs) | `110.30 RPS` (p50 `204.26 ms`, p95 `375.08 ms`, p99 `417.14 ms`) |
| Concurrent index-build burst (250 reqs, c=25) | `250/250` successful (`96.50 RPS`) |
| Index promotion during burst (`idx_0773729cf4aa7e2a`) | `369.04 ms` (zero failed queries after `_ALIAS_LOCK` + retry fix) |
| Burst p95 | `411.15 ms` |

- **Process memory RSS**: `40.51 MB → 50.02 MB` (`+9.51 MB`; CPU: `5.828s` user / `6.266s` system).
- **Defensive endpoint checks**: blank question `400`, missing question `400`, invalid token `401`, unknown path `404`, rate limiter `[200, 200, 200, 429, 429, 429, 429, 429, 429, 429]`, `GET /health` `200`, `GET /ready` `200` (`503` before promotion).

*Disclaimer*: This represents **local test reliability** over 1,250 requests in ~14 seconds, **not** a production availability SLA.

### G. Adversarial and Failure Testing

Verified scenarios with repository evidence:
- Cross-tenant retrieval attempts (`golden_v2.jsonl`: 5 cases, `0 / 440` leaks).
- Unauthorized ACL access attempts (`golden_v2.jsonl`: 5 cases, `0 / 440` violations; string `groups="eng"` fails closed in `test_isolation`).
- Malformed document ingestion (`data/docs/bad.md`, `bad-missing-acl.md`, `bad-date.md`, falsy/mismatched checksums, stray `</script>` closing tags).
- Invalid embedding vectors (`NaN`, `Inf`, booleans, wrong dim, non-1D, non-sequence, empty).
- Authentication failures (missing `Bearer ` prefix and invalid tokens -> `401`).
- Rate-limit violations (token bucket exhaustion -> `429` + `Retry-After`).
- Index interruption and rollback (stray `.tmp` files ignored, SHA-256 tamper rejection on both JSON and `.f32` vector store, stack rollback semantics).
- Concurrent index build/promotion and retrieval under burst traffic (fixed Windows `WinError 5` race).
- Simulated upstream HTTP `503` retry recovery against a local stub LLM fixture.

*Not yet tested (future testing)*: prompt-injection payloads against a live LLM, live Qdrant/FAISS crash recovery, multi-process concurrent writers, sustained multi-hour soak testing, and network-partition chaos tests.

---

## 12. My Learnings

- **Retrieval quality cannot be judged by plausible answer generation.** Keeping `evals/holdout.py` un-tuned made the gap obvious immediately: `golden_v2.jsonl` passed at `1.000` recall while unseen paraphrases scored `2/7` under `hash256_v1`.
- **Hybrid retrieval reshaped how I think about scoring order.** Combining BM25 and dense vectors with RRF worked cleanly without fragile score scaling, and profiling showed BM25 tokenization (`15.29 ms` p50 at 500 docs) — not NumPy vector math (`0.85 ms`) — is the real bottleneck here.
- **Jointly versioning embeddings and chunking eliminates silent drift.** Hashing text, ACLs, dates, model ID, dimension, and chunking settings into one immutable version made index comparison and rollback unambiguous.
- **ACL boundaries must be enforced independently of caller filters.** Auditing the server caught that `.removeprefix("Bearer ")` silently accepted unprefixed tokens, and passing `groups="eng"` could have iterated characters if unguarded.
- **Citations need verification, not trust.** Checking chunk existence, `doc_id` consistency, and quote membership caught edge cases that plain substring existence ignores — and reinforced why semantic NLI/LLM judges still matter.
- **Abstention is a feature, not a bug.** Seeing `cv-outdated-backup` abstain on superseded `12`/`14` values showed the trade-off between strict coverage thresholds and handling questions that reference obsolete policies.
- **Latency profiling and concurrency testing exposed real server bugs.** Unit tests never caught `ThreadingHTTPServer`'s default `request_queue_size=5` dropping `4%–19%` of burst requests or Windows throwing `WinError 5` when promoting `alias.json` mid-read; running real benchmarks and a 1,250-request load test surfaced both immediately.
- **Promotion gates and rollback turn RAG into operable software.** Re-scoring both candidate and active baseline on the same golden set made regressions impossible to miss, while atomic alias pointers made rollback instantaneous.
- **Measured performance must stay separate from assumed performance.** Reporting offline baseline numbers honestly alongside exact blockers is far more useful than projecting unmeasured LLM or neural-model latencies.

---

## 13. Known Limitations and Roadmap

### Current Constraints

- `SentenceTransformerEmbedder` was not executed in the current environment (`0.28 GB` free disk, offline sandbox).
- `CrossEncoderReranker` was not live-tested.
- `NLIJudge` and `LLMJudge` were not live-tested.
- `FaissVectorStore` and `QdrantVectorStore` were not live-tested.
- `OpenAI`, `Anthropic`, and `Ollama` providers were not live-tested (only retry logic via stub HTTP fixture).
- Real LLM end-to-end latency was not benchmarked.
- Docker image build and Docker Compose startup were not fully verified (YAML syntax only).
- GitHub Actions workflow execution was not verified (YAML syntax only).
- Kubernetes manifests and cloud infrastructure as code are not implemented.
- TLS termination is not implemented (requires reverse proxy / ingress).
- Pre-tokenized BM25 / inverted-index optimization remains unimplemented.

### Roadmap

**Short term**
- Validate `sentence-transformers` semantic embeddings on `evals/holdout.py` and `evals/golden_v2.jsonl`.
- Validate `CrossEncoderReranker` latency and quality trade-offs.
- Validate real LLM generation with `OpenAI`/`Anthropic`/`Ollama` and record true end-to-end latency.
- Run `NLIJudge` and `LLMJudge` faithfulness evaluations against adversarial hallucination cases.

**Medium term**
- Validate `FaissVectorStore` and `QdrantVectorStore` under larger corpora (`10k–100k` chunks) and pre-tokenize BM25 postings.
- Execute Docker image build and Docker Compose integration tests (including Qdrant/Ollama profiles).
- Add richer load and failure-injection tests (soak tests, external store restarts, prompt injection).
- Connect `/metrics` and `telemetry.jsonl` alerts to Prometheus/Grafana or equivalent monitoring.

**Long term**
- Kubernetes deployment manifests with horizontal autoscaling.
- Cloud infrastructure automation (Terraform / IaC).
- TLS ingress and external IdP/OIDC token verification.
- Multi-node scaling and distributed lock coordination for concurrent release pipelines.
- Continuous online quality monitoring with reviewed human feedback loops.

---

## 14. Contact

No author email address, GitHub profile URL, or social links are stored in this repository. For questions, bug reports, or contributions, use the repository's issue tracker and pull requests.

Supporting documentation:
- [docs/architecture.md](docs/architecture.md)
- [docs/implementation_status.md](docs/implementation_status.md)
- [docs/upgrade_plan.md](docs/upgrade_plan.md)
- [docs/performance_report.md](docs/performance_report.md)
- [docs/reliability_report.md](docs/reliability_report.md)
- [docs/deployment.md](docs/deployment.md)
