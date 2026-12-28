# Architecture — Auditable RAG & Embedding Pipeline

## Current Baseline Architecture (Pre-Upgrade)

```mermaid
flowchart LR
    Docs["data/docs/* (.md, .html, .txt, .pdf)"] --> Parse["rag/ingest.py: parse()"]
    Parse --> Val["validate() (fail-closed)"]
    Val -->|invalid| Q["var/quarantine.jsonl"]
    Val -->|valid| Ver["load_corpus(): newest effective_date <= as_of"]
    Ver --> Chunk["chunk(): heading_v1"]
    Chunk --> Embed["rag/index.py: embed() hash256_v1"]
    Embed --> Idx["var/idx_<sha256>.json (immutable)"]
    Idx --> Eval["rag/evaluate.py: evaluate() + gate()"]
    Eval -->|pass| Alias["var/alias.json (atomic swap)"]
    Eval -->|fail| Block["promotion blocked (exit 1)"]
    Alias --> API["rag/server.py: /query, /feedback"]
    API --> Ret["rag/query.py: tenant+ACL filter -> BM25+dense -> RRF -> coverage rerank"]
    Ret --> Ans["Extractive sentence quote or abstain"]
    API --> Tel["rag/telemetry.py: HMAC log (var/telemetry.jsonl)"]
```

## Target Upgraded Architecture

```mermaid
flowchart LR
    Docs["Corpus (.md/.html/.txt/.pdf)"] --> Ingest["rag/ingest.py\nparse -> validate -> version -> chunk"]
    Ingest --> Quar["var/quarantine.jsonl"]
    Ingest --> Emb["rag/embeddings.py\nSentenceTransformer | OpenAI | local_hash256_v1\n+ batching + disk cache + dim/NaN validation"]
    Emb --> VS["rag/vector_store.py\nFAISS | Qdrant | NumpyVectorStore\n(versioned, persisted, SHA-256 verified)"]
    VS --> Gate["rag/evaluate.py + rag/faithfulness.py\nRecall@1/5/10, MRR, nDCG@5/10,\nFaithfulness, Citation Prec/Cov, Security"]
    Gate -->|pass| Ptr["rag/index.py: atomic alias + canary pointer\n(promote / canary / rollback without rebuild)"]
    Gate -->|fail| Audit["var/evals/ + audit log (blocked)"]
    Ptr --> Srv["rag/server.py\n/health, /ready, /metrics, /query, /feedback\nBearer auth, rate limit, timeouts, graceful shutdown"]
    Srv --> Pipe["rag/query.py + rag/rerank.py\nPre-filter (tenant+ACL+version+meta)\n-> BM25 + Dense -> RRF -> Reranker\n-> Dedup + Diversity + Token budget"]
    Pipe --> Gen["rag/llm.py\nOpenAI-compat | Anthropic | Ollama | Extractive\n+ Claim Citations + Conflict Detection + Abstention"]
    Gen --> Judge["rag/faithfulness.py\nNLI | LLM-as-Judge | Lexical Baseline"]
    Srv --> Obs["rag/telemetry.py + rag/logging_utils.py\nStructured JSON logs, stage latencies,\nasynchronous sampled eval, drift alerts"]
```

## Module Map

| Module | Responsibility |
|---|---|
| `rag/config.py` | Environment-based `Settings` (models, providers, thresholds, limits, timeouts) |
| `rag/logging_utils.py` | Structured JSON logging with automatic credential/content redaction |
| `rag/ingest.py` | Parsing (`.md`, `.html`, `.txt`, `.pdf`), fail-closed validation, version selection, heading chunking |
| `rag/embeddings.py` | Pluggable embedding providers (`SentenceTransformer`, `OpenAI`, local `hash256_v1`), batching, caching, dimension validation |
| `rag/vector_store.py` | Pluggable vector stores (`FAISS`, `Qdrant`, `NumpyVectorStore`), persistence, pre-filtered search |
| `rag/index.py` | Immutable content-hashed index lifecycle, atomic alias swap, blue/green & canary pointers, rollback, audit trail |
| `rag/rerank.py` | Pluggable rerankers (`CrossEncoder`, local `lexical_coverage_v1`), deduplication, diversity filtering, token-budget context assembly |
| `rag/llm.py` | Pluggable LLM providers (`OpenAI-compatible`, `Anthropic`, `Ollama`, explicit `extractive` baseline), retries, timeouts, claim-level citations, conflict handling |
| `rag/faithfulness.py` | Citation verification + pluggable groundedness judges (`NLI`, `LLM-as-Judge`, explicit `lexical_baseline`) |
| `rag/query.py` | End-to-end query orchestration with per-stage latency measurements |
| `rag/evaluate.py` | Full retrieval/generation/security metrics, versioned eval reports, configurable promotion gates |
| `rag/telemetry.py` | Privacy-preserving HMAC telemetry, per-stage latencies, sampled async eval, drift/alert checks |
| `rag/server.py` | Production-oriented HTTP server (`/health`, `/ready`, `/metrics`, `/query`, `/feedback`), auth, rate limiting, graceful shutdown |
| `rag/__main__.py` | CLI: `release`, `rollback`, `canary`, `promote`, `status`, `evaluate`, `serve`, `drift`, `alerts` |

## Security Boundaries

1. **Authentication**: Server-side bearer token map (`config/principals.json` or env), requiring strict `Bearer ` prefix and constant-time comparison (`hmac.compare_digest`). Client never supplies tenant or groups.
2. **Pre-filter enforcement**: `tenant_id`, `acl_tags`, `effective_date`, and caller-specified metadata filters are applied **before** BM25 IDF calculation, dense vector scoring, RRF, and reranking.
3. **Fail-closed ingestion**: Missing/invalid ACLs, bad dates, checksum mismatches, conflicting same-date versions, invalid embedding dimensions, and NaN/Inf vectors are rejected/quarantined.
4. **Integrity**: Index artifacts are content-addressed (`idx_<sha256[:16]>`) and verified on load, promote, and rollback. Atomic write (`tmp` + `fsync` + `os.replace`) prevents partial indices.
5. **Privacy**: Telemetry stores HMAC-hashed queries and chunk IDs only; raw document content, query text, Authorization headers, and API keys are never logged.

## Environment Constraints (Verified 2026-12-29)

- OS: Windows 11, Python 3.12.4, 4 logical CPUs, 8.31 GB RAM (0.83 GB available), **0.28 GB free disk**.
- Pre-installed: `numpy 1.26.4`, `scipy 1.14.0`, `scikit-learn 1.3.2`, `requests 2.32.3`, `psutil 7.2.2`, `PyYAML 6.0.2`.
- Not installed (and not installable locally due to 0.28 GB free disk / offline sandbox): `sentence-transformers`, `torch`, `transformers`, `faiss-cpu`, `qdrant-client`, `locust`, `k6`, `pdfplumber`.
- External LLM API keys: none configured in environment.
- Therefore, all external ML/DB/LLM integrations are implemented honestly as real, selectable backends with exact verification commands, while the default offline runtime uses `numpy`-backed vector search and clearly labeled local baseline algorithms (`hash256_v1`, `lexical_coverage_v1`, `extractive`, `lexical_baseline`) so the entire system runs, tests, and benchmarks end-to-end without fabrication.
