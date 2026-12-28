# Implementation Status & Gap Analysis

Baseline audit date: `2026-12-29` (after initial bug-fix audit passing 10/10 unit tests).

## Existing Repository Inventory

| File | Current Role | Status | Gaps vs Target Spec |
|---|---|---|---|
| `rag/ingest.py` | `.md`/`.html`/`.txt`/`.pdf` parsing, fail-closed validation, version selection, heading chunking | Working | Missing timing instrumentation; metadata fields preserved well; `pdfplumber` optional/not installed |
| `rag/index.py` | `hash256_v1` trigram hashing, JSON index persistence, SHA-256 tamper check, atomic alias swap, stack rollback | Working (baseline) | No pluggable semantic embeddings; no batch/cache/dim validation; no FAISS/Qdrant/NumPy vector store; no canary routing; no promotion audit log |
| `rag/query.py` | ACL/tenant pre-filter, Python BM25 + brute-force dot product, RRF (k=60), coverage rerank, extractive quote | Working (baseline) | No neural reranker; no deduplication/diversity; no token-budget context assembly; no LLM generation; no conflict detection; no per-stage timing |
| `rag/evaluate.py` | Golden-set metrics (`recall@5`, `mrr`, `ndcg@5`, `faithfulness`, `answer_relevance`, `citation_accuracy`, `abstention_accuracy`, `leak_count`), gate | Working (baseline) | Missing `recall@1/10`, `ndcg@10`, `citation_precision/coverage`, `unsupported_claim_rate`, `answerability_accuracy`, detailed security rates, latency, versioned report archive, dataset-size caveat |
| `rag/server.py` | `ThreadingHTTPServer` with `/query`, `/feedback`, strict `Bearer ` auth | Working (minimal) | Missing `/health`, `/ready`, `/metrics`, rate limiting, timeouts, constant-time auth, structured logs, graceful shutdown, canary routing |
| `rag/telemetry.py` | HMAC query log, feedback log, basic `summarize()` | Working (minimal) | Missing per-stage latencies, model/prompt versions, stale doc tracking, sampled judge hook, drift/alert detection |
| `rag/__main__.py` | CLI for `release`, `rollback`, `status`, `serve`, `drift` | Working (minimal) | Missing `canary`, `promote`, `evaluate`, `alerts`, config-driven env settings |
| `evals/golden.jsonl` | 8 demo cases (5 answerable, 3 probes) | Working (tiny) | Too small for statistical confidence; missing multi-hop, conflicting versions, outdated info, metadata-filtered, long-context, multi-chunk categories |
| `evals/holdout.py` | 7 paraphrase cases (2/7 baseline) | Working | Intentionally preserved as un-tuned holdout |
| `tests/test_rag.py` | 10 unit/API tests | Passing | Needs integration, security, failure-injection, reliability, and load tests |
| `Dockerfile` | Single-stage `python:3.12-slim`, non-root user | Present (untested) | Missing `HEALTHCHECK`, `requirements.txt`, compose stack |
| `.github/workflows/rag-gate.yml` | Runs unittest + `rag release` | Present (untested) | Missing `--as-of`, reliability tests, eval artifact upload |

## Placeholder / Baseline Components Identified

1. **Embedding (`rag/index.py:embed`)**: Character-trigram hashing (`hash256_v1`, 256 dims) — not a semantic model.
2. **Vector search (`rag/query.py:retrieve`)**: Pure-Python list comprehension dot product — no FAISS/Qdrant/vectorized index.
3. **Reranking (`rag/query.py:retrieve`)**: Lexical coverage sort — no cross-encoder neural reranker.
4. **Generation (`rag/query.py:answer`)**: 2-sentence extractive quote — no LLM provider.
5. **Faithfulness (`rag/evaluate.py:evaluate`)**: Substring check of quoted sentences — trivially true for extractive quotes, not semantic NLI/LLM judging.
6. **Observability (`rag/telemetry.py`)**: Only total query latency and request-ID sample list — no stage breakdown, model/prompt versioning, or drift alerts.

## Environment Blockers Documented Upfront

| Dependency | Reason Unavailable Locally | Strategy |
|---|---|---|
| `sentence-transformers` / `torch` / `transformers` | Not installed; ~2+ GB download exceeds 0.28 GB free disk & offline sandbox | Implement full `SentenceTransformerEmbedder`, `CrossEncoderReranker`, and `NLIJudge` adapters + exact install/verify commands |
| `faiss-cpu` / `qdrant-client` | Not installed; offline sandbox | Implement full `FaissVectorStore` and `QdrantVectorStore` adapters + local vectorized `NumpyVectorStore` (verified locally) |
| LLM API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, Ollama) | None configured / offline sandbox | Implement real HTTP REST adapters for OpenAI-compatible, Anthropic, and Ollama providers + explicit `extractive` baseline (verified locally) + stub HTTP fixture tests for retry/timeout |
| `locust` / `k6` | Not installed | Implement multi-threaded Python HTTP load tester (`tests/load/load_test.py`) running ≥1,000 live requests + ready-to-use `tests/load/locustfile.py` |
| `docker` daemon | 0.28 GB free disk makes pulling images unsafe | Author hardened `Dockerfile`, `docker-compose.yml`, validate syntax; do not pull base images |
