# Deployment & Operations Guide

## Scope & Status

- Implemented and verified locally: Python CLI, HTTP server (`/health`, `/ready`, `/metrics`, `/query`, `/feedback`), bearer auth, rate limiting, canary routing, atomic rollback, structured JSON logs, Windows/Linux test & load-test suites.
- Authored but **not executed locally** (due to 0.28 GB free disk & offline sandbox): `Dockerfile` image build, `docker-compose.yml` startup, GitHub Actions CI run.
- **Not implemented**: Kubernetes manifests, Terraform/cloud IaC, TLS termination (use a reverse proxy / ingress in front of the service).

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `RAG_HMAC_KEY` | *(required, 16+ chars)* | Secret key for HMAC query hashing and deterministic canary routing |
| `RAG_HOST` / `RAG_PORT` | `127.0.0.1` / `8000` | Listen address and port |
| `RAG_ROOT` | `var` | Index, alias, audit, telemetry, and report directory |
| `RAG_PRINCIPALS_PATH` | `config/principals.json` | Server-side bearer token -> `{tenant, groups}` map |
| `RAG_EMBEDDING_PROVIDER` | `hash256` | `hash256` (offline baseline), `sentence-transformers`, or `openai` |
| `RAG_EMBEDDING_MODEL` | provider default | e.g., `BAAI/bge-small-en-v1.5` or `text-embedding-3-small` |
| `RAG_VECTOR_BACKEND` | `numpy` | `numpy` (offline BLAS), `faiss`, or `qdrant` |
| `RAG_RERANKER_PROVIDER` | `lexical` | `lexical` (offline baseline) or `cross-encoder` |
| `RAG_LLM_PROVIDER` | `extractive` | `extractive` (offline baseline), `openai`, `anthropic`, or `ollama` |
| `RAG_JUDGE_PROVIDER` | `lexical` | `lexical` (offline baseline proxy), `nli`, or `llm` |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | unset / OpenAI URL | Required when using `openai` embedding, LLM, or judge |
| `ANTHROPIC_API_KEY` | unset | Required when using `anthropic` LLM |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `QDRANT_URL` / `QDRANT_API_KEY` | `http://127.0.0.1:6333` | Required when using `qdrant` vector store |
| `RAG_RATE_LIMIT_RPS` / `RAG_RATE_LIMIT_BURST` | `50` / `100` | Per-token token-bucket rate limit |
| `RAG_REQUEST_TIMEOUT_S` | `20` | Socket timeout per request |
| `RAG_LLM_TIMEOUT_S` / `RAG_LLM_MAX_RETRIES` | `15` / `2` | Outbound provider timeout & retry count (429/5xx) |

## Local Release & Serve Procedure

```bash
# 1. Run tests
python -m unittest discover -s tests -t . -v
python -m unittest discover -s tests/reliability -t . -v

# 2. Release an index through the evaluation gate
python -m rag release --as-of 2026-12-29 --docs data/corpus_v2 --golden evals/golden_v2.jsonl --extended-gate

# 3. Inspect active version, audit log, and history
python -m rag status
python -m rag audit

# 4. Serve API
export RAG_HMAC_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
python -m rag serve
```

## Blue/Green & Canary Promotion (No Rebuild Required)

```bash
# Route 10% of queries deterministically to candidate version
python -m rag canary --version idx_<candidate> --weight 0.10

# Abort canary immediately (atomic pointer clear)
python -m rag canary --weight 0

# Promote candidate atomically (pushes previous active onto rollback stack)
python -m rag promote --version idx_<candidate>

# Roll back one promotion step instantly (no rebuild)
python -m rag rollback
```

**Security warning**: Rolling back restores older ACLs and deleted documents. Do not roll back past a security revocation without re-releasing.

## Docker Compose (When Docker Disk/Network Available)

```bash
export RAG_HMAC_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
docker compose up --build

# With optional Qdrant + Ollama sidecars:
docker compose --profile external up --build
```

## Enabling Optional External ML / Vector / LLM Backends

```bash
# Install heavy ML packages (requires ~2+ GB free disk space)
pip install -r requirements-ml.txt

# Verify semantic embeddings + CrossEncoder reranker + NLI judge
RAG_EMBEDDING_PROVIDER=sentence-transformers \
RAG_RERANKER_PROVIDER=cross-encoder \
RAG_JUDGE_PROVIDER=nli \
python -m rag release --as-of 2026-12-29 --docs data/corpus_v2 --golden evals/golden_v2.jsonl

# Verify FAISS vector backend
RAG_VECTOR_BACKEND=faiss python -m rag release --as-of 2026-12-29

# Verify OpenAI-compatible LLM generation
OPENAI_API_KEY=<key> RAG_LLM_PROVIDER=openai RAG_JUDGE_PROVIDER=llm \
python -m rag evaluate --golden evals/golden_v2.jsonl
```

## Health, Readiness & Monitoring

- `GET /health` -> `200 {"status": "ok", "uptime_s": ...}` (liveness probe)
- `GET /ready` -> `200` when active index loads cleanly; `503` otherwise (readiness probe)
- `GET /metrics` -> JSON counters (`requests_total`, `errors_total`, `rate_limited_total`, `unauthorized_total`, `canary_requests_total`) + telemetry summary
- `python -m rag drift` -> Stage latencies, abstention rate, error rate, stale-doc count, sample review IDs
- `python -m rag alerts` -> Threshold checks for retrieval/groundedness degradation, latency spikes, error spikes, and stale docs
