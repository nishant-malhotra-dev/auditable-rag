# Reliability & Load Test Report

Measured live via:
- `python -m unittest discover -s tests/reliability -t . -v`
- `tests/load/load_test.py` -> [load_test_results.json](../benchmarks/results/load_test_results.json)

*(Optional Locust profile provided in [tests/load/locustfile.py](../tests/load/locustfile.py); `locust` and `k6` are not installed in this environment.)*

## Important Distinction: Measured Request Reliability vs Production Availability

A short local load test of **1,250 requests** demonstrates request-handling correctness and absence of crashes/races under the tested burst pattern. It does **NOT** establish `99.5%` production uptime over weeks/months, nor does it account for cloud ingress, network partitions, external LLM outages, or multi-node failover.

## Load Test Results (`data/corpus_v2`, 14 active docs, offline pipeline)

Timestamp (UTC): `2026-12-28T19:31:51Z`

| Phase | Requests | Concurrency | Duration (s) | Throughput (RPS) | Success Rate | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sustained_c1` | 100 | 1 | 1.941 | 51.52 | 100.0% | 15.535 | 47.076 | 51.854 | 52.165 |
| `sustained_c5` | 200 | 5 | 3.338 | 59.92 | 100.0% | 52.022 | 269.922 | 476.381 | 506.390 |
| `sustained_c10` | 300 | 10 | 2.666 | 112.53 | 100.0% | 71.927 | 179.170 | 284.745 | 301.733 |
| `sustained_c25` | 400 | 25 | 3.626 | 110.30 | 100.0% | 204.264 | 375.082 | 417.138 | 426.013 |
| `burst_with_concurrent_index_build` | 250 | 25 | 2.591 | 96.50 | 100.0% | 225.465 | 411.145 | 445.750 | 465.736 |
| **Total normal load** | **1,250** | — | **14.162** | — | **100.0%** | — | — | — | — |

Concurrent background rebuild during `burst_with_concurrent_index_build`: built and atomically promoted `idx_0773729cf4aa7e2a` in **`369.04 ms`** with zero dropped or failed queries.

### Resource Utilization (Test Process)

- Memory RSS: `40.51 MB` before -> `50.02 MB` after (`+9.51 MB`)
- CPU time: `5.828 s` user / `6.266 s` system

### Defensive Endpoint Checks

| Check | Expected | Observed |
|---|---|---|
| Blank question body | `400` | `400` |
| Missing `question` field | `400` | `400` |
| Invalid bearer token | `401` | `401` |
| Unknown route | `404` | `404` |
| Rate limiter (burst=3, rps=1, 10 reqs) | `429` after burst | `[200, 200, 200, 429, 429, 429, 429, 429, 429, 429]` |
| `GET /health` | `200` | `200` |
| `GET /ready` (promoted index) | `200` | `200` |

## Real Bugs Found & Fixed During Testing

1. **TCP listen backlog exhaustion (`request_queue_size = 5`)**: At concurrency 10 and 25 on Windows, Python's default `ThreadingHTTPServer` backlog dropped connections (`4%` errors at c=10, `19%` errors at c=25). Fixed by subclassing `_RAGHTTPServer(request_queue_size=128, daemon_threads=True)`. Re-run error rate dropped to **`0.0%`**.
2. **Windows atomic alias swap race (`WinError 5: Access is denied`)**: Concurrent readers holding `alias.json` caused `os.replace(tmp, alias.json)` during background promotion to raise `PermissionError`. Fixed with an in-process `_ALIAS_LOCK` and bounded retry loop in `rag/index.py`. Re-run promoted `idx_0773729cf4aa7e2a` cleanly mid-burst with zero errors.

## Engineering Targets vs Measured Results

| Target | Engineering Target | Measured | Status |
|---|---:|---:|---|
| Normal-load request success rate | ≥99.5% | 100.0% (1,250/1,250) | **Met in local load test** (not production SLA) |
| Unexpected request failure rate | ≤0.5% | 0.0% | **Met in local load test** |
| Cross-tenant data leakage | 0 | 0 / 440 chunks checked | **Met** |
| Unauthorized / ACL document retrieval | 0 | 0 / 440 chunks checked | **Met** |
| Malformed ingestion record rejection | 100% | 100% (`data/docs` + `data/corpus_v2`) | **Met** |
| Invalid embedding dimension / NaN rejection | 100% | 100% (verified in unit tests) | **Met** |
| Recovery from interrupted `.tmp` file | Pass | Pass (stray `.tmp` ignored) | **Met** |
| Rollback without rebuilding | Pass | Pass (stack semantics + audit log) | **Met** |
| No partial index promotion | Pass | Pass (SHA-256 verified before swap) | **Met** |
| No silent corruption (JSON & vector store) | Pass | Pass (checksum checks on load) | **Met** |
| Provider timeout & retry policy | Pass | Pass (verified via stub HTTP 503 fixture) | **Met (fixture)** |
| External vector DB interruption | Not live-tested | Qdrant adapter implemented; no live Qdrant container running | **Pending external service** |
