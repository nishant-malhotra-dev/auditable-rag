# Performance Benchmark Report

Measured live via `scripts/benchmark.py`. Machine-readable outputs:
- [benchmark_results.json](../benchmarks/results/benchmark_results.json)
- [benchmark_stages.csv](../benchmarks/results/benchmark_stages.csv)

## Test Environment & Configuration

| Field | Value |
|---|---|
| Timestamp (UTC) | `2026-12-28T19:30:29Z` |
| OS | Windows-11-10.0.26300-SP0 |
| Python | 3.12.4 |
| CPU | Intel64 Family 6 Model 140 Stepping 1 (4 logical CPUs) |
| RAM | 8.31 GB total / 0.51 GB available during run |
| Embedding backend | `hash256_v1` (offline deterministic trigram hashing — **NOT** a neural semantic model) |
| Vector backend | `numpy` (float32 BLAS inner product, pre-filtered subset) |
| Reranker backend | `lexical_coverage_v1` (offline baseline — **NOT** a neural cross-encoder) |
| Generation backend | `extractive_v1` (offline non-LLM baseline — real LLM provider latency is **NOT** included) |
| Total benchmark duration | `36.27 s` |

## Important Caveat

All latency numbers below reflect the **offline local pipeline** (`hash256_v1` + `numpy` + `lexical_coverage_v1` + `extractive_v1`). Real semantic embeddings (`sentence-transformers`), cross-encoder reranking, and remote/local LLM generation were not executed due to `0.28 GB` free disk and absence of API keys; they will add substantial latency (typically hundreds of ms for neural reranking and 0.5–5+ s for LLM generation).

## Stage-by-Stage Latency Breakdown

### Corpus Size = 500 documents (500 chunks, 80 warm queries, top-k = 5)

| Stage | Unit | Min | Mean | p50 | p95 | p99 | Max | Throughput (ops/s) | Error Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Document parsing + validation | ms/doc | 0.926 | 6.738 | 2.615 | 25.151 | 58.977 | 157.621 | 148.35 | 0.0% |
| Chunking (`heading_v1`) | ms/doc | 0.011 | 0.013 | 0.011 | 0.019 | 0.063 | 0.152 | 75,132.61 | 0.0% |
| Embedding (`hash256_v1`, uncached) | ms/chunk | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 2,776.34 | 0.0% |
| Index build + persist (3 reps) | ms/build | 730.297 | 805.895 | 774.559 | 912.828 | 912.828 | 912.828 | 1.24 | 0.0% |
| BM25 lexical retrieval | ms | 6.172 | 16.040 | 15.290 | 24.208 | 80.458 | 80.458 | 62.35 | 0.0% |
| Dense vector retrieval (`numpy`) | ms | 0.477 | 0.945 | 0.850 | 1.996 | 2.726 | 2.726 | 1,058.68 | 0.0% |
| Hybrid fusion (RRF k=60) | ms | 0.543 | 1.205 | 1.089 | 2.107 | 5.067 | 5.067 | 829.69 | 0.0% |
| Reranking (`lexical_coverage_v1`) | ms | 0.275 | 0.599 | 0.522 | 1.087 | 4.643 | 4.643 | 1,670.22 | 0.0% |
| Context assembly (dedup + diversity + budget) | ms | 0.370 | 1.008 | 0.722 | 1.819 | 12.135 | 12.135 | 991.97 | 0.0% |
| **Total retrieval-only** | **ms** | **8.274** | **20.537** | **19.122** | **29.934** | **96.524** | **96.524** | **48.69** | **0.0%** |
| Generation (`extractive_v1`, non-LLM) | ms | 0.000 | 0.028 | 0.000 | 0.094 | 0.243 | 0.243 | 35,429.58 | 0.0% |
| **End-to-end query (offline non-LLM)** | **s** | **0.0085** | **0.0211** | **0.0195** | **0.0304** | **0.0971** | **0.0971** | **47.32** | **0.0%** |

## Scaling Across Corpus Sizes (Warm, top-k = 5)

| Corpus Size | Cold Start (ms) | Retrieval p50 (ms) | Retrieval p95 (ms) | Retrieval p99 (ms) | Retrieval Throughput (qps) | Index Build p50 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 docs | 30.487 | 3.493 | 8.591 | 17.050 | 225.78 | 195.022 |
| 200 docs | 15.407 | 9.557 | 15.138 | 18.770 | 97.98 | 387.346 |
| 500 docs | 24.127 | 19.122 | 29.934 | 96.524 | 48.69 | 774.559 |

Observation: BM25 tokenization over uncached chunk text accounts for ~78% of retrieval latency at 500 docs (`15.29 ms` p50 of `19.12 ms` total), whereas `numpy` dense inner-product scoring is `<1 ms` (`0.85 ms` p50). Pre-computing inverted index / chunk term bags would be the highest-leverage CPU optimization at larger scales.

## Top-k Sensitivity (200 docs, 60 warm queries)

| top-k | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (qps) |
|---:|---:|---:|---:|---:|
| 3 | 10.090 | 19.385 | 30.755 | 85.05 |
| 5 | 9.472 | 17.793 | 43.573 | 90.74 |
| 10 | 10.540 | 17.399 | 28.012 | 86.89 |

## Live HTTP Concurrency Benchmarks (200 docs, 100 requests per level)

Before raising `ThreadingHTTPServer.request_queue_size` from default `5` to `128`, concurrency 10 suffered **4% connection-timeout errors** (`10.71s`) and concurrency 25 suffered **19% connection-timeout errors** (`10.39s`). After adding `_RAGHTTPServer(request_queue_size=128)`:

| Concurrency | Requests | Duration (s) | Throughput (RPS) | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 3.009 | 33.23 | 27.5 | 45.5 | 50.4 | 0.0% |
| 5 | 100 | 2.074 | 48.21 | 100.3 | 143.9 | 158.4 | 0.0% |
| 10 | 100 | 1.952 | 51.23 | 150.1 | 396.8 | 422.8 | 0.0% |
| 25 | 100 | 2.610 | 38.31 | 445.4 | 664.5 | 839.9 | 0.0% |

## Engineering Targets vs Measured Offline Results

| Metric | Target | Measured (500 docs offline) | Status |
|---|---:|---:|---|
| Retrieval-only p50 | ≤100 ms | 19.122 ms | **Met (offline baseline)** |
| Retrieval-only p95 | ≤300 ms | 29.934 ms | **Met (offline baseline)** |
| Retrieval-only p99 | ≤750 ms | 96.524 ms | **Met (offline baseline)** |
| Reranking p95 | ≤500 ms | 1.087 ms (`lexical_coverage_v1`) | **Met for lexical baseline; neural CrossEncoder NOT benchmarked** |
| Non-LLM API overhead p95 | ≤500 ms | 396.8 ms (c=10) / 664.5 ms (c=25) | **Met up to c=10; EXCEEDED at c=25 (GIL + JSON log I/O)** |
| End-to-end LLM generation p95 | ≤5 s | **NOT MEASURED** (no LLM key configured) | **Blocked (offline environment)** |
