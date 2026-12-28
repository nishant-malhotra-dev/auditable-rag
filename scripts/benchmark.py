"""Reproducible benchmarking framework for ingestion, retrieval, and live API latency.

Separates retrieval-only / offline extractive baseline latency from real LLM latency
(no LLM API key is configured in the default offline environment).
Outputs machine-readable JSON and CSV under `benchmarks/results/`.
"""
import concurrent.futures
import csv
import json
import os
import platform
import statistics
import tempfile
import threading
import time
import urllib.request
from datetime import date
from pathlib import Path

import psutil

from rag import index as ix
from rag.embeddings import Hash256Embedder
from rag.ingest import Document, chunk, parse, validate
from rag.query import _retrieve_with_timings, answer
from rag.server import make_server

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "benchmarks" / "results"


def _stats(values: list[float], duration_s: float = 0.0, errors: int = 0, is_seconds: bool = False) -> dict:
    if not values:
        return {"count": 0, "errors": errors, "error_rate": 1.0}
    sv = sorted(values)
    n = len(sv)
    def pct(p):
        idx = max(0, min(n - 1, -(-int(p * 100) * n // 100) - 1))
        return round(sv[idx], 4)
    total_s = duration_s if duration_s > 0 else (sum(sv) if is_seconds else sum(sv) / 1000.0)
    return {
        "count": n,
        "errors": errors,
        "error_rate": round(errors / max(1, n + errors), 6),
        "min": round(sv[0], 4),
        "mean": round(statistics.mean(sv), 4),
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": round(sv[-1], 4),
        "throughput_ops_s": round(n / total_s, 2) if total_s > 0 else 0.0,
    }


def _make_synthetic_docs(folder: Path, count: int) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    topics = [
        ("ingress", "drain active connections for 30 seconds before SIGTERM during rollout"),
        ("database", "promote replica only after replication lag stays below 5 seconds and update writer DNS"),
        ("retention", "application logs retained for 14 days and audit logs retained for 365 days in AES-256 archives"),
        ("gateway", "API gateway enforces 120 requests per minute with burst allowance of 30 requests"),
        ("oauth", "JWT access tokens expire after 15 minutes and are signed with EdDSA keys in KMS"),
        ("backup", "PostgreSQL backups run every 6 hours and snapshots are retained for 35 days"),
        ("tls", "all external endpoints require TLS 1.3 and automated ACME certificate renewal runs 30 days early"),
        ("canary", "canary deployments start at 5 percent traffic and roll back if 5xx error rate exceeds 1 percent"),
    ]
    paths = []
    for i in range(count):
        topic, body = topics[i % len(topics)]
        tenant = "platform" if i % 5 != 0 else "finance"
        acl = "eng, oncall" if i % 3 != 0 else "oncall"
        p = folder / f"doc_{i:04d}_{topic}.md"
        p.write_text(
            f"---\n"
            f"doc_id: {topic}-{i}\n"
            f"tenant_id: {tenant}\n"
            f"acl_tags: {acl}\n"
            f"effective_date: 2026-09-01\n"
            f"source_uri: bench://{topic}/{i}\n"
            f"---\n"
            f"# {topic.title()} Policy {i}\n"
            f"Policy document {i} specifies that {body}. Service operators verify compliance item {i} weekly.\n",
            encoding="utf-8",
        )
        paths.append(p)
    return paths


QUERIES = [
    "How long does restarting the ingress controller drain active connections?",
    "What replication lag is required before promoting the replica?",
    "How long are audit logs retained?",
    "What rate limit does the API gateway enforce?",
    "When do JWT access tokens expire?",
    "How often do PostgreSQL backups run?",
    "Which TLS version must external endpoints require?",
    "When does canary deployment roll back?",
]


def _hw_info() -> dict:
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
        "embedding_backend": "hash256_v1 (offline trigram baseline)",
        "vector_backend": "numpy (float32 BLAS inner product)",
        "reranker_backend": "lexical_coverage_v1 (offline baseline)",
        "generation_backend": "extractive_v1 (offline non-LLM baseline)",
    }


def bench_corpus_stages(corpus_sizes=(50, 200, 500)) -> list[dict]:
    results = []
    for size in corpus_sizes:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            root = Path(tmp) / "var"
            paths = _make_synthetic_docs(docs_dir, size)

            # 1. Parsing latency (ms per doc)
            parse_ms = []
            valid_docs: list[Document] = []
            t0_all = time.perf_counter()
            for p in paths:
                t0 = time.perf_counter()
                raw = parse(p)
                doc, errs = validate(raw)
                parse_ms.append((time.perf_counter() - t0) * 1000.0)
                if doc and not errs:
                    valid_docs.append(doc)
            parse_dur = time.perf_counter() - t0_all

            # 2. Chunking latency (ms per doc)
            chunk_ms = []
            all_chunks = []
            t0_all = time.perf_counter()
            for d in valid_docs:
                t0 = time.perf_counter()
                cs = chunk(d)
                chunk_ms.append((time.perf_counter() - t0) * 1000.0)
                all_chunks.extend(cs)
            chunk_dur = time.perf_counter() - t0_all

            # 3. Embedding generation latency (ms per chunk, cold uncached)
            emb = Hash256Embedder(cache=None)
            embed_texts = [c["section"] + "\n" + c["text"] for c in all_chunks]
            t0 = time.perf_counter()
            vecs = emb.embed_texts(embed_texts, batch_size=32)
            emb_dur = time.perf_counter() - t0
            embed_ms_per_chunk = [(emb_dur * 1000.0) / max(1, len(all_chunks))] * len(all_chunks)

            # 4. Index insertion / persistence latency (ms total per build, 3 reps)
            build_ms = []
            for rep in range(3):
                rdir = root / f"b_{rep}"
                t0 = time.perf_counter()
                v = ix.build(valid_docs, rdir, embedder=emb, vector_backend="numpy")
                build_ms.append((time.perf_counter() - t0) * 1000.0)
            idx = ix.load(root / "b_0", v)

            # Cold-start first query (ms)
            t0 = time.perf_counter()
            answer(idx, QUERIES[0], "platform", ["eng", "oncall"], k=5)
            cold_ms = (time.perf_counter() - t0) * 1000.0

            # Warm stage-by-stage breakdown (80 queries)
            stages = {k: [] for k in ("bm25_ms", "dense_ms", "rrf_ms", "rerank_ms", "assembly_ms", "retrieval_total_ms", "generation_ms", "e2e_s")}
            for i in range(80):
                q = QUERIES[i % len(QUERIES)]
                res = answer(idx, q, "platform", ["eng", "oncall"], k=5)
                tm = res["timings_ms"]
                for k in ("bm25_ms", "dense_ms", "rrf_ms", "rerank_ms", "assembly_ms", "retrieval_total_ms", "generation_ms"):
                    stages[k].append(float(tm[k]))
                stages["e2e_s"].append(float(tm["total_ms"]) / 1000.0)

            results.append({
                "corpus_size": size,
                "valid_docs": len(valid_docs),
                "chunks": len(all_chunks),
                "cold_start_ms": round(cold_ms, 3),
                "parse_ms": _stats(parse_ms, parse_dur),
                "chunk_ms": _stats(chunk_ms, chunk_dur),
                "embed_ms_per_chunk": _stats(embed_ms_per_chunk, emb_dur),
                "index_build_ms": _stats(build_ms),
                "bm25_ms": _stats(stages["bm25_ms"]),
                "dense_ms": _stats(stages["dense_ms"]),
                "rrf_ms": _stats(stages["rrf_ms"]),
                "rerank_ms": _stats(stages["rerank_ms"]),
                "assembly_ms": _stats(stages["assembly_ms"]),
                "retrieval_total_ms": _stats(stages["retrieval_total_ms"]),
                "generation_ms_extractive": _stats(stages["generation_ms"]),
                "end_to_end_s_extractive": _stats(stages["e2e_s"], is_seconds=True),
            })
    return results


def bench_topk(corpus_size=200, top_ks=(3, 5, 10)) -> list[dict]:
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = _make_synthetic_docs(Path(tmp) / "docs", corpus_size)
        docs = [validate(parse(p))[0] for p in paths]
        v = ix.build(docs, Path(tmp) / "var")
        idx = ix.load(Path(tmp) / "var", v)
        for k in top_ks:
            ret_ms = []
            for i in range(60):
                _, _, tm, _ = _retrieve_with_timings(idx, QUERIES[i % len(QUERIES)], "platform", ["eng", "oncall"], k=k)
                ret_ms.append(tm["retrieval_total_ms"])
            out.append({"corpus_size": corpus_size, "top_k": k, "retrieval_total_ms": _stats(ret_ms)})
    return out


def bench_concurrency(corpus_size=200, levels=(1, 5, 10, 25), reqs_per_level=100) -> list[dict]:
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp) / "docs"
        root = Path(tmp) / "var"
        paths = _make_synthetic_docs(docs_dir, corpus_size)
        docs = [validate(parse(p))[0] for p in paths]
        v = ix.build(docs, root)
        ix.promote(root, v)
        principals = {"bench-token": {"tenant": "platform", "groups": ["eng", "oncall"]}}
        srv = make_server(
            str(root), principals, str(root / "telemetry.jsonl"), b"b" * 16,
            host="127.0.0.1", port=0, rate_limit_rps=10000.0, rate_limit_burst=10000,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_port}/query"
        try:
            # Warmup 1 request
            req = urllib.request.Request(
                url, json.dumps({"question": QUERIES[0]}).encode(),
                {"Authorization": "Bearer bench-token", "Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=10).read()

            for conc in levels:
                lats_s: list[float] = []
                errs = 0
                t0_all = time.perf_counter()

                def _one(i: int):
                    q = QUERIES[i % len(QUERIES)]
                    r = urllib.request.Request(
                        url, json.dumps({"question": q}).encode(),
                        {"Authorization": "Bearer bench-token", "Content-Type": "application/json"},
                    )
                    s = time.perf_counter()
                    with urllib.request.urlopen(r, timeout=10) as resp:
                        resp.read()
                        return (time.perf_counter() - s), resp.status == 200

                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                    futs = [ex.submit(_one, i) for i in range(reqs_per_level)]
                    for f in concurrent.futures.as_completed(futs):
                        try:
                            dur, ok = f.result()
                            if ok:
                                lats_s.append(dur)
                            else:
                                errs += 1
                        except Exception:
                            errs += 1
                total_s = time.perf_counter() - t0_all
                st = _stats(lats_s, duration_s=total_s, errors=errs)
                st["p50_ms"] = round(st["p50"] * 1000.0, 2)
                st["p95_ms"] = round(st["p95"] * 1000.0, 2)
                st["p99_ms"] = round(st["p99"] * 1000.0, 2)
                out.append({
                    "concurrency": conc,
                    "requests": reqs_per_level,
                    "duration_s": round(total_s, 3),
                    "latency_s": st,
                })
        finally:
            srv.shutdown()
            srv.server_close()
    return out


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": _hw_info(),
        "corpus_benchmarks": bench_corpus_stages((50, 200, 500)),
        "topk_benchmarks": bench_topk(200, (3, 5, 10)),
        "concurrency_benchmarks": bench_concurrency(200, (1, 5, 10, 25), reqs_per_level=100),
    }
    report["total_duration_s"] = round(time.perf_counter() - t_start, 2)
    json_path = OUT_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "benchmark_stages.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["corpus_size", "stage", "unit", "min", "mean", "p50", "p95", "p99", "max", "throughput_ops_s", "error_rate"])
        for row in report["corpus_benchmarks"]:
            sz = row["corpus_size"]
            for stage, unit in [
                ("parse_ms", "ms"), ("chunk_ms", "ms"), ("embed_ms_per_chunk", "ms"),
                ("index_build_ms", "ms"), ("bm25_ms", "ms"), ("dense_ms", "ms"),
                ("rrf_ms", "ms"), ("rerank_ms", "ms"), ("assembly_ms", "ms"),
                ("retrieval_total_ms", "ms"), ("generation_ms_extractive", "ms"),
                ("end_to_end_s_extractive", "s"),
            ]:
                st = row[stage]
                w.writerow([sz, stage, unit, st["min"], st["mean"], st["p50"], st["p95"], st["p99"], st["max"], st["throughput_ops_s"], st["error_rate"]])
    print(f"Saved {json_path} and {csv_path} in {report['total_duration_s']}s")


if __name__ == "__main__":
    main()
