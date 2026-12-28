"""Standard HTTP load test (>=1,000 requests) against the live local RAG API server.

Covers:
  - Sustained concurrent load (1, 5, 10, 25 users)
  - Burst traffic (250 rapid concurrent requests at concurrency=25)
  - Invalid/unauthorized requests (400/401/404)
  - Rate limit enforcement (429)
  - Simultaneous background index build + live retrieval
Outputs JSON results to `benchmarks/results/load_test_results.json`.
"""
import concurrent.futures
import json
import statistics
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import psutil

from rag import index as ix
from rag.ingest import load_corpus
from rag.server import make_server

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_PATH = ROOT / "benchmarks" / "results" / "load_test_results.json"

QUERIES = [
    "How long does restarting the ingress controller drain active connections?",
    "What replication lag is required before we promote the replica?",
    "How long are audit logs retained?",
    "What rate limit does the API gateway enforce per tenant token?",
    "When do short-lived JWT access tokens expire?",
    "Which TLS version must all external endpoints require?",
    "How often do PostgreSQL backups run?",
    "What is the GPU quota for the training cluster?",
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = max(0, min(len(sv) - 1, -(-int(p * 100) * len(sv) // 100) - 1))
    return round(sv[idx], 3)


def _post(url: str, body: dict, token: str = "load-eng", timeout_s: float = 10.0) -> tuple[int, float]:
    req = urllib.request.Request(
        url,
        json.dumps(body).encode("utf-8"),
        {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return 0, (time.perf_counter() - t0) * 1000.0


def _run_phase(name: str, url: str, count: int, concurrency: int, body_fn, token: str = "load-eng") -> dict:
    lats = []
    codes: dict[int, int] = {}
    t0_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_post, url, body_fn(i), token) for i in range(count)]
        for f in concurrent.futures.as_completed(futs):
            code, ms = f.result()
            codes[code] = codes.get(code, 0) + 1
            if code == 200:
                lats.append(ms)
    dur_s = time.perf_counter() - t0_all
    ok = codes.get(200, 0)
    return {
        "phase": name,
        "requests": count,
        "concurrency": concurrency,
        "duration_s": round(dur_s, 3),
        "throughput_rps": round(count / dur_s, 2) if dur_s > 0 else 0.0,
        "success_rate": round(ok / count, 5),
        "unexpected_error_rate": round(sum(v for k, v in codes.items() if k not in (200,)) / count, 5),
        "status_codes": {str(k): v for k, v in sorted(codes.items())},
        "latency_ms": {
            "mean": round(statistics.mean(lats), 3) if lats else 0.0,
            "p50": _pct(lats, 0.50),
            "p95": _pct(lats, 0.95),
            "p99": _pct(lats, 0.99),
            "max": round(max(lats), 3) if lats else 0.0,
        },
    }


def main():
    proc = psutil.Process()
    cpu_start = proc.cpu_times()
    mem_before_mb = round(proc.memory_info().rss / 1e6, 2)
    docs, _ = load_corpus(str(ROOT / "data" / "corpus_v2"), date(2026, 12, 29))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        v1 = ix.build(docs, root)
        ix.promote(root, v1)
        principals = {
            "load-eng": {"tenant": "platform", "groups": ["eng", "oncall"]},
            "load-rl": {"tenant": "platform", "groups": ["eng"]},
        }
        srv = make_server(
            str(root), principals, str(root / "telemetry.jsonl"), b"l" * 16,
            host="127.0.0.1", port=0, rate_limit_rps=5000.0, rate_limit_burst=5000,
        )
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        qurl = f"{base}/query"
        phases = []
        try:
            # Warmup
            _post(qurl, {"question": QUERIES[0]})

            # 1. Sustained load: 1,000 requests total across 1, 5, 10, 25 users
            for conc, n in [(1, 100), (5, 200), (10, 300), (25, 400)]:
                phases.append(_run_phase(
                    f"sustained_c{conc}", qurl, n, conc,
                    lambda i: {"question": QUERIES[i % len(QUERIES)]},
                ))

            # 2. Burst + simultaneous background index rebuild & promotion
            rebuild_done = {}

            def _bg_build():
                t0 = time.perf_counter()
                v2 = ix.build(docs, root, max_chars=750)
                ix.promote(root, v2)
                rebuild_done["build_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                rebuild_done["new_version"] = v2

            bg = threading.Thread(target=_bg_build)
            bg.start()
            phases.append(_run_phase(
                "burst_with_concurrent_index_build", qurl, 250, 25,
                lambda i: {"question": QUERIES[i % len(QUERIES)]},
            ))
            bg.join(timeout=30)

            # 3. Invalid requests (400 / 401)
            bad_codes = {
                "bad_body_400": _post(qurl, {"question": "   "})[0],
                "missing_question_400": _post(qurl, {})[0],
                "bad_token_401": _post(qurl, {"question": "audit logs"}, token="wrong")[0],
                "unknown_path_404": _post(f"{base}/nonexistent", {"question": "x"})[0],
            }

            # 4. Health & ready & metrics check
            health_ok = urllib.request.urlopen(f"{base}/health", timeout=5).status == 200
            ready_ok = urllib.request.urlopen(f"{base}/ready", timeout=5).status == 200
            metrics = json.loads(urllib.request.urlopen(f"{base}/metrics", timeout=5).read())
        finally:
            srv.shutdown()
            srv.server_close()

        # 5. Rate-limit test on a low-limit server
        srv_rl = make_server(
            str(root), {"rl": {"tenant": "platform", "groups": ["eng"]}},
            str(root / "rl.jsonl"), b"r" * 16,
            host="127.0.0.1", port=0, rate_limit_rps=1.0, rate_limit_burst=3,
        )
        threading.Thread(target=srv_rl.serve_forever, daemon=True).start()
        try:
            rl_codes = [_post(f"http://127.0.0.1:{srv_rl.server_port}/query", {"question": QUERIES[2]}, token="rl")[0] for _ in range(10)]
        finally:
            srv_rl.shutdown()
            srv_rl.server_close()

    cpu_end = proc.cpu_times()
    mem_after_mb = round(proc.memory_info().rss / 1e6, 2)
    total_normal_reqs = sum(p["requests"] for p in phases)
    total_normal_ok = sum(p["status_codes"].get("200", 0) for p in phases)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_normal_requests": total_normal_reqs,
        "total_normal_success": total_normal_ok,
        "overall_success_rate": round(total_normal_ok / total_normal_reqs, 5),
        "overall_error_rate": round((total_normal_reqs - total_normal_ok) / total_normal_reqs, 5),
        "phases": phases,
        "concurrent_rebuild": rebuild_done,
        "invalid_request_checks": bad_codes,
        "rate_limit_codes": rl_codes,
        "rate_limit_triggered_429": 429 in rl_codes,
        "health_ok": health_ok,
        "ready_ok": ready_ok,
        "server_metrics_snapshot": {
            "requests_total": metrics["requests_total"],
            "errors_total": metrics["errors_total"],
            "unauthorized_total": metrics["unauthorized_total"],
        },
        "resources": {
            "mem_before_mb": mem_before_mb,
            "mem_after_mb": mem_after_mb,
            "cpu_user_s": round(cpu_end.user - cpu_start.user, 3),
            "cpu_system_s": round(cpu_end.system - cpu_start.system, 3),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}: {total_normal_ok}/{total_normal_reqs} ok ({report['overall_success_rate']*100:.2f}%)")


if __name__ == "__main__":
    main()
