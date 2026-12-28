"""Privacy-preserving query telemetry, stage latencies, sampled eval, and drift alerts."""
import hashlib
import hmac
import json
import os
import threading
import time
import uuid

_WRITE_LOCK = threading.Lock()


def _write(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    line = json.dumps(row) + "\n"
    with _WRITE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def log_query(
    path,
    key: bytes,
    question,
    result,
    ms,
    tenant,
    error: str | None = None,
    stale_doc_count: int = 0,
    canary: bool = False,
):
    rid = uuid.uuid4().hex
    timings = result.get("timings_ms", {}) if isinstance(result, dict) else {}
    _write(path, {
        "type": "query",
        "request_id": rid,
        "ts": time.time(),
        "tenant": tenant,
        "query_hmac": hmac.new(key, question.encode("utf-8"), hashlib.sha256).hexdigest(),
        "chunk_ids": [h["chunk_id"] for h in result.get("retrieved", [])] if isinstance(result, dict) else [],
        "latency_ms": round(ms, 2),
        "retrieval_ms": round(float(timings.get("retrieval_total_ms", 0.0)), 2),
        "rerank_ms": round(float(timings.get("rerank_ms", 0.0)), 2),
        "generation_ms": round(float(timings.get("generation_ms", 0.0)), 2),
        "abstained": bool(result.get("abstained", False)) if isinstance(result, dict) else False,
        "evidence_score": float(result.get("evidence_score", 0.0)) if isinstance(result, dict) else 0.0,
        "index": result.get("index_version_id") if isinstance(result, dict) else None,
        "embedding_model": result.get("embedding_model_v") if isinstance(result, dict) else None,
        "prompt_version": result.get("prompt_version") if isinstance(result, dict) else None,
        "has_conflict": bool(result.get("has_conflict", False)) if isinstance(result, dict) else False,
        "stale_doc_count": int(stale_doc_count),
        "canary": bool(canary),
        "error": error,
    })
    return rid


def log_feedback(path, rid, tenant, up: bool):
    _write(path, {"type": "feedback", "request_id": rid, "ts": time.time(), "tenant": tenant, "up": up})


def log_sample_eval(path, rid, score_payload: dict):
    _write(path, {"type": "sample_eval", "request_id": rid, "ts": time.time(), **score_payload})


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, -(-int(p * 100) * len(sorted_vals) // 100) - 1)
    return round(float(sorted_vals[min(idx, len(sorted_vals) - 1)]), 2)


def summarize(path, sample_pct=10):
    if not os.path.exists(path):
        return {"queries": 0}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    q = [r for r in rows if r["type"] == "query"]
    if not q:
        return {"queries": 0}
    lat = sorted(float(r["latency_ms"]) for r in q)
    ret_lat = sorted(float(r.get("retrieval_ms", 0.0)) for r in q)
    gen_lat = sorted(float(r.get("generation_ms", 0.0)) for r in q)
    errors = sum(1 for r in q if r.get("error"))
    evals = [r for r in rows if r["type"] == "sample_eval"]
    fb = [r for r in rows if r["type"] == "feedback"]
    return {
        "queries": len(q),
        "abstention_rate": round(sum(r["abstained"] for r in q) / len(q), 4),
        "error_rate": round(errors / len(q), 4),
        "p50_latency_ms": _pct(lat, 0.50),
        "p95_latency_ms": _pct(lat, 0.95),
        "p99_latency_ms": _pct(lat, 0.99),
        "p95_retrieval_ms": _pct(ret_lat, 0.95),
        "p95_generation_ms": _pct(gen_lat, 0.95),
        "mean_evidence_score": round(sum(r.get("evidence_score", 0.0) for r in q) / len(q), 4),
        "stale_doc_queries": sum(1 for r in q if r.get("stale_doc_count", 0) > 0),
        "conflict_queries": sum(1 for r in q if r.get("has_conflict")),
        "feedback_count": len(fb),
        "thumbs_down": sum(1 for r in fb if not r["up"]),
        "sample_eval_count": len(evals),
        "mean_sampled_groundedness": (
            round(sum(float(e.get("groundedness", 0.0)) for e in evals) / len(evals), 4)
            if evals else None
        ),
        "review_sample": [
            r["request_id"] for r in q if int(r["request_id"][:8], 16) % 100 < sample_pct
        ],
    }


def check_alerts(
    summary: dict,
    max_abstention_rate: float = 0.50,
    max_error_rate: float = 0.005,
    max_p95_latency_ms: float = 500.0,
    min_evidence_score: float = 0.50,
    min_groundedness: float = 0.85,
) -> list[dict]:
    """Detect operational/quality degradation signals from summarized telemetry."""
    if summary.get("queries", 0) == 0:
        return []
    alerts: list[dict] = []
    if summary.get("abstention_rate", 0.0) > max_abstention_rate:
        alerts.append({"kind": "abstention_spike", "value": summary["abstention_rate"], "threshold": max_abstention_rate})
    if summary.get("error_rate", 0.0) > max_error_rate:
        alerts.append({"kind": "error_rate_spike", "value": summary["error_rate"], "threshold": max_error_rate})
    if summary.get("p95_latency_ms", 0.0) > max_p95_latency_ms:
        alerts.append({"kind": "latency_spike", "value": summary["p95_latency_ms"], "threshold": max_p95_latency_ms})
    if summary.get("mean_evidence_score", 1.0) < min_evidence_score:
        alerts.append({"kind": "retrieval_degradation", "value": summary["mean_evidence_score"], "threshold": min_evidence_score})
    if summary.get("stale_doc_queries", 0) > 0:
        alerts.append({"kind": "stale_document_retrieval", "value": summary["stale_doc_queries"], "threshold": 0})
    mg = summary.get("mean_sampled_groundedness")
    if mg is not None and mg < min_groundedness:
        alerts.append({"kind": "groundedness_degradation", "value": mg, "threshold": min_groundedness})
    return alerts


def should_sample(request_id: str, sample_pct: int) -> bool:
    return (int(request_id[:8], 16) % 100) < sample_pct
