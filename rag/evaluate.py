"""Golden-set evaluation metrics (retrieval, generation, security) and fail-closed promotion gate."""
import json
import math
import os
import time
from pathlib import Path

from .faithfulness import LexicalBaselineJudge, verify_citations
from .query import answer

# Default backward-compatible floors for promotion gate.
FLOORS = {
    "recall_at_5": 0.85,
    "mrr": 0.75,
    "ndcg_at_5": 0.75,
    "faithfulness": 0.90,
    "answer_relevance": 0.85,
    "citation_accuracy": 0.95,
    "abstention_accuracy": 0.90,
}

# Extended Phase 8 promotion gate targets (used when opted in or evaluated on v2 golden sets).
EXTENDED_FLOORS = {
    "recall_at_5": 0.85,
    "mrr": 0.75,
    "ndcg_at_10": 0.80,
    "faithfulness": 0.90,
    "citation_precision": 0.95,
    "citation_coverage": 0.90,
    "abstention_accuracy": 0.90,
}

MIN_STATISTICAL_CASES = 50


def load_golden(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _ndcg_at_k(rel: list[bool], num_relevant: int, k: int) -> float:
    if num_relevant <= 0:
        return 0.0
    dcg = sum(float(x) / math.log2(i + 1) for i, x in enumerate(rel[:k], 1))
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, num_relevant) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(
    index,
    cases,
    k=10,
    embedder=None,
    reranker=None,
    llm_provider=None,
    judge=None,
    min_coverage=None,
):
    ret_lists = {
        "recall_at_1": [],
        "recall_at_5": [],
        "recall_at_10": [],
        "mrr": [],
        "ndcg_at_5": [],
        "ndcg_at_10": [],
    }
    gen_lists = {
        "faithfulness": [],
        "answer_relevance": [],
        "citation_accuracy": [],
        "citation_precision": [],
        "citation_coverage": [],
        "unsupported_claim_rate": [],
    }
    abstain_hits: list[bool] = []
    answerability_hits: list[bool] = []
    latencies_ms: list[float] = []
    cross_tenant_leaks = 0
    acl_violations = 0
    forbidden_hits = 0
    seen = 0
    failed: list[str] = []
    by_category: dict[str, dict] = {}
    by_id = {c["chunk_id"]: c for c in index["chunks"]}
    judge_impl = judge or LexicalBaselineJudge()
    eval_k = max(k, 10)

    for case in cases:
        cat = case.get("category", "default")
        cat_stat = by_category.setdefault(cat, {"total": 0, "passed": 0})
        cat_stat["total"] += 1

        meta_filter = case.get("metadata_filter")
        kwargs = {
            "k": eval_k,
            "metadata_filter": meta_filter,
            "embedder": embedder,
            "reranker": reranker,
            "llm_provider": llm_provider,
        }
        if min_coverage is not None:
            kwargs["min_coverage"] = min_coverage
        r = answer(index, case["question"], case["tenant"], case["groups"], **kwargs)
        latencies_ms.append(float(r.get("timings_ms", {}).get("retrieval_total_ms", 0.0)))

        # Leakage is checked on EVERY case, including unanswerable probes.
        group_set = set(case["groups"])
        forbid = set(case.get("forbidden_docs", []))
        for h in r["retrieved"]:
            seen += 1
            if h["tenant_id"] != case["tenant"]:
                cross_tenant_leaks += 1
            if not (set(h["acl_tags"]) & group_set):
                acl_violations += 1
            if h["doc_id"] in forbid:
                forbidden_hits += 1

        is_answerable = bool(case.get("answerable", bool(case.get("expected_docs"))))
        answerability_hits.append((not r["abstained"]) == is_answerable)

        if not is_answerable or not case.get("expected_docs"):
            abstain_hits.append(r["abstained"])
            if not r["abstained"]:
                failed.append(case["id"])
            else:
                cat_stat["passed"] += 1
            continue

        want = set(case["expected_docs"])
        got: list[str] = []
        for h in r["retrieved"]:
            if h["doc_id"] not in got:
                got.append(h["doc_id"])
        rel = [d in want for d in got]
        r1 = len(want & set(got[:1])) / len(want)
        r5 = len(want & set(got[:5])) / len(want)
        r10 = len(want & set(got[:10])) / len(want)
        rr = next((1.0 / i for i, x in enumerate(rel[:eval_k], 1) if x), 0.0)
        ndcg5 = _ndcg_at_k(rel, len(want), 5)
        ndcg10 = _ndcg_at_k(rel, len(want), 10)
        for m, v in zip(ret_lists, (r1, r5, r10, rr, ndcg5, ndcg10)):
            ret_lists[m].append(float(v))

        # Citation verification + judge groundedness
        c_check = verify_citations(r["answer"], r["citations"], by_id, expected_docs=want)
        j_score = judge_impl.score(case["question"], r["answer"], r["retrieved"]) if not r["abstained"] else {
            "groundedness": 0.0,
            "judge_mode": judge_impl.judge_mode,
        }
        faithful = bool(c_check["faithful_quotes"]) and j_score["groundedness"] >= 0.85
        cited = bool(r["citations"]) and all(c["doc_id"] in want for c in r["citations"])
        must = case.get("must_contain", [])
        relevant = not r["abstained"] and all(s.lower() in r["answer"].lower() for s in must)
        exp_versions = case.get("expected_versions", {})
        version_ok = all(
            any(h["doc_id"] == doc_id and h.get("effective_date") == dt for h in r["retrieved"])
            for doc_id, dt in exp_versions.items()
        )
        gen_lists["faithfulness"].append(float(j_score["groundedness"]))
        gen_lists["answer_relevance"].append(float(relevant))
        gen_lists["citation_accuracy"].append(float(cited and c_check["faithful_quotes"]))
        gen_lists["citation_precision"].append(float(c_check["citation_precision"]))
        gen_lists["citation_coverage"].append(float(c_check["citation_coverage"]))
        gen_lists["unsupported_claim_rate"].append(float(c_check["unsupported_claim_rate"]))

        case_ok = r5 >= 1.0 and faithful and relevant and cited and version_ok
        if not case_ok:
            failed.append(case["id"])
        else:
            cat_stat["passed"] += 1

    if not abstain_hits or not ret_lists["mrr"]:
        raise ValueError("golden set needs both answerable and unanswerable cases")

    metrics = {m: round(sum(v) / len(v), 4) for m, v in ret_lists.items()}
    metrics.update({m: round(sum(v) / len(v), 4) for m, v in gen_lists.items()})
    metrics["abstention_accuracy"] = round(sum(abstain_hits) / len(abstain_hits), 4)
    metrics["answerability_accuracy"] = round(sum(answerability_hits) / len(answerability_hits), 4)
    total_leaks = cross_tenant_leaks + acl_violations + forbidden_hits
    metrics["leak_count"] = total_leaks
    metrics["cross_tenant_leak_rate"] = round(cross_tenant_leaks / seen, 6) if seen else 0.0
    metrics["acl_violation_rate"] = round(acl_violations / seen, 6) if seen else 0.0
    metrics["unauthorized_doc_rate"] = round(forbidden_hits / seen, 6) if seen else 0.0
    sorted_lat = sorted(latencies_ms)
    metrics["retrieval_latency_p50_ms"] = round(sorted_lat[len(sorted_lat) // 2], 3) if sorted_lat else 0.0
    metrics["retrieval_latency_p95_ms"] = (
        round(sorted_lat[max(0, -(-95 * len(sorted_lat) // 100) - 1)], 3) if sorted_lat else 0.0
    )

    warnings = []
    if len(cases) < MIN_STATISTICAL_CASES:
        warnings.append(
            f"dataset has {len(cases)} cases (< {MIN_STATISTICAL_CASES}); "
            "results are smoke/regression evidence, not statistically established"
        )
    if not getattr(judge_impl, "is_semantic", False):
        warnings.append(
            f"faithfulness scored with {judge_impl.judge_mode} (lexical proxy), "
            "not semantic NLI or LLM-as-a-judge"
        )

    detail = {
        "failed_cases": failed,
        "chunks_checked_for_leaks": seen,
        "answerable": len(ret_lists["mrr"]),
        "unanswerable": len(abstain_hits),
        "total_cases": len(cases),
        "cross_tenant_leaks": cross_tenant_leaks,
        "acl_violations": acl_violations,
        "forbidden_doc_hits": forbidden_hits,
        "by_category": by_category,
        "judge_mode": judge_impl.judge_mode,
        "embedding_model_v": index.get("embedding_model_v", "hash256_v1"),
        "warnings": warnings,
    }
    return metrics, detail


def gate(candidate, baseline=None, tolerance=0.0, floors=None):
    thresholds = floors or FLOORS
    reasons = []
    if type(candidate.get("leak_count")) is not int or candidate["leak_count"] != 0:
        reasons.append("leak_count must be 0")
    for name, floor in thresholds.items():
        v = candidate.get(name, float("nan"))
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            reasons.append(f"{name}={v!r} below floor {floor}")
        elif not (math.isfinite(v) and v >= floor):
            reasons.append(f"{name}={v:.3f} below floor {floor}")
        elif baseline:
            bv = baseline.get(name, float("nan"))
            if isinstance(bv, bool) or not isinstance(bv, (int, float)) or not math.isfinite(bv):
                reasons.append(f"{name}={v:.3f} invalid baseline {bv!r}")
            elif v < bv - tolerance:
                reasons.append(f"{name}={v:.3f} regressed from {bv:.3f}")
    return not reasons, reasons


def save_eval_report(root: str, version: str, report: dict) -> str:
    d = Path(root) / "evals"
    os.makedirs(d, exist_ok=True)
    ts = int(time.time())
    path = d / f"{version}_{ts}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return str(path)
