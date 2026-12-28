"""ACL pre-filter -> BM25 + dense vector -> RRF -> rerank -> dedup/diversity/budget -> grounded answer."""
import math
import time
from collections import Counter

from .embeddings import hash256_embed, tokens
from .llm import ABSTAIN_TEXT, PROMPT_VERSION, ExtractiveProvider, detect_conflicts
from .rerank import LexicalCoverageReranker, assemble_context

MIN_COVERAGE = 0.6  # tuned on the tiny demo set; retune on your own data


def _matches_metadata(chunk: dict, metadata_filter: dict | None) -> bool:
    if not metadata_filter:
        return True
    for k, v in metadata_filter.items():
        if k in ("tenant_id", "acl_tags"):
            # Never let caller metadata override tenant/ACL boundaries.
            continue
        actual = chunk.get(k)
        if k == "effective_date_lte":
            if chunk.get("effective_date", "") > str(v):
                return False
        elif k == "effective_date_gte":
            if chunk.get("effective_date", "") < str(v):
                return False
        elif isinstance(v, (list, tuple, set, frozenset)):
            if actual not in v:
                return False
        elif actual != v:
            return False
    return True


def _retrieve_with_timings(
    index,
    question,
    tenant_id,
    groups,
    k=5,
    candidate_k=20,
    metadata_filter=None,
    embedder=None,
    reranker=None,
    max_chunks_per_doc=3,
    dedup_jaccard=0.90,
    max_context_tokens=1200,
):
    t_start = time.perf_counter()
    timings = {
        "filter_ms": 0.0,
        "bm25_ms": 0.0,
        "dense_ms": 0.0,
        "rrf_ms": 0.0,
        "rerank_ms": 0.0,
        "assembly_ms": 0.0,
    }
    if not isinstance(groups, (list, tuple, set, frozenset)):
        return [], 0.0, timings, 0

    group_set = set(groups)
    t0 = time.perf_counter()
    # Filter BEFORE scoring, so IDF statistics also come only from authorised text.
    allowed_indices = [
        i for i, c in enumerate(index["chunks"])
        if c["tenant_id"] == tenant_id
        and (set(c["acl_tags"]) & group_set)
        and _matches_metadata(c, metadata_filter)
    ]
    timings["filter_ms"] = (time.perf_counter() - t0) * 1000.0
    q = set(tokens(question))
    if not allowed_indices or not q:
        return [], 0.0, timings, 0

    pool = [index["chunks"][i] for i in allowed_indices]

    # BM25 lexical scoring over pre-filtered pool only
    t0 = time.perf_counter()
    bags = [Counter(tokens(c["section"] + "\n" + c["text"])) for c in pool]
    avg = sum(sum(b.values()) for b in bags) / len(bags) or 1
    idf = {
        t: math.log(1 + (len(pool) - df + 0.5) / (df + 0.5))
        for t in q for df in [sum(t in b for b in bags)]
    }
    bm25 = [
        sum(idf[t] * b[t] * 2.2 / (b[t] + 1.2 * (0.25 + 0.75 * sum(b.values()) / avg)) for t in q)
        for b in bags
    ]
    timings["bm25_ms"] = (time.perf_counter() - t0) * 1000.0

    # Dense vector scoring via vector store (NumPy BLAS / FAISS) over allowed_indices only
    t0 = time.perf_counter()
    qv = embedder.embed_query(question) if embedder is not None else hash256_embed(question)
    store = index.get("_vector_store")
    if store is not None:
        score_map = store.score_subset(qv, allowed_indices)
        dense = [score_map.get(orig_i, 0.0) for orig_i in allowed_indices]
    else:
        dense = [sum(x * y for x, y in zip(qv, c["vector"])) for c in pool]
    timings["dense_ms"] = (time.perf_counter() - t0) * 1000.0

    # Hybrid RRF (k=60)
    t0 = time.perf_counter()
    fused = Counter()
    for scores in (bm25, dense):
        order = sorted(
            (i for i in range(len(pool)) if scores[i] > 0),
            key=lambda i: (-scores[i], pool[i]["chunk_id"]),
        )
        for rank, i in enumerate(order, 1):
            fused[i] += 1 / (60 + rank)
    total = sum(idf.values())
    cand_ids = [i for i, _ in fused.most_common(max(k, candidate_k))]
    cover_map = {
        pool[i]["chunk_id"]: sum(idf[t] for t in q if t in bags[i]) / total
        for i in cand_ids
    }
    rrf_map = {pool[i]["chunk_id"]: fused[i] for i in cand_ids}
    candidates = []
    for i in cand_ids:
        c = {x: v for x, v in pool[i].items() if x != "vector"}
        c.setdefault("embedding_model_v", index.get("embedding_model_v", "hash256_v1"))
        c.setdefault("chunk_strategy_v", index.get("chunk_strategy_v", "heading_v1"))
        candidates.append(c)
    timings["rrf_ms"] = (time.perf_counter() - t0) * 1000.0

    # Reranking
    t0 = time.perf_counter()
    rr = reranker or LexicalCoverageReranker()
    ranked = rr.rerank(question, candidates, cover_map, rrf_map)
    timings["rerank_ms"] = (time.perf_counter() - t0) * 1000.0

    # Deduplication, diversity filtering, token-budget context assembly
    t0 = time.perf_counter()
    hits, ctx_tokens = assemble_context(
        ranked,
        top_k=k,
        max_chunks_per_doc=max_chunks_per_doc,
        dedup_jaccard=dedup_jaccard,
        max_context_tokens=max_context_tokens,
    )
    timings["assembly_ms"] = (time.perf_counter() - t0) * 1000.0
    timings["retrieval_total_ms"] = (time.perf_counter() - t_start) * 1000.0
    score = cover_map.get(hits[0]["chunk_id"], 0.0) if hits else 0.0
    return hits, score, timings, ctx_tokens


def retrieve(
    index,
    question,
    tenant_id,
    groups,
    k=5,
    candidate_k=20,
    metadata_filter=None,
    embedder=None,
    reranker=None,
    max_chunks_per_doc=3,
    dedup_jaccard=0.90,
    max_context_tokens=1200,
):
    hits, score, _, _ = _retrieve_with_timings(
        index,
        question,
        tenant_id,
        groups,
        k=k,
        candidate_k=candidate_k,
        metadata_filter=metadata_filter,
        embedder=embedder,
        reranker=reranker,
        max_chunks_per_doc=max_chunks_per_doc,
        dedup_jaccard=dedup_jaccard,
        max_context_tokens=max_context_tokens,
    )
    return hits, score


def answer(
    index,
    question,
    tenant_id,
    groups,
    k=5,
    candidate_k=20,
    metadata_filter=None,
    embedder=None,
    reranker=None,
    llm_provider=None,
    min_coverage=MIN_COVERAGE,
    max_chunks_per_doc=3,
    dedup_jaccard=0.90,
    max_context_tokens=1200,
):
    t_total = time.perf_counter()
    hits, score, timings, ctx_tokens = _retrieve_with_timings(
        index,
        question,
        tenant_id,
        groups,
        k=k,
        candidate_k=candidate_k,
        metadata_filter=metadata_filter,
        embedder=embedder,
        reranker=reranker,
        max_chunks_per_doc=max_chunks_per_doc,
        dedup_jaccard=dedup_jaccard,
        max_context_tokens=max_context_tokens,
    )
    conflicts = detect_conflicts(hits)
    llm = llm_provider or ExtractiveProvider()
    base = {
        "index_version_id": index["version"],
        "embedding_model_v": index.get("embedding_model_v", "hash256_v1"),
        "chunk_strategy_v": index.get("chunk_strategy_v", "heading_v1"),
        "prompt_version": getattr(llm, "prompt_version", PROMPT_VERSION),
        "llm_provider": getattr(llm, "provider", "extractive"),
        "llm_model": getattr(llm, "model_id", "extractive_v1"),
        "evidence_score": round(score, 3),
        "context_tokens": ctx_tokens,
        "conflicts": conflicts,
        "retrieved": hits,
    }
    if score < min_coverage:
        timings["generation_ms"] = 0.0
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
        return {
            **base,
            "abstained": True,
            "citations": [],
            "claims": [],
            "has_conflict": bool(conflicts),
            "uncertainty": "insufficient_evidence",
            "answer": ABSTAIN_TEXT,
            "timings_ms": {m: round(v, 3) for m, v in timings.items()},
        }
    t_gen = time.perf_counter()
    gen = llm.generate(question, hits, conflicts)
    timings["generation_ms"] = (time.perf_counter() - t_gen) * 1000.0
    timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
    return {
        **base,
        **gen,
        "timings_ms": {m: round(v, 3) for m, v in timings.items()},
    }
