"""Reranking, context deduplication, diversity filtering, and token-budget assembly.

Default offline reranker: `lexical_coverage_v1` (IDF coverage + phrase match + RRF).
Optional neural reranker: `CrossEncoderReranker` (requires `sentence-transformers`).
"""
import math
import re
from typing import Sequence

from .embeddings import tokens


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class LexicalCoverageReranker:
    """Deterministic offline reranker scoring IDF coverage, phrase overlap, and RRF."""

    model_id = "lexical_coverage_v1"
    is_neural = False

    def rerank(
        self,
        question: str,
        candidates: Sequence[dict],
        cover_map: dict[str, float],
        rrf_map: dict[str, float],
    ) -> list[dict]:
        q_lower = question.lower().strip()
        q_toks = set(tokens(question))
        scored = []
        for c in candidates:
            cid = c["chunk_id"]
            cov = cover_map.get(cid, 0.0)
            rrf = rrf_map.get(cid, 0.0)
            text_l = (c.get("section", "") + " " + c.get("text", "")).lower()
            phrase_bonus = 0.05 if (len(q_lower) >= 6 and q_lower in text_l) else 0.0
            exact_hits = len(q_toks & set(tokens(text_l)))
            # Keep coverage dominant for compatibility with abstention threshold.
            c_copy = dict(c)
            c_copy["rerank_score"] = round(cov + phrase_bonus + min(rrf, 0.05), 6)
            c_copy["coverage_score"] = round(cov, 6)
            c_copy["rrf_score"] = round(rrf, 6)
            c_copy["term_overlap"] = exact_hits
            scored.append(c_copy)
        scored.sort(key=lambda c: (-c["coverage_score"], -c["rerank_score"], -c["rrf_score"], c["chunk_id"]))
        return scored


class CrossEncoderReranker:
    """Real neural cross-encoder reranker backed by `sentence_transformers.CrossEncoder`."""

    is_neural = True

    def __init__(self, model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None):
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. Install with: "
                "pip install -r requirements-ml.txt"
            ) from e
        self.model_id = model_id
        self._model = CrossEncoder(model_id, device=device)

    def rerank(
        self,
        question: str,
        candidates: Sequence[dict],
        cover_map: dict[str, float],
        rrf_map: dict[str, float],
    ) -> list[dict]:
        if not candidates:
            return []
        pairs = [(question, f"{c.get('section', '')}\n{c.get('text', '')}") for c in candidates]
        scores = self._model.predict(pairs)
        scored = []
        for c, s in zip(candidates, scores):
            cid = c["chunk_id"]
            c_copy = dict(c)
            c_copy["rerank_score"] = round(float(s), 6)
            c_copy["coverage_score"] = round(cover_map.get(cid, 0.0), 6)
            c_copy["rrf_score"] = round(rrf_map.get(cid, 0.0), 6)
            scored.append(c_copy)
        scored.sort(key=lambda c: (-c["rerank_score"], -c["coverage_score"], c["chunk_id"]))
        return scored


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def assemble_context(
    ranked_chunks: Sequence[dict],
    top_k: int = 5,
    max_chunks_per_doc: int = 3,
    dedup_jaccard: float = 0.90,
    max_context_tokens: int = 1200,
) -> tuple[list[dict], int]:
    """Deduplicate, enforce per-doc diversity, and pack chunks within token budget.

    Returns `(selected_chunks, total_estimated_tokens)`.
    """
    selected: list[dict] = []
    seen_texts: list[set[str]] = []
    seen_hashes: set[str] = set()
    per_doc: dict[str, int] = {}
    used_tokens = 0
    for c in ranked_chunks:
        if len(selected) >= top_k:
            break
        norm_text = re.sub(r"\s+", " ", c.get("text", "").strip().lower())
        if not norm_text or norm_text in seen_hashes:
            continue
        doc_id = c["doc_id"]
        if max_chunks_per_doc > 0 and per_doc.get(doc_id, 0) >= max_chunks_per_doc:
            continue
        toks = set(tokens(norm_text))
        if dedup_jaccard < 1.0 and any(_jaccard(toks, prev) >= dedup_jaccard for prev in seen_texts):
            continue
        cost = estimate_tokens(c.get("text", ""))
        if max_context_tokens > 0 and selected and used_tokens + cost > max_context_tokens:
            continue
        if max_context_tokens > 0 and not selected and cost > max_context_tokens:
            # Always keep top chunk truncated only for budget accounting; original text stays intact for citations.
            cost = max_context_tokens
        seen_hashes.add(norm_text)
        seen_texts.append(toks)
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        selected.append(c)
        used_tokens += cost
    return selected, used_tokens


def build_reranker(settings=None, provider: str | None = None):
    from .config import Settings

    s = settings or Settings.from_env()
    prov = (provider or s.reranker_provider).lower()
    if prov in ("lexical", "local"):
        return LexicalCoverageReranker()
    if prov in ("cross-encoder", "ce", "neural"):
        return CrossEncoderReranker(model_id=s.reranker_model)
    raise ValueError(f"unsupported reranker provider: {prov}")
