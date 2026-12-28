"""Citation verification and pluggable groundedness / faithfulness evaluation.

IMPORTANT: `LexicalBaselineJudge` is an explicit offline proxy, NOT semantic NLI.
Use `NLIJudge` (`cross-encoder/nli-deberta-v3-small`) or `LLMJudge` for semantic
faithfulness evaluation when those backends are installed/configured.
"""
import json
import re
from typing import Sequence

from .embeddings import tokens


def _split_claims(answer_text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer_text.strip()) if s.strip()]


def verify_citations(
    answer_text: str,
    citations: Sequence[dict],
    chunks_by_id: dict[str, dict],
    expected_docs: set[str] | None = None,
) -> dict:
    """Verify citation provenance, quote membership, precision, coverage, and unsupported claims."""
    if not answer_text or not answer_text.strip():
        return {
            "valid_citations": 0,
            "total_citations": len(citations),
            "citation_precision": 0.0,
            "citation_coverage": 0.0,
            "unsupported_claim_rate": 1.0,
            "faithful_quotes": False,
        }
    valid = 0
    faithful_all = bool(citations)
    cited_text_tokens: set[str] = set()
    for c in citations:
        cid = c.get("chunk_id")
        chunk = chunks_by_id.get(cid)
        parts = c.get("quote_parts", [])
        if not chunk or c.get("doc_id") != chunk.get("doc_id"):
            faithful_all = False
            continue
        if expected_docs is not None and c.get("doc_id") not in expected_docs:
            continue
        parts_ok = bool(parts) and all(p in chunk["text"] for p in parts)
        if parts_ok:
            valid += 1
            cited_text_tokens |= set(tokens(" ".join(parts)))
        else:
            faithful_all = False

    claims = _split_claims(answer_text)
    supported = 0
    for cl in claims:
        cl_toks = set(tokens(cl))
        if not cl_toks or (len(cl_toks & cited_text_tokens) / len(cl_toks)) >= 0.8:
            supported += 1
    total_c = len(citations)
    precision = (valid / total_c) if total_c else 0.0
    coverage = (supported / len(claims)) if claims else 0.0
    return {
        "valid_citations": valid,
        "total_citations": total_c,
        "citation_precision": round(precision, 4),
        "citation_coverage": round(coverage, 4),
        "unsupported_claim_rate": round(1.0 - coverage, 4),
        "faithful_quotes": faithful_all and valid == total_c,
    }


class LexicalBaselineJudge:
    """Explicit offline heuristic proxy (NOT semantic NLI or LLM judging)."""

    judge_mode = "lexical_baseline"
    model_id = "lexical_baseline_v1"
    is_semantic = False

    def score(self, question: str, answer_text: str, evidence_chunks: Sequence[dict]) -> dict:
        if not answer_text.strip() or not evidence_chunks:
            return {
                "groundedness": 0.0,
                "unsupported_claims": _split_claims(answer_text),
                "judge_mode": self.judge_mode,
            }
        ev_toks = set(tokens(" ".join(c.get("text", "") for c in evidence_chunks)))
        claims = _split_claims(answer_text)
        supported = 0
        unsupported = []
        for cl in claims:
            ct = set(tokens(cl))
            overlap = (len(ct & ev_toks) / len(ct)) if ct else 1.0
            if overlap >= 0.85:
                supported += 1
            else:
                unsupported.append(cl)
        return {
            "groundedness": round(supported / len(claims), 4) if claims else 0.0,
            "unsupported_claims": unsupported,
            "judge_mode": self.judge_mode,
        }


class NLIJudge:
    """Real semantic entailment judge using a CrossEncoder NLI model."""

    judge_mode = "nli"
    is_semantic = True

    def __init__(self, model_id: str = "cross-encoder/nli-deberta-v3-small", threshold: float = 0.5):
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. Install with: "
                "pip install -r requirements-ml.txt"
            ) from e
        self.model_id = model_id
        self.threshold = threshold
        self._model = CrossEncoder(model_id)

    def score(self, question: str, answer_text: str, evidence_chunks: Sequence[dict]) -> dict:
        claims = _split_claims(answer_text)
        if not claims or not evidence_chunks:
            return {"groundedness": 0.0, "unsupported_claims": claims, "judge_mode": self.judge_mode}
        premise = "\n".join(c.get("text", "") for c in evidence_chunks)
        pairs = [(premise, cl) for cl in claims]
        logits = self._model.predict(pairs, apply_softmax=True)
        # DeBERTa NLI label order is typically [contradiction, entailment, neutral].
        supported = 0
        unsupported = []
        for cl, probs in zip(claims, logits):
            entail_p = float(probs[1]) if len(probs) >= 2 else float(probs[0])
            if entail_p >= self.threshold:
                supported += 1
            else:
                unsupported.append(cl)
        return {
            "groundedness": round(supported / len(claims), 4),
            "unsupported_claims": unsupported,
            "judge_mode": self.judge_mode,
        }


class LLMJudge:
    """Real LLM-as-a-judge semantic groundedness evaluator."""

    judge_mode = "llm_judge"
    is_semantic = True

    _SYS = (
        "You are a strict faithfulness auditor. Given EVIDENCE and an ANSWER, "
        "determine whether every factual claim in ANSWER is entailed by EVIDENCE. "
        'Return JSON ONLY: {"groundedness": 0.0..1.0, "unsupported_claims": [string]}'
    )

    def __init__(self, llm_provider):
        if not getattr(llm_provider, "is_llm", False):
            raise ValueError("LLMJudge requires an actual LLM provider (openai/anthropic/ollama)")
        self._llm = llm_provider
        self.model_id = llm_provider.model_id

    def score(self, question: str, answer_text: str, evidence_chunks: Sequence[dict]) -> dict:
        evidence = "\n---\n".join(c.get("text", "") for c in evidence_chunks)
        user = f"QUESTION:\n{question}\n\nEVIDENCE:\n{evidence}\n\nANSWER:\n{answer_text}"
        raw = self._llm.raw_json(self._SYS, user)
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
        g = max(0.0, min(1.0, float(data.get("groundedness", 0.0))))
        return {
            "groundedness": round(g, 4),
            "unsupported_claims": list(data.get("unsupported_claims", [])),
            "judge_mode": self.judge_mode,
        }


def build_judge(settings=None, provider: str | None = None, llm_provider=None):
    from .config import Settings
    from .llm import build_llm_provider

    s = settings or Settings.from_env()
    prov = (provider or s.judge_provider).lower()
    if prov in ("lexical", "baseline", "local"):
        return LexicalBaselineJudge()
    if prov == "nli":
        return NLIJudge(model_id=s.judge_model)
    if prov in ("llm", "llm_judge"):
        lp = llm_provider or build_llm_provider(s)
        return LLMJudge(lp)
    raise ValueError(f"unsupported judge provider: {prov}")
