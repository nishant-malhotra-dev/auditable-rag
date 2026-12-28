"""Configurable grounded generation providers with retries, timeouts, and claim citations.

Default offline baseline: `ExtractiveProvider` (clearly labeled non-LLM sentence quoting).
Real LLM providers (require API keys or local Ollama server):
  - `openai`: OpenAI-compatible Chat Completions REST API (`OPENAI_API_KEY`)
  - `anthropic`: Anthropic Messages REST API (`ANTHROPIC_API_KEY`)
  - `ollama`: Local Ollama `/api/chat` REST API (`OLLAMA_BASE_URL`)
"""
import json
import re
import time
import urllib.error
import urllib.request
from typing import Sequence

from .embeddings import tokens

PROMPT_VERSION = "grounded_v1"
ABSTAIN_TEXT = "I cannot confirm this from the documents you can access."

SYSTEM_PROMPT = """You are a strictly grounded RAG assistant.
Answer ONLY using the provided evidence chunks. Do NOT use outside knowledge.
If the evidence is insufficient, abstain with abstained=true.
If evidence chunks contain conflicting statements or different effective_date versions, set has_conflict=true and explain both clearly.
Respond ONLY with valid JSON matching:
{
  "abstained": boolean,
  "answer": string,
  "has_conflict": boolean,
  "uncertainty": string,
  "claims": [
    {"claim": string, "chunk_id": string, "doc_id": string, "quote": string}
  ]
}"""


def detect_conflicts(hits: Sequence[dict]) -> list[dict]:
    """Detect multiple distinct versions or conflicting numeric policy values across chunks."""
    conflicts: list[dict] = []
    by_doc: dict[str, set[str]] = {}
    for h in hits:
        by_doc.setdefault(h["doc_id"], set()).add(h.get("effective_date", ""))
    for doc_id, dates in sorted(by_doc.items()):
        if len(dates) > 1:
            conflicts.append({
                "type": "multiple_versions",
                "doc_id": doc_id,
                "effective_dates": sorted(dates),
            })
    # Detect conflicting numeric values attached to the same unit across different chunks of same doc/topic.
    unit_vals: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for h in hits:
        for num, unit in re.findall(r"\b(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b", h.get("text", "").lower()):
            norm_unit = unit.rstrip("s")
            key = (h["doc_id"], norm_unit)
            unit_vals.setdefault(key, []).append((num, h["chunk_id"], h.get("effective_date", "")))
    for (doc_id, unit), entries in sorted(unit_vals.items()):
        distinct_dates = {e[2] for e in entries}
        distinct_nums = {e[0] for e in entries}
        if len(distinct_dates) > 1 and len(distinct_nums) > 1:
            conflicts.append({
                "type": "conflicting_value",
                "doc_id": doc_id,
                "unit": unit,
                "values": sorted(distinct_nums),
                "effective_dates": sorted(distinct_dates),
            })
    return conflicts


def _format_evidence(hits: Sequence[dict]) -> str:
    blocks = []
    for h in hits:
        blocks.append(
            f"[chunk_id={h['chunk_id']} doc_id={h['doc_id']} "
            f"effective_date={h['effective_date']} source_uri={h['source_uri']} "
            f"section={h.get('section', '')}]\n{h['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _parse_json_reply(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        raise ValueError("LLM response did not contain a JSON object")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM JSON payload must be an object")
    return data


def _http_post_json(url: str, headers: dict, payload: dict, timeout_s: float, max_retries: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                raise
            time.sleep(min(2.0 ** attempt * 0.2, 4.0))
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            if attempt == max_retries:
                raise
            time.sleep(min(2.0 ** attempt * 0.2, 4.0))
    raise RuntimeError(f"LLM HTTP request failed: {last_err}")


def _build_citations_from_claims(claims: Sequence[dict], hits: Sequence[dict]) -> list[dict]:
    by_chunk = {h["chunk_id"]: h for h in hits}
    cites: list[dict] = []
    for cl in claims:
        if not isinstance(cl, dict):
            continue
        cid = cl.get("chunk_id", "")
        h = by_chunk.get(cid)
        if not h:
            cites.append({
                "chunk_id": cid,
                "doc_id": cl.get("doc_id", ""),
                "source_uri": "",
                "effective_date": "",
                "section": "",
                "checksum": "",
                "span": [],
                "claim": cl.get("claim", ""),
                "quote_parts": [cl["quote"]] if cl.get("quote") else [],
            })
            continue
        quote = cl.get("quote", "")
        cites.append({
            "chunk_id": h["chunk_id"],
            "doc_id": h["doc_id"],
            "source_uri": h["source_uri"],
            "effective_date": h["effective_date"],
            "section": h.get("section", ""),
            "checksum": h["checksum"],
            "span": h.get("span", []),
            "claim": cl.get("claim", ""),
            "quote_parts": [quote] if quote else [],
        })
    return cites


class ExtractiveProvider:
    """Explicit offline baseline: quotes highest-overlap sentences (NOT an LLM)."""

    provider = "extractive"
    model_id = "extractive_v1"
    prompt_version = PROMPT_VERSION
    is_llm = False

    def generate(self, question: str, hits: Sequence[dict], conflicts: Sequence[dict] = ()) -> dict:
        if not hits:
            return {
                "abstained": True,
                "answer": ABSTAIN_TEXT,
                "citations": [],
                "claims": [],
                "has_conflict": bool(conflicts),
                "uncertainty": "insufficient_evidence",
            }
        top = hits[0]
        q = set(tokens(question))
        body = "\n".join(l for l in top["text"].splitlines() if not l.startswith("#"))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
        best = max(range(len(sentences)), key=lambda i: len(q & set(tokens(sentences[i]))), default=0)
        parts = sentences[best:best + 2]
        quote = " ".join(parts)
        cite = {
            f: top[f]
            for f in ("chunk_id", "doc_id", "source_uri", "effective_date", "section", "checksum")
        }
        cite["span"] = top.get("span", [])
        cite["quote_parts"] = parts
        cite["claim"] = quote
        uncertainty = "conflicting_versions" if conflicts else "none"
        return {
            "abstained": False,
            "answer": quote,
            "citations": [cite],
            "claims": [{"claim": s, "chunk_id": top["chunk_id"], "doc_id": top["doc_id"], "quote": s} for s in parts],
            "has_conflict": bool(conflicts),
            "uncertainty": uncertainty,
        }

    def raw_json(self, system: str, user: str) -> str:
        raise NotImplementedError("ExtractiveProvider does not support free-form LLM judge prompts")


class OpenAICompatibleProvider:
    """Real OpenAI-compatible Chat Completions REST API provider."""

    provider = "openai"
    is_llm = True

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 15.0,
        max_retries: int = 2,
        temperature: float = 0.0,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for openai LLM provider")
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.prompt_version = PROMPT_VERSION

    def raw_json(self, system: str, user: str) -> str:
        res = _http_post_json(
            f"{self.base_url}/chat/completions",
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            {
                "model": self.model_id,
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )
        return res["choices"][0]["message"]["content"]

    def generate(self, question: str, hits: Sequence[dict], conflicts: Sequence[dict] = ()) -> dict:
        if not hits:
            return {
                "abstained": True, "answer": ABSTAIN_TEXT, "citations": [], "claims": [],
                "has_conflict": bool(conflicts), "uncertainty": "insufficient_evidence",
            }
        user = f"Question: {question}\n\nDetected conflicts: {json.dumps(list(conflicts))}\n\nEvidence:\n{_format_evidence(hits)}"
        parsed = _parse_json_reply(self.raw_json(SYSTEM_PROMPT, user))
        abstained = bool(parsed.get("abstained", False))
        claims = parsed.get("claims", []) if not abstained else []
        return {
            "abstained": abstained,
            "answer": ABSTAIN_TEXT if abstained else str(parsed.get("answer", "")),
            "citations": [] if abstained else _build_citations_from_claims(claims, hits),
            "claims": claims,
            "has_conflict": bool(parsed.get("has_conflict", bool(conflicts))),
            "uncertainty": str(parsed.get("uncertainty", "none")),
        }


class AnthropicProvider:
    """Real Anthropic Messages REST API provider."""

    provider = "anthropic"
    is_llm = True

    def __init__(
        self,
        model_id: str = "claude-3-5-haiku-latest",
        api_key: str = "",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_s: float = 15.0,
        max_retries: int = 2,
        temperature: float = 0.0,
    ):
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for anthropic LLM provider")
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.prompt_version = PROMPT_VERSION

    def raw_json(self, system: str, user: str) -> str:
        res = _http_post_json(
            f"{self.base_url}/messages",
            {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            {
                "model": self.model_id,
                "max_tokens": 1024,
                "temperature": self.temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )
        return "".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")

    def generate(self, question: str, hits: Sequence[dict], conflicts: Sequence[dict] = ()) -> dict:
        if not hits:
            return {
                "abstained": True, "answer": ABSTAIN_TEXT, "citations": [], "claims": [],
                "has_conflict": bool(conflicts), "uncertainty": "insufficient_evidence",
            }
        user = f"Question: {question}\n\nDetected conflicts: {json.dumps(list(conflicts))}\n\nEvidence:\n{_format_evidence(hits)}"
        parsed = _parse_json_reply(self.raw_json(SYSTEM_PROMPT, user))
        abstained = bool(parsed.get("abstained", False))
        claims = parsed.get("claims", []) if not abstained else []
        return {
            "abstained": abstained,
            "answer": ABSTAIN_TEXT if abstained else str(parsed.get("answer", "")),
            "citations": [] if abstained else _build_citations_from_claims(claims, hits),
            "claims": claims,
            "has_conflict": bool(parsed.get("has_conflict", bool(conflicts))),
            "uncertainty": str(parsed.get("uncertainty", "none")),
        }


class OllamaProvider:
    """Real local Ollama `/api/chat` REST provider."""

    provider = "ollama"
    is_llm = True

    def __init__(
        self,
        model_id: str = "llama3.1:8b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 30.0,
        max_retries: int = 1,
        temperature: float = 0.0,
    ):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.prompt_version = PROMPT_VERSION

    def raw_json(self, system: str, user: str) -> str:
        res = _http_post_json(
            f"{self.base_url}/api/chat",
            {"Content-Type": "application/json"},
            {
                "model": self.model_id,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.temperature},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )
        return res["message"]["content"]

    def generate(self, question: str, hits: Sequence[dict], conflicts: Sequence[dict] = ()) -> dict:
        if not hits:
            return {
                "abstained": True, "answer": ABSTAIN_TEXT, "citations": [], "claims": [],
                "has_conflict": bool(conflicts), "uncertainty": "insufficient_evidence",
            }
        user = f"Question: {question}\n\nDetected conflicts: {json.dumps(list(conflicts))}\n\nEvidence:\n{_format_evidence(hits)}"
        parsed = _parse_json_reply(self.raw_json(SYSTEM_PROMPT, user))
        abstained = bool(parsed.get("abstained", False))
        claims = parsed.get("claims", []) if not abstained else []
        return {
            "abstained": abstained,
            "answer": ABSTAIN_TEXT if abstained else str(parsed.get("answer", "")),
            "citations": [] if abstained else _build_citations_from_claims(claims, hits),
            "claims": claims,
            "has_conflict": bool(parsed.get("has_conflict", bool(conflicts))),
            "uncertainty": str(parsed.get("uncertainty", "none")),
        }


def build_llm_provider(settings=None, provider: str | None = None):
    from .config import Settings

    s = settings or Settings.from_env()
    prov = (provider or s.llm_provider).lower()
    if prov in ("extractive", "local", "baseline"):
        return ExtractiveProvider()
    if prov == "openai":
        return OpenAICompatibleProvider(
            model_id=s.llm_model,
            api_key=s.openai_api_key,
            base_url=s.openai_base_url,
            timeout_s=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
            temperature=s.llm_temperature,
        )
    if prov == "anthropic":
        return AnthropicProvider(
            model_id=s.llm_model,
            api_key=s.anthropic_api_key,
            base_url=s.anthropic_base_url,
            timeout_s=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
            temperature=s.llm_temperature,
        )
    if prov == "ollama":
        return OllamaProvider(
            model_id=s.llm_model,
            base_url=s.ollama_base_url,
            timeout_s=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
            temperature=s.llm_temperature,
        )
    raise ValueError(f"unsupported LLM provider: {prov}")
