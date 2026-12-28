"""Pluggable embedding providers, batching, caching, and vector validation.

Default offline backend: `hash256_v1` (deterministic character-trigram hashing,
NOT a semantic model). Optional real semantic backends:
  - `sentence-transformers` (requires `pip install sentence-transformers`)
  - `openai` (OpenAI-compatible REST API; requires `OPENAI_API_KEY`)
"""
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

EMBEDDING_MODEL = "hash256_v1"
DIM = 256
STOP = set(
    "a an and are as at be by can do does for from how i if in is it its of on or "
    "should the to was we what when which who why will with you your "
    "long often much many before required".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[_\-.][a-z0-9]+)*", text.lower()) if t not in STOP]


def validate_vector(vec, expected_dim: int | None = None) -> list[float]:
    """Validate 1D finite real vector and expected dimensionality."""
    if not isinstance(vec, (list, tuple, np.ndarray)):
        raise ValueError(f"embedding must be sequence/ndarray, got {type(vec).__name__}")
    arr = np.asarray(vec)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"embedding must be non-empty 1D vector, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"embedding must contain numeric values, got dtype {arr.dtype}")
    if isinstance(vec, (list, tuple)) and any(isinstance(x, bool) for x in vec):
        raise ValueError("embedding must not contain boolean values")
    if expected_dim is not None and expected_dim > 0 and arr.size != expected_dim:
        raise ValueError(f"embedding dimension mismatch: expected {expected_dim}, got {arr.size}")
    arr_f = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("embedding contains NaN or Inf values")
    return [float(x) for x in arr_f.tolist()]


def hash256_embed(text: str) -> list[float]:
    """Offline, deterministic character-trigram hashing. NOT a semantic model."""
    v = [0.0] * DIM
    for t in tokens(text):
        padded = f" {t} "
        for i in range(len(padded) - 2):
            v[zlib.crc32(padded[i:i + 3].encode()) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingCache:
    """Thread-safe content-addressed disk cache storing float32 vectors."""

    def __init__(self, cache_dir: str, model_id: str):
        self.model_key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16]
        self.base = Path(cache_dir) / self.model_key
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _path(self, text: str) -> Path:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return self.base / h[:2] / f"{h}.f32"

    def get(self, text: str, expected_dim: int | None = None) -> list[float] | None:
        p = self._path(text)
        if not p.exists():
            with self._lock:
                self.misses += 1
            return None
        try:
            raw = p.read_bytes()
            arr = np.frombuffer(raw, dtype=np.float32)
            vec = validate_vector(arr, expected_dim)
            with self._lock:
                self.hits += 1
            return vec
        except Exception:
            with self._lock:
                self.misses += 1
            return None

    def put(self, text: str, vec: Sequence[float]) -> None:
        validated = validate_vector(vec)
        p = self._path(text)
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(validated, dtype=np.float32)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        with self._lock:
            tmp.write_bytes(arr.tobytes())
            os.replace(tmp, p)


class Hash256Embedder:
    """Legacy deterministic trigram hashing baseline (offline, zero downloads)."""

    model_id = EMBEDDING_MODEL
    dim = DIM
    is_semantic = False

    def __init__(self, cache: EmbeddingCache | None = None):
        self.cache = cache

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            cached = self.cache.get(t, self.dim) if self.cache else None
            if cached is not None:
                out.append(cached)
                continue
            v = validate_vector(hash256_embed(t), self.dim)
            if self.cache:
                self.cache.put(t, v)
            out.append(v)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text], batch_size=1)[0]


class SentenceTransformerEmbedder:
    """Real semantic embedding provider backed by `sentence-transformers`."""

    is_semantic = True

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        expected_dim: int | None = None,
        cache: EmbeddingCache | None = None,
        device: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. Install with: "
                "pip install -r requirements-ml.txt"
            ) from e
        self.model_id = model_id
        self._model = SentenceTransformer(model_id, device=device)
        detected = int(self._model.get_sentence_embedding_dimension())
        if expected_dim and expected_dim > 0 and detected != expected_dim:
            raise ValueError(
                f"model {model_id} has dim {detected}, expected {expected_dim}"
            )
        self.dim = detected
        self.cache = cache

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_txt: list[str] = []
        for i, t in enumerate(texts):
            cached = self.cache.get(t, self.dim) if self.cache else None
            if cached is not None:
                results[i] = cached
            else:
                missing_idx.append(i)
                missing_txt.append(t)
        if missing_txt:
            vecs = self._model.encode(
                missing_txt,
                batch_size=max(1, batch_size),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for idx, raw_vec in zip(missing_idx, vecs):
                v = validate_vector(raw_vec, self.dim)
                if self.cache:
                    self.cache.put(texts[idx], v)
                results[idx] = v
        return [r for r in results if r is not None]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text], batch_size=1)[0]


class OpenAIEmbedder:
    """Real OpenAI-compatible HTTP REST embedding client with batching & retries."""

    is_semantic = True

    def __init__(
        self,
        model_id: str = "text-embedding-3-small",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        expected_dim: int | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        cache: EmbeddingCache | None = None,
    ):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for openai embedding provider")
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.dim = expected_dim or 0
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.cache = cache

    def _call_batch(self, batch: Sequence[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model_id, "input": list(batch)}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/embeddings"
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                items = sorted(body["data"], key=lambda x: x["index"])
                if len(items) != len(batch):
                    raise ValueError(f"expected {len(batch)} embeddings, got {len(items)}")
                out = []
                for item in items:
                    v = validate_vector(item["embedding"], self.dim or None)
                    if not self.dim:
                        self.dim = len(v)
                    norm = math.sqrt(sum(x * x for x in v)) or 1.0
                    out.append([x / norm for x in v])
                return out
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise
                time.sleep(min(2.0 ** attempt * 0.2, 4.0))
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                if attempt == self.max_retries:
                    raise
                time.sleep(min(2.0 ** attempt * 0.2, 4.0))
        raise RuntimeError(f"embedding request failed: {last_err}")

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_txt: list[str] = []
        for i, t in enumerate(texts):
            cached = self.cache.get(t, self.dim or None) if self.cache else None
            if cached is not None:
                if not self.dim:
                    self.dim = len(cached)
                results[i] = cached
            else:
                missing_idx.append(i)
                missing_txt.append(t)
        bs = max(1, batch_size)
        for start in range(0, len(missing_txt), bs):
            chunk_txt = missing_txt[start:start + bs]
            chunk_idx = missing_idx[start:start + bs]
            vecs = self._call_batch(chunk_txt)
            for idx, v in zip(chunk_idx, vecs):
                if self.cache:
                    self.cache.put(texts[idx], v)
                results[idx] = v
        return [r for r in results if r is not None]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text], batch_size=1)[0]


def build_embedder(settings=None, provider: str | None = None, cache_dir: str | None = None):
    from .config import Settings

    s = settings or Settings.from_env()
    prov = (provider or s.embedding_provider).lower()
    use_cache = s.embed_cache_enabled if cache_dir is None else bool(cache_dir)
    cdir = cache_dir if cache_dir is not None else s.embed_cache_dir
    cache = EmbeddingCache(cdir, s.embedding_model) if use_cache else None
    if prov in ("hash256", "local", "legacy"):
        return Hash256Embedder(cache=cache)
    if prov in ("sentence-transformers", "st", "hf"):
        return SentenceTransformerEmbedder(
            model_id=s.embedding_model,
            expected_dim=s.embedding_dim or None,
            cache=cache,
        )
    if prov == "openai":
        return OpenAIEmbedder(
            model_id=s.embedding_model,
            api_key=s.openai_api_key,
            base_url=s.openai_base_url,
            expected_dim=s.embedding_dim or None,
            timeout_s=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
            cache=cache,
        )
    raise ValueError(f"unsupported embedding provider: {prov}")
