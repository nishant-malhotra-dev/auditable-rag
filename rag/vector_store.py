"""Pluggable vector store backends with strict pre-filtered search.

Backends:
  - `numpy`: Default offline vectorized BLAS inner-product store (zero extra deps).
  - `faiss`: Real FAISS IndexFlatIP persistence & search (requires `faiss-cpu`).
  - `qdrant`: Real Qdrant REST client with payload metadata pre-filtering.
"""
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np

from .embeddings import validate_vector


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _to_norm_matrix(vectors: Sequence[Sequence[float]], expected_dim: int | None = None) -> np.ndarray:
    if not vectors:
        raise ValueError("refusing to build vector store with zero vectors")
    first = validate_vector(vectors[0], expected_dim)
    dim = len(first)
    rows = [first] + [validate_vector(v, dim) for v in vectors[1:]]
    mat = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class NumpyVectorStore:
    """Vectorized NumPy cosine/inner-product index with SHA-256 integrity checks."""

    backend = "numpy"

    def __init__(self, matrix: np.ndarray):
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError(f"invalid matrix shape: {matrix.shape}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("vector store matrix contains NaN or Inf")
        self.matrix = matrix.astype(np.float32, copy=False)
        self.dim = int(self.matrix.shape[1])
        self.count = int(self.matrix.shape[0])

    @classmethod
    def from_vectors(cls, vectors: Sequence[Sequence[float]], expected_dim: int | None = None) -> "NumpyVectorStore":
        return cls(_to_norm_matrix(vectors, expected_dim))

    def sha256(self) -> str:
        return hashlib.sha256(self.matrix.tobytes()).hexdigest()

    def save(self, directory: str | Path) -> dict:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        vec_path = d / "vectors.f32"
        raw = self.matrix.tobytes()
        _atomic_bytes(vec_path, raw)
        meta = {
            "backend": self.backend,
            "count": self.count,
            "dim": self.dim,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        _atomic_bytes(d / "vector_meta.json", json.dumps(meta, sort_keys=True).encode("utf-8"))
        return meta

    @classmethod
    def load(cls, directory: str | Path) -> "NumpyVectorStore":
        d = Path(directory)
        meta = json.loads((d / "vector_meta.json").read_text(encoding="utf-8"))
        raw = (d / "vectors.f32").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError("vector store checksum mismatch")
        arr = np.frombuffer(raw, dtype=np.float32)
        expected = meta["count"] * meta["dim"]
        if arr.size != expected:
            raise ValueError(f"vector store size mismatch: expected {expected}, got {arr.size}")
        return cls(arr.reshape(meta["count"], meta["dim"]))

    def score_subset(self, query_vec: Sequence[float], allowed_indices: Sequence[int]) -> dict[int, float]:
        """Compute inner-product similarity ONLY over pre-filtered allowed_indices."""
        if not allowed_indices:
            return {}
        qv = np.asarray(validate_vector(query_vec, self.dim), dtype=np.float32)
        norm = float(np.linalg.norm(qv))
        if norm > 0:
            qv = qv / norm
        idx_arr = np.asarray(allowed_indices, dtype=np.int64)
        scores = self.matrix[idx_arr] @ qv
        return {int(i): float(s) for i, s in zip(allowed_indices, scores)}


class FaissVectorStore:
    """Real FAISS IndexFlatIP backend with disk persistence & pre-filtered search."""

    backend = "faiss"

    def __init__(self, index, dim: int, count: int):
        self._index = index
        self.dim = dim
        self.count = count

    @classmethod
    def from_vectors(cls, vectors: Sequence[Sequence[float]], expected_dim: int | None = None) -> "FaissVectorStore":
        try:
            import faiss  # type: ignore
        except ImportError as e:
            raise ImportError(
                "faiss-cpu is not installed. Install with: pip install -r requirements-ml.txt"
            ) from e
        mat = _to_norm_matrix(vectors, expected_dim)
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        return cls(index, int(mat.shape[1]), int(mat.shape[0]))

    def save(self, directory: str | Path) -> dict:
        import faiss  # type: ignore

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / "index.faiss"
        tmp = path.with_suffix(".faiss.tmp")
        faiss.write_index(self._index, str(tmp))
        os.replace(tmp, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        meta = {"backend": self.backend, "count": self.count, "dim": self.dim, "sha256": digest}
        _atomic_bytes(d / "vector_meta.json", json.dumps(meta, sort_keys=True).encode("utf-8"))
        return meta

    @classmethod
    def load(cls, directory: str | Path) -> "FaissVectorStore":
        import faiss  # type: ignore

        d = Path(directory)
        meta = json.loads((d / "vector_meta.json").read_text(encoding="utf-8"))
        path = d / "index.faiss"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("faiss index checksum mismatch")
        index = faiss.read_index(str(path))
        return cls(index, int(meta["dim"]), int(meta["count"]))

    def score_subset(self, query_vec: Sequence[float], allowed_indices: Sequence[int]) -> dict[int, float]:
        import faiss  # type: ignore

        if not allowed_indices:
            return {}
        qv = np.asarray(validate_vector(query_vec, self.dim), dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(qv))
        if norm > 0:
            qv = qv / norm
        params = faiss.SearchParameters()
        params.sel = faiss.IDSelectorArray(np.asarray(allowed_indices, dtype=np.int64))
        k = len(allowed_indices)
        scores, ids = self._index.search(qv, k, params=params)
        return {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}


class QdrantVectorStore:
    """Real Qdrant REST client with strict payload metadata pre-filtering."""

    backend = "qdrant"

    def __init__(self, url: str, collection: str, api_key: str = "", timeout_s: float = 10.0):
        self.url = url.rstrip("/")
        self.collection = collection
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _req(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{self.url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Qdrant {method} {path} failed ({e.code}): {detail}") from e

    def ensure_collection(self, dim: int) -> None:
        self._req("PUT", f"/collections/{self.collection}", {
            "vectors": {"size": dim, "distance": "Cosine"},
        })

    def upsert(self, chunks: Sequence[dict], vectors: Sequence[Sequence[float]], index_version: str) -> None:
        mat = _to_norm_matrix(vectors)
        self.ensure_collection(int(mat.shape[1]))
        points = []
        for idx, (c, vec) in enumerate(zip(chunks, mat)):
            pid = int(hashlib.sha256(f"{index_version}:{c['chunk_id']}".encode()).hexdigest()[:15], 16)
            points.append({
                "id": pid,
                "vector": [float(x) for x in vec.tolist()],
                "payload": {
                    "index_version": index_version,
                    "chunk_idx": idx,
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "tenant_id": c["tenant_id"],
                    "acl_tags": list(c["acl_tags"]),
                    "effective_date": c["effective_date"],
                    "source_uri": c["source_uri"],
                },
            })
        self._req("PUT", f"/collections/{self.collection}/points?wait=true", {"points": points})

    def search(
        self,
        query_vec: Sequence[float],
        index_version: str,
        tenant_id: str,
        groups: Sequence[str],
        top_k: int = 20,
        metadata_filter: dict | None = None,
    ) -> list[dict]:
        must = [
            {"key": "index_version", "match": {"value": index_version}},
            {"key": "tenant_id", "match": {"value": tenant_id}},
            {"key": "acl_tags", "match": {"any": list(groups)}},
        ]
        if metadata_filter:
            for k, v in metadata_filter.items():
                if isinstance(v, (list, tuple, set)):
                    must.append({"key": k, "match": {"any": list(v)}})
                else:
                    must.append({"key": k, "match": {"value": v}})
        res = self._req("POST", f"/collections/{self.collection}/points/search", {
            "vector": validate_vector(query_vec),
            "limit": top_k,
            "with_payload": True,
            "filter": {"must": must},
        })
        return res.get("result", [])


def build_vector_store(vectors: Sequence[Sequence[float]], backend: str = "numpy", expected_dim: int | None = None):
    b = backend.lower()
    if b == "numpy":
        return NumpyVectorStore.from_vectors(vectors, expected_dim)
    if b == "faiss":
        return FaissVectorStore.from_vectors(vectors, expected_dim)
    raise ValueError(f"unsupported local vector store backend: {backend}")


def load_vector_store(directory: str | Path, backend: str = "numpy"):
    b = backend.lower()
    if b == "numpy":
        return NumpyVectorStore.load(directory)
    if b == "faiss":
        return FaissVectorStore.load(directory)
    raise ValueError(f"unsupported local vector store backend: {backend}")
