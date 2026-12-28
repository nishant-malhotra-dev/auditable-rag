"""Immutable versioned index files + vector store persistence + atomic alias/canary pointers."""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

_ALIAS_LOCK = threading.RLock()

from .embeddings import (
    DIM,
    EMBEDDING_MODEL,
    STOP,
    Hash256Embedder,
    hash256_embed,
    tokens,
    validate_vector,
)
from .ingest import CHUNK_STRATEGY, chunk
from .vector_store import build_vector_store, load_vector_store


def embed(text):
    """Backward-compatible helper for offline deterministic hash256_v1 embedding."""
    return hash256_embed(text)


def _atomic_write(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.01 * (2 ** attempt))


def _audit(root, event: str, **fields):
    p = Path(root) / "audit.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": round(time.time(), 4), "event": event, **fields}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def read_audit_log(root):
    p = Path(root) / "audit.jsonl"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build(
    docs,
    root,
    max_chars=900,
    overlap=120,
    embedder=None,
    vector_backend: str = "numpy",
    batch_size: int = 32,
):
    chunks = [c for d in docs for c in chunk(d, max_chars, overlap)]
    if not chunks:
        raise ValueError("refusing to build an empty index")
    emb = embedder or Hash256Embedder(cache=None)
    texts = [c["section"] + "\n" + c["text"] for c in chunks]
    vectors = emb.embed_texts(texts, batch_size=batch_size)
    if len(vectors) != len(chunks):
        raise ValueError(f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks")
    dim = len(validate_vector(vectors[0], emb.dim or None))
    for c, v in zip(chunks, vectors):
        c["vector"] = validate_vector(v, dim)
        c["embedding_model_v"] = emb.model_id
        c["chunk_strategy_v"] = CHUNK_STRATEGY
    body = {
        "embedding_model_v": emb.model_id,
        "embedding_dim": dim,
        "embedding_is_semantic": bool(getattr(emb, "is_semantic", False)),
        "chunk_strategy_v": CHUNK_STRATEGY,
        "vector_backend": vector_backend,
        "max_chars": max_chars,
        "overlap": overlap,
        "chunks": chunks,
    }
    blob = json.dumps(body, sort_keys=True).encode("utf-8")
    # Hash of the whole content: text, ACL, date, source, model and config changes all count.
    version = "idx_" + hashlib.sha256(blob).hexdigest()[:16]
    root_p = Path(root)
    root_p.mkdir(parents=True, exist_ok=True)
    path = root_p / f"{version}.json"
    if not path.exists():
        _atomic_write(path, blob)
    vs_dir = root_p / f"{version}_vs"
    if not (vs_dir / "vector_meta.json").exists():
        store = build_vector_store(vectors, backend=vector_backend, expected_dim=dim)
        store.save(vs_dir)
    return version


def load(root, version):
    if not re.fullmatch(r"idx_[0-9a-f]{16}", version):
        raise ValueError("bad index version")
    root_p = Path(root)
    blob = (root_p / f"{version}.json").read_bytes()
    if "idx_" + hashlib.sha256(blob).hexdigest()[:16] != version:
        raise ValueError("index file does not match its version hash")
    data = json.loads(blob)
    vs_dir = root_p / f"{version}_vs"
    backend = data.get("vector_backend", "numpy")
    store = None
    if (vs_dir / "vector_meta.json").exists():
        store = load_vector_store(vs_dir, backend=backend)
    elif data.get("chunks") and "vector" in data["chunks"][0]:
        # Recovery path: reconstruct vectorized store from verified JSON blob.
        store = build_vector_store(
            [c["vector"] for c in data["chunks"]],
            backend="numpy",
            expected_dim=data.get("embedding_dim"),
        )
    return {**data, "version": version, "_vector_store": store}


def alias(root):
    p = Path(root) / "alias.json"
    with _ALIAS_LOCK:
        if not p.exists():
            return {"active": None, "history": [], "canary": None}
        state = json.loads(p.read_text(encoding="utf-8"))
    state.setdefault("history", [])
    state.setdefault("canary", None)
    return state


def _save(root, state):
    with _ALIAS_LOCK:
        _atomic_write(Path(root) / "alias.json", json.dumps(state).encode("utf-8"))


def promote(root, version, actor="cli", reason="gate_passed"):
    load(root, version)
    s = alias(root)
    prev = s["active"]
    if prev != version:
        if prev:
            s["history"].append(prev)
        s["active"] = version
    if s.get("canary") and s["canary"].get("version") == version:
        s["canary"] = None
    _save(root, s)
    if prev != version:
        _audit(root, "promote", version=version, previous=prev, actor=actor, reason=reason)


def rollback(root, actor="cli", reason="rollback"):
    """Stack semantics: each call goes one promotion further back."""
    s = alias(root)
    if not s["history"]:
        raise RuntimeError("no earlier version")
    target = s["history"].pop()
    load(root, target)
    prev = s["active"]
    s["active"] = target
    s["canary"] = None
    _save(root, s)
    _audit(root, "rollback", version=target, previous=prev, actor=actor, reason=reason)
    return target


def set_canary(root, version, weight: float, actor="cli"):
    if not (0.0 < weight <= 1.0):
        raise ValueError("canary weight must be in (0, 1]")
    load(root, version)
    s = alias(root)
    if not s["active"]:
        raise RuntimeError("cannot set canary without an active index")
    s["canary"] = {"version": version, "weight": round(float(weight), 4)}
    _save(root, s)
    _audit(root, "set_canary", version=version, weight=s["canary"]["weight"], active=s["active"], actor=actor)


def clear_canary(root, actor="cli", reason="cleared"):
    s = alias(root)
    old = s.get("canary")
    s["canary"] = None
    _save(root, s)
    if old:
        _audit(root, "clear_canary", canary=old, active=s["active"], actor=actor, reason=reason)


def resolve_version(root, routing_key: str | None = None) -> tuple[str | None, bool]:
    """Resolve active or canary index deterministically from routing_key."""
    s = alias(root)
    canary = s.get("canary")
    if canary and s.get("active") and routing_key:
        bucket = int(hashlib.sha256(routing_key.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
        if bucket < canary["weight"]:
            return canary["version"], True
    return s.get("active"), False
