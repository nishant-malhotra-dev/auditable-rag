"""Environment-based runtime configuration."""
import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Storage
    root: str = "var"
    docs_dir: str = "data/docs"
    golden_path: str = "evals/golden.jsonl"
    principals_path: str = "config/principals.json"
    embed_cache_dir: str = "var/embed_cache"
    embed_cache_enabled: bool = True

    # Chunking & Embedding
    max_chars: int = 900
    overlap: int = 120
    embedding_provider: str = "hash256"  # hash256 | sentence-transformers | openai
    embedding_model: str = "hash256_v1"
    embedding_dim: int = 256
    embedding_batch_size: int = 32
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    # Vector Store
    vector_backend: str = "numpy"  # numpy | faiss | qdrant
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "auditable_rag"

    # Retrieval & Reranking
    reranker_provider: str = "lexical"  # lexical | cross-encoder
    reranker_model: str = "lexical_coverage_v1"
    top_k: int = 5
    candidate_k: int = 20
    max_chunks_per_doc: int = 3
    dedup_jaccard: float = 0.90
    max_context_tokens: int = 1200
    min_coverage: float = 0.6

    # LLM Generation & Faithfulness
    llm_provider: str = "extractive"  # extractive | openai | anthropic | ollama
    llm_model: str = "extractive_v1"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_timeout_s: float = 15.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.0
    judge_provider: str = "lexical"  # lexical | nli | llm
    judge_model: str = "lexical_baseline_v1"

    # Server & Reliability
    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout_s: float = 20.0
    max_body_bytes: int = 10_000
    rate_limit_rps: float = 50.0
    rate_limit_burst: int = 100
    hmac_key: str = ""
    sample_pct: int = 10

    # Promotion Gates (initial engineering targets)
    gate_floors: dict = field(default_factory=lambda: {
        "recall_at_5": 0.85,
        "mrr": 0.75,
        "ndcg_at_5": 0.75,
        "faithfulness": 0.90,
        "answer_relevance": 0.85,
        "citation_accuracy": 0.95,
        "abstention_accuracy": 0.90,
    })

    @classmethod
    def from_env(cls) -> "Settings":
        emb_provider = os.environ.get("RAG_EMBEDDING_PROVIDER", "hash256").strip().lower()
        default_emb_model = {
            "hash256": "hash256_v1",
            "sentence-transformers": "BAAI/bge-small-en-v1.5",
            "openai": "text-embedding-3-small",
        }.get(emb_provider, "hash256_v1")
        rerank_provider = os.environ.get("RAG_RERANKER_PROVIDER", "lexical").strip().lower()
        default_rerank = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
            if rerank_provider == "cross-encoder"
            else "lexical_coverage_v1"
        )
        llm_provider = os.environ.get("RAG_LLM_PROVIDER", "extractive").strip().lower()
        default_llm = {
            "extractive": "extractive_v1",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
            "ollama": "llama3.1:8b",
        }.get(llm_provider, "extractive_v1")
        judge_provider = os.environ.get("RAG_JUDGE_PROVIDER", "lexical").strip().lower()
        default_judge = {
            "lexical": "lexical_baseline_v1",
            "nli": "cross-encoder/nli-deberta-v3-small",
            "llm": default_llm,
        }.get(judge_provider, "lexical_baseline_v1")
        return cls(
            root=os.environ.get("RAG_ROOT", "var"),
            docs_dir=os.environ.get("RAG_DOCS_DIR", "data/docs"),
            golden_path=os.environ.get("RAG_GOLDEN_PATH", "evals/golden.jsonl"),
            principals_path=os.environ.get("RAG_PRINCIPALS_PATH", "config/principals.json"),
            embed_cache_dir=os.environ.get("RAG_EMBED_CACHE_DIR", "var/embed_cache"),
            embed_cache_enabled=_env_bool("RAG_EMBED_CACHE_ENABLED", True),
            max_chars=_env_int("RAG_MAX_CHARS", 900),
            overlap=_env_int("RAG_OVERLAP", 120),
            embedding_provider=emb_provider,
            embedding_model=os.environ.get("RAG_EMBEDDING_MODEL", default_emb_model),
            embedding_dim=_env_int("RAG_EMBEDDING_DIM", 256 if emb_provider == "hash256" else 0),
            embedding_batch_size=_env_int("RAG_EMBEDDING_BATCH_SIZE", 32),
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            vector_backend=os.environ.get("RAG_VECTOR_BACKEND", "numpy").strip().lower(),
            qdrant_url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
            qdrant_api_key=os.environ.get("QDRANT_API_KEY", ""),
            qdrant_collection=os.environ.get("RAG_QDRANT_COLLECTION", "auditable_rag"),
            reranker_provider=rerank_provider,
            reranker_model=os.environ.get("RAG_RERANKER_MODEL", default_rerank),
            top_k=_env_int("RAG_TOP_K", 5),
            candidate_k=_env_int("RAG_CANDIDATE_K", 20),
            max_chunks_per_doc=_env_int("RAG_MAX_CHUNKS_PER_DOC", 3),
            dedup_jaccard=_env_float("RAG_DEDUP_JACCARD", 0.90),
            max_context_tokens=_env_int("RAG_MAX_CONTEXT_TOKENS", 1200),
            min_coverage=_env_float("RAG_MIN_COVERAGE", 0.6),
            llm_provider=llm_provider,
            llm_model=os.environ.get("RAG_LLM_MODEL", default_llm),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            anthropic_base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/"),
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            llm_timeout_s=_env_float("RAG_LLM_TIMEOUT_S", 15.0),
            llm_max_retries=_env_int("RAG_LLM_MAX_RETRIES", 2),
            llm_temperature=_env_float("RAG_LLM_TEMPERATURE", 0.0),
            judge_provider=judge_provider,
            judge_model=os.environ.get("RAG_JUDGE_MODEL", default_judge),
            host=os.environ.get("RAG_HOST", "127.0.0.1"),
            port=_env_int("RAG_PORT", 8000),
            request_timeout_s=_env_float("RAG_REQUEST_TIMEOUT_S", 20.0),
            max_body_bytes=_env_int("RAG_MAX_BODY_BYTES", 10_000),
            rate_limit_rps=_env_float("RAG_RATE_LIMIT_RPS", 50.0),
            rate_limit_burst=_env_int("RAG_RATE_LIMIT_BURST", 100),
            hmac_key=os.environ.get("RAG_HMAC_KEY", ""),
            sample_pct=_env_int("RAG_SAMPLE_PCT", 10),
        )
