"""Production-oriented HTTP API with health/readiness/metrics, auth, rate limiting, and graceful shutdown."""
import hmac
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import index as ix, telemetry


class _RAGHTTPServer(ThreadingHTTPServer):
    """HTTP server with raised listen backlog for burst concurrency."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True
from .logging_utils import get_logger, log_event
from .query import answer


class _RateLimiter:
    """Thread-safe per-token token-bucket rate limiter."""

    def __init__(self, rps: float = 50.0, burst: int = 100):
        self.rps = max(0.0, float(rps))
        self.burst = max(1, int(burst))
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> tuple[bool, float]:
        if self.rps <= 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - last) * self.rps)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return True, 0.0
            wait_s = (1.0 - tokens) / self.rps
            self._buckets[key] = (tokens, now)
            return False, wait_s


def _lookup_principal(principals: dict, candidate: str):
    """Constant-time token lookup across server-side principal map."""
    found = None
    for tok, who in principals.items():
        if hmac.compare_digest(tok.encode("utf-8"), candidate.encode("utf-8")):
            found = who
    return found


def make_server(
    root,
    principals,
    log_path,
    hmac_key: bytes,
    host="127.0.0.1",
    port=8000,
    rate_limit_rps: float = 1000.0,
    rate_limit_burst: int = 2000,
    request_timeout_s: float = 20.0,
    max_body_bytes: int = 10_000,
    embedder=None,
    reranker=None,
    llm_provider=None,
    judge=None,
    sample_pct: int = 10,
):
    cache: dict[str, dict] = {}
    cache_lock = threading.Lock()
    issued: dict[str, str] = {}
    issued_lock = threading.Lock()
    limiter = _RateLimiter(rps=rate_limit_rps, burst=rate_limit_burst)
    logger = get_logger("rag.server")
    stats_lock = threading.Lock()
    stats = {
        "requests_total": 0,
        "errors_total": 0,
        "rate_limited_total": 0,
        "unauthorized_total": 0,
        "canary_requests_total": 0,
        "started_at": time.time(),
    }

    def _get_index(version: str) -> dict:
        with cache_lock:
            if version not in cache:
                cache[version] = ix.load(root, version)
            return cache[version]

    def _async_sample_eval(rid: str, question: str, ans_text: str, hits: list[dict]):
        if not judge:
            return
        try:
            score = judge.score(question, ans_text, hits)
            telemetry.log_sample_eval(log_path, rid, score)
        except Exception as e:
            log_event(logger, "sample_eval_error", request_id=rid, error=type(e).__name__)

    class Handler(BaseHTTPRequestHandler):
        timeout = request_timeout_s

        def log_message(self, *a):
            pass

        def reply(self, code, body, extra_headers: dict | None = None):
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "uptime_s": round(time.time() - stats["started_at"], 2)})
            if self.path == "/ready":
                state = ix.alias(root)
                active = state.get("active")
                if not active:
                    return self.reply(503, {"ready": False, "reason": "no promoted index"})
                try:
                    _get_index(active)
                except Exception as e:
                    return self.reply(503, {"ready": False, "reason": f"index load error: {type(e).__name__}"})
                return self.reply(200, {"ready": True, "active_index": active, "canary": state.get("canary")})
            if self.path == "/metrics":
                with stats_lock:
                    snap = dict(stats)
                snap["active_index"] = ix.alias(root).get("active")
                snap["telemetry"] = telemetry.summarize(log_path, sample_pct=sample_pct)
                return self.reply(200, snap)
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            with stats_lock:
                stats["requests_total"] += 1
            auth = self.headers.get("Authorization") or ""
            token = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else ""
            who = _lookup_principal(principals, token) if token else None
            if not who:
                with stats_lock:
                    stats["unauthorized_total"] += 1
                return self.reply(401, {"error": "unauthorized"})

            allowed, wait_s = limiter.allow(token)
            if not allowed:
                with stats_lock:
                    stats["rate_limited_total"] += 1
                return self.reply(
                    429,
                    {"error": "rate limit exceeded"},
                    {"Retry-After": f"{max(0.05, wait_s):.2f}"},
                )

            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= max_body_bytes:
                    raise ValueError
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise ValueError
                if self.path == "/feedback":
                    rid = body["request_id"]
                    with issued_lock:
                        tenant = issued.get(rid)
                    if tenant != who["tenant"] or type(body["up"]) is not bool:
                        raise ValueError
                    telemetry.log_feedback(log_path, rid, who["tenant"], body["up"])
                    return self.reply(200, {"ok": True})
                if self.path != "/query":
                    return self.reply(404, {"error": "not found"})
                question = body["question"]
                if not isinstance(question, str) or not question.strip():
                    raise ValueError
                metadata_filter = body.get("metadata_filter")
                if metadata_filter is not None and not isinstance(metadata_filter, dict):
                    raise ValueError
                top_k = body.get("k", 5)
                if type(top_k) is not int or not (1 <= top_k <= 50):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {"error": "bad request"})

            routing_key = hmac.new(hmac_key, question.encode("utf-8"), "sha256").hexdigest()
            version, is_canary = ix.resolve_version(root, routing_key=routing_key)
            if not version:
                return self.reply(503, {"error": "no promoted index"})
            if is_canary:
                with stats_lock:
                    stats["canary_requests_total"] += 1

            t0 = time.perf_counter()
            try:
                idx = _get_index(version)
                result = answer(
                    idx,
                    question,
                    who["tenant"],
                    who["groups"],
                    k=top_k,
                    metadata_filter=metadata_filter,
                    embedder=embedder,
                    reranker=reranker,
                    llm_provider=llm_provider,
                )
            except Exception as e:
                with stats_lock:
                    stats["errors_total"] += 1
                ms = (time.perf_counter() - t0) * 1000.0
                telemetry.log_query(log_path, hmac_key, question, {}, ms, who["tenant"], error=type(e).__name__, canary=is_canary)
                log_event(logger, "query_error", error=type(e).__name__, index=version, tenant=who["tenant"])
                return self.reply(502, {"error": "upstream failure"})

            ms = (time.perf_counter() - t0) * 1000.0
            hits = result.pop("retrieved")
            rid = telemetry.log_query(
                log_path,
                hmac_key,
                question,
                {**result, "retrieved": hits},
                ms,
                who["tenant"],
                canary=is_canary,
            )
            with issued_lock:
                issued[rid] = who["tenant"]
            if judge and not result.get("abstained") and telemetry.should_sample(rid, sample_pct):
                threading.Thread(
                    target=_async_sample_eval,
                    args=(rid, question, result.get("answer", ""), hits),
                    daemon=True,
                ).start()
            log_event(
                logger,
                "query_ok",
                request_id=rid,
                tenant=who["tenant"],
                index=version,
                canary=is_canary,
                abstained=result.get("abstained"),
                latency_ms=round(ms, 2),
            )
            self.reply(200, {**result, "request_id": rid, "canary": is_canary})

    return _RAGHTTPServer((host, port), Handler)


def serve_forever_graceful(server: ThreadingHTTPServer):
    """Run server and shut down cleanly on SIGTERM/SIGINT."""
    stop_event = threading.Event()

    def _handle(signum, frame):
        if not stop_event.is_set():
            stop_event.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle)
        except ValueError:
            pass
    try:
        server.serve_forever()
    finally:
        server.server_close()
