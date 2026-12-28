"""Reliability, failure-injection, security, and regression tests."""
import json
import tempfile
import threading
import unittest
import urllib.request
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag import index as ix, telemetry
from rag.embeddings import EmbeddingCache, Hash256Embedder, validate_vector
from rag.evaluate import EXTENDED_FLOORS, evaluate, gate, load_golden
from rag.faithfulness import verify_citations
from rag.ingest import load_corpus, validate
from rag.llm import OpenAICompatibleProvider, detect_conflicts
from rag.logging_utils import JsonFormatter, get_logger
from rag.query import answer
from rag.rerank import assemble_context
from rag.server import make_server
from rag.vector_store import NumpyVectorStore


GOOD = dict(
    doc_id="d", tenant_id="platform", acl_tags=["eng"],
    effective_date="2026-06-01", source_uri="demo://d",
    text="# Heading\nAudit logs are retained for 365 days in immutable storage.",
)


class _StubLLMHandler(BaseHTTPRequestHandler):
    """Explicit test fixture stubbing an OpenAI-compatible HTTP endpoint."""

    attempts = 0
    mode = "retry_then_ok"

    def log_message(self, *a):
        pass

    def do_POST(self):
        type(self).attempts += 1
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        if type(self).mode == "retry_then_ok" and type(self).attempts == 1:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"error":"temporary"}')
            return
        if type(self).mode == "always_500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"boom"}')
            return
        reply = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "abstained": False,
                        "answer": "Audit logs are retained for 365 days.",
                        "has_conflict": False,
                        "uncertainty": "none",
                        "claims": [{
                            "claim": "Audit logs are retained for 365 days.",
                            "chunk_id": "cid1",
                            "doc_id": "rfc-retention",
                            "quote": "Audit logs are retained for 365 days.",
                        }],
                    })
                }
            }]
        }
        raw = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestReliabilityAndUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.bad = load_corpus("data/corpus_v2", date(2026, 12, 29))

    def test_malformed_embeddings_rejected(self):
        for bad_vec in ([], [1.0, float("nan")], [1.0, float("inf")], [True, False], "abc", [[1.0]]):
            with self.assertRaises(ValueError):
                validate_vector(bad_vec)
        with self.assertRaises(ValueError):
            validate_vector([1.0, 2.0], expected_dim=3)
        with self.assertRaises(ValueError):
            NumpyVectorStore.from_vectors([[1.0, 2.0], [1.0, 2.0, 3.0]])

    def test_embedding_cache_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = EmbeddingCache(tmp, "hash256_v1")
            emb = Hash256Embedder(cache=cache)
            v1 = emb.embed_texts(["alpha beta gamma", "delta epsilon"])
            self.assertEqual(cache.misses, 2)
            v2 = emb.embed_texts(["alpha beta gamma", "delta epsilon"])
            self.assertEqual(cache.hits, 2)
            self.assertEqual(len(v1[0]), 256)
            self.assertAlmostEqual(v1[0][0], v2[0][0], places=5)

    def test_vector_store_persistence_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            vs = NumpyVectorStore.from_vectors([[1.0, 0.0], [0.0, 1.0]])
            vs.save(tmp)
            reloaded = NumpyVectorStore.load(tmp)
            scores = reloaded.score_subset([1.0, 0.0], [1])
            self.assertEqual(list(scores.keys()), [1])
            self.assertAlmostEqual(scores[1], 0.0, places=5)
            # Corrupt persisted vector file
            (Path(tmp) / "vectors.f32").write_bytes(b"\x00" * 16)
            with self.assertRaises(ValueError):
                NumpyVectorStore.load(tmp)

    def test_interrupted_temp_file_does_not_corrupt_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            v1 = ix.build(self.docs[:2], tmp)
            ix.promote(tmp, v1)
            # Simulate interrupted atomic write leaving a stray .tmp file
            (Path(tmp) / "alias.json.99999.tmp").write_text('{"corrupt":', encoding="utf-8")
            self.assertEqual(ix.alias(tmp)["active"], v1)
            loaded = ix.load(tmp, v1)
            self.assertEqual(loaded["version"], v1)

    def test_canary_routing_and_audit_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            v1 = ix.build(self.docs[:3], tmp)
            v2 = ix.build(self.docs[:5], tmp)
            ix.promote(tmp, v1)
            ix.set_canary(tmp, v2, weight=0.5)
            seen = {ix.resolve_version(tmp, f"req-{i}")[0] for i in range(100)}
            self.assertEqual(seen, {v1, v2})
            ix.clear_canary(tmp)
            self.assertEqual(ix.resolve_version(tmp, "req-1"), (v1, False))
            audit = ix.read_audit_log(tmp)
            self.assertGreaterEqual(len(audit), 3)

    def test_dedup_diversity_and_token_budget(self):
        chunks = [
            {"chunk_id": "c1", "doc_id": "d1", "text": "a " * 200},
            {"chunk_id": "c2", "doc_id": "d1", "text": "a " * 200},  # exact dup
            {"chunk_id": "c3", "doc_id": "d1", "text": "b " * 200},
            {"chunk_id": "c4", "doc_id": "d2", "text": "c " * 200},
            {"chunk_id": "c5", "doc_id": "d3", "text": "d " * 200},
        ]
        sel, used = assemble_context(chunks, top_k=5, max_chunks_per_doc=1, max_context_tokens=250)
        self.assertLessEqual(len(sel), 2)
        self.assertLessEqual(used, 250)
        self.assertEqual(len({c["doc_id"] for c in sel}), len(sel))

    def test_conflict_detection_and_citation_verification(self):
        hits = [
            {"chunk_id": "c1", "doc_id": "rb", "effective_date": "2026-01-01", "text": "Drain timeout is 10 seconds."},
            {"chunk_id": "c2", "doc_id": "rb", "effective_date": "2026-11-01", "text": "Drain timeout is 30 seconds."},
        ]
        conflicts = detect_conflicts(hits)
        self.assertTrue(any(c["type"] == "multiple_versions" for c in conflicts))
        self.assertTrue(any(c["type"] == "conflicting_value" for c in conflicts))

        by_id = {h["chunk_id"]: h for h in hits}
        ok = verify_citations("Drain timeout is 30 seconds.", [{"chunk_id": "c2", "doc_id": "rb", "quote_parts": ["Drain timeout is 30 seconds."]}], by_id)
        self.assertEqual(ok["citation_precision"], 1.0)
        self.assertEqual(ok["citation_coverage"], 1.0)
        bad = verify_citations("Hallucinated fact here.", [{"chunk_id": "c2", "doc_id": "rb", "quote_parts": ["not present"]}], by_id)
        self.assertEqual(bad["citation_precision"], 0.0)
        self.assertFalse(bad["faithful_quotes"])

    def test_llm_provider_retry_on_503_fixture(self):
        _StubLLMHandler.attempts = 0
        _StubLLMHandler.mode = "retry_then_ok"
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubLLMHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            llm = OpenAICompatibleProvider(
                model_id="stub", api_key="test-key",
                base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                timeout_s=5.0, max_retries=2,
            )
            hits = [{
                "chunk_id": "cid1", "doc_id": "rfc-retention", "effective_date": "2026-03-01",
                "source_uri": "demo://r", "section": "Log retention", "checksum": "abc",
                "span": [0, 35], "text": "Audit logs are retained for 365 days.",
            }]
            res = llm.generate("How long?", hits)
            self.assertEqual(_StubLLMHandler.attempts, 2)
            self.assertFalse(res["abstained"])
            self.assertEqual(res["citations"][0]["chunk_id"], "cid1")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_telemetry_alerts_and_log_redaction(self):
        alerts = telemetry.check_alerts({
            "queries": 100, "abstention_rate": 0.7, "error_rate": 0.02,
            "p95_latency_ms": 900.0, "mean_evidence_score": 0.3,
            "stale_doc_queries": 2, "mean_sampled_groundedness": 0.5,
        })
        kinds = {a["kind"] for a in alerts}
        self.assertEqual(kinds, {
            "abstention_spike", "error_rate_spike", "latency_spike",
            "retrieval_degradation", "stale_document_retrieval", "groundedness_degradation",
        })
        import logging
        rec = logging.LogRecord("rag", logging.INFO, "", 0, "evt", (), None)
        rec.fields = {"authorization": "Bearer secret", "question": "private query", "tenant": "platform"}
        rendered = JsonFormatter().format(rec)
        self.assertNotIn("secret", rendered)
        self.assertNotIn("private query", rendered)
        self.assertIn("[REDACTED]", rendered)

    def test_golden_v2_zero_leaks_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = ix.build(self.docs, tmp)
            idx = ix.load(tmp, v)
            cases = load_golden("evals/golden_v2.jsonl")
            m, d = evaluate(idx, cases)
            self.assertEqual(m["leak_count"], 0)
            self.assertEqual(d["cross_tenant_leaks"], 0)
            self.assertEqual(d["acl_violations"], 0)
            ok, reasons = gate(m, floors=EXTENDED_FLOORS)
            self.assertTrue(ok, reasons)

    def test_health_ready_metrics_and_rate_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = ix.build(self.docs[:2], tmp)
            srv = make_server(
                tmp, {"tok": {"tenant": "platform", "groups": ["eng"]}},
                Path(tmp) / "t.jsonl", b"k" * 16, port=0,
                rate_limit_rps=0.1, rate_limit_burst=1,
            )
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                self.assertEqual(urllib.request.urlopen(f"{base}/health").status, 200)
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(f"{base}/ready")
                self.assertEqual(e.exception.code, 503)
                ix.promote(tmp, v)
                self.assertEqual(urllib.request.urlopen(f"{base}/ready").status, 200)
                self.assertEqual(urllib.request.urlopen(f"{base}/metrics").status, 200)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_malformed_corpus_quarantine_rate(self):
        self.assertEqual(len(self.bad), 2)
        reasons = {r for b in self.bad for r in b["reasons"]}
        self.assertIn("INVALID_ACL_TAGS", reasons)
        self.assertIn("BAD_EFFECTIVE_DATE", reasons)


if __name__ == "__main__":
    unittest.main()
