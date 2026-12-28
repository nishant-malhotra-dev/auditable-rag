import json, tempfile, threading, unittest, urllib.request, urllib.error
from datetime import date
from pathlib import Path
from rag import index as ix
from rag.ingest import load_corpus, validate, chunk, Document
from rag.query import answer
from rag.evaluate import load_golden, evaluate, gate
from rag.server import make_server

GOOD = dict(doc_id="d", tenant_id="a", acl_tags=["eng"], effective_date="2026-01-01",
            source_uri="u", text="# H\n" + "some body text " * 5)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.bad = load_corpus("data/docs", date(2026, 12, 28))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.v = ix.build(self.docs, self.root)
        self.idx = ix.load(self.root, self.v)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bad_acl_fails_closed(self):
        for tags in ("eng", None, [], [""], [1]):
            self.assertIsNone(validate({**GOOD, "acl_tags": tags})[0], tags)
        self.assertEqual(len(self.bad), 1)

    def test_html_stray_close_tag(self):
        from rag.ingest import _Text
        p = _Text()
        p.feed("</script><script>alert(1)</script><p>ok</p>")
        self.assertNotIn("alert", "".join(p.out))
        self.assertIn("ok", "".join(p.out))

    def test_checksum_mismatch(self):
        for bad_sum in ("0", "", 0):
            self.assertIsNone(validate({**GOOD, "checksum": bad_sum})[0], bad_sum)

    def test_chunk_ids_differ_by_tenant(self):
        a, b = (validate({**GOOD, "tenant_id": t})[0] for t in "ab")
        self.assertNotEqual(chunk(a)[0]["chunk_id"], chunk(b)[0]["chunk_id"])

    def test_acl_change_changes_version(self):
        d = validate(GOOD)[0]
        e = validate({**GOOD, "acl_tags": ["hr"]})[0]
        self.assertNotEqual(ix.build([d], self.root), ix.build([e], self.root))

    def test_latest_version_only(self):
        r = answer(self.idx, "ingress controller drain connections", "platform", ["eng"])
        self.assertIn("30 seconds", r["answer"])
        self.assertFalse(any("10 seconds" in c["text"] for c in self.idx["chunks"]))

    def test_isolation(self):
        r = answer(self.idx, "payment signing key rotated", "platform", ["eng"])
        self.assertTrue(r["abstained"])
        self.assertTrue(all(h["tenant_id"] == "platform" for h in r["retrieved"]))
        d = validate({**GOOD, "acl_tags": ["e"]})[0]
        i = ix.load(self.root, ix.build([d], self.root))
        self.assertTrue(answer(i, "some body text", "a", "eng")["abstained"])

    def test_gate(self):
        m, _ = evaluate(self.idx, load_golden("evals/golden.jsonl"))
        self.assertTrue(gate(m)[0], gate(m)[1])
        self.assertFalse(gate({**m, "mrr": float("nan")})[0])
        self.assertFalse(gate({**m, "mrr": None})[0])
        self.assertFalse(gate({**m, "leak_count": 1})[0])
        self.assertFalse(gate({**m, "leak_count": False})[0])
        self.assertFalse(gate({**m, "mrr": .9}, m)[0])
        self.assertFalse(gate(m, {**m, "mrr": float("nan")})[0])

    def test_rollback_stack_and_tamper(self):
        vs = [ix.build(self.docs[:n], self.root) for n in (1, 2, 3)]
        for v in vs:
            ix.promote(self.root, v)
        self.assertEqual([ix.rollback(self.root), ix.rollback(self.root)], [vs[1], vs[0]])
        with self.assertRaises(RuntimeError):
            ix.rollback(self.root)
        (Path(self.root) / f"{vs[0]}.json").write_text("{}")
        with self.assertRaises(ValueError):
            ix.load(self.root, vs[0])

    def test_api(self):
        ix.promote(self.root, self.v)
        log = Path(self.root) / "log.jsonl"
        s = make_server(self.root, {"tok": {"tenant": "platform", "groups": ["eng"]}},
                        log, b"k" * 16, port=0)
        threading.Thread(target=s.serve_forever, daemon=True).start()

        def post(auth_header):
            req = urllib.request.Request(
                f"http://127.0.0.1:{s.server_port}/query",
                json.dumps({"question": "How long are audit logs retained?"}).encode(),
                {"Authorization": auth_header})
            return json.load(urllib.request.urlopen(req))
        try:
            self.assertIn("365", post("Bearer tok")["answer"])
            for bad_auth in ("Bearer wrong", "tok"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    post(bad_auth)
                self.assertEqual(e.exception.code, 401)
            self.assertNotIn("audit logs", log.read_text())
        finally:
            s.shutdown()
            s.server_close()


if __name__ == "__main__":
    unittest.main()
