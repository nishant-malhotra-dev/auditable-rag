"""Paraphrases written after tuning. Run: python -m evals.holdout"""
import json
from datetime import date
from rag import index as ix
from rag.ingest import load_corpus
from rag.query import answer

CASES = [  # question, groups, expected substring (None = should abstain)
    ("Grace period when the ingress is bounced?", ["eng"], "30 seconds"),
    ("Duration we keep compliance trails", ["eng"], "365 days"),
    ("Retention period for application logs", ["eng"], "14 days"),
    ("When is it safe to fail over the database?", ["oncall"], "5 seconds"),
    ("Which DNS record changes after promoting the replica?", ["oncall"], "writer DNS"),
    ("How do I restart the database?", ["eng", "oncall"], None),
    ("How long are metrics logs retained?", ["eng"], None),
]
if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        docs, _ = load_corpus("data/docs", date(2026, 12, 28))
        idx = ix.load(root, ix.build(docs, root))
        ok = 0
        for q, g, want in CASES:
            r = answer(idx, q, "platform", g)
            good = r["abstained"] if want is None else want in r["answer"]
            ok += good
            print("PASS" if good else "FAIL", q, "->", r["answer"][:80])
        print(f"{ok}/{len(CASES)} = {ok/len(CASES):.0%}")
