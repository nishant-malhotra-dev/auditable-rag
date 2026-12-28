import argparse
import json
import os
import sys
from datetime import date

from . import index as ix, telemetry
from .config import Settings
from .embeddings import build_embedder
from .evaluate import EXTENDED_FLOORS, FLOORS, evaluate, gate, load_golden, save_eval_report
from .faithfulness import build_judge
from .ingest import load_corpus
from .llm import build_llm_provider
from .rerank import build_reranker


def main():
    cfg = Settings.from_env()
    p = argparse.ArgumentParser(prog="rag")
    p.add_argument(
        "cmd",
        choices=["release", "rollback", "status", "serve", "drift", "evaluate", "alerts", "canary", "promote", "audit"],
    )
    p.add_argument("--docs", default=cfg.docs_dir)
    p.add_argument("--golden", default=cfg.golden_path)
    p.add_argument("--root", default=cfg.root)
    p.add_argument("--max-chars", type=int, default=cfg.max_chars)
    p.add_argument("--overlap", type=int, default=cfg.overlap)
    p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    p.add_argument("--principals", default=cfg.principals_path)
    p.add_argument("--host", default=cfg.host)
    p.add_argument("--port", type=int, default=cfg.port)
    p.add_argument("--version", default="")
    p.add_argument("--weight", type=float, default=0.0)
    p.add_argument("--extended-gate", action="store_true")
    a = p.parse_args()
    log = os.path.join(a.root, "telemetry.jsonl")

    if a.cmd == "release":
        docs, bad = load_corpus(a.docs, a.as_of)
        os.makedirs(a.root, exist_ok=True)
        with open(os.path.join(a.root, "quarantine.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in bad)
        cases = load_golden(a.golden)
        embedder = build_embedder(cfg, cache_dir="" if not cfg.embed_cache_enabled else os.path.join(a.root, "embed_cache"))
        reranker = build_reranker(cfg)
        llm_provider = build_llm_provider(cfg)
        judge = build_judge(cfg, llm_provider=llm_provider if cfg.judge_provider == "llm" else None)
        version = ix.build(
            docs, a.root, a.max_chars, a.overlap,
            embedder=embedder, vector_backend=cfg.vector_backend, batch_size=cfg.embedding_batch_size,
        )
        metrics, detail = evaluate(
            ix.load(a.root, version), cases,
            embedder=embedder, reranker=reranker, llm_provider=llm_provider, judge=judge,
        )
        active = ix.alias(a.root)["active"]
        # Baseline is re-scored on the SAME golden set as the candidate.
        base = evaluate(
            ix.load(a.root, active), cases,
            embedder=embedder, reranker=reranker, llm_provider=llm_provider, judge=judge,
        )[0] if active else None
        floors = EXTENDED_FLOORS if a.extended_gate else FLOORS
        ok, reasons = gate(metrics, base, floors=floors)
        if ok:
            ix.promote(a.root, version, actor="release_cli", reason="gate_passed")
        else:
            ix._audit(a.root, "promotion_blocked", version=version, reasons=reasons, active=active)
        report = {
            "candidate": version,
            "documents": len(docs),
            "quarantined": bad,
            "metrics": metrics,
            "detail": detail,
            "promoted": ok,
            "reasons": reasons,
        }
        report_path = save_eval_report(a.root, version, report)
        report["report_path"] = report_path
        with open(os.path.join(a.root, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        sys.exit(0 if ok else 1)

    if a.cmd == "evaluate":
        version = a.version or ix.alias(a.root)["active"]
        if not version:
            sys.exit("no active index to evaluate")
        cases = load_golden(a.golden)
        judge = build_judge(cfg)
        metrics, detail = evaluate(ix.load(a.root, version), cases, judge=judge)
        floors = EXTENDED_FLOORS if a.extended_gate else FLOORS
        ok, reasons = gate(metrics, floors=floors)
        out = {"version": version, "passed": ok, "reasons": reasons, "metrics": metrics, "detail": detail}
        out["report_path"] = save_eval_report(a.root, version, out)
        print(json.dumps(out, indent=2))
        sys.exit(0 if ok else 1)

    if a.cmd == "rollback":
        print(ix.rollback(a.root))
    elif a.cmd == "status":
        print(json.dumps(ix.alias(a.root)))
    elif a.cmd == "audit":
        print(json.dumps(ix.read_audit_log(a.root), indent=2))
    elif a.cmd == "canary":
        if a.weight <= 0:
            ix.clear_canary(a.root)
            print(json.dumps(ix.alias(a.root)))
        else:
            if not a.version:
                sys.exit("--version required when setting canary")
            ix.set_canary(a.root, a.version, a.weight)
            print(json.dumps(ix.alias(a.root)))
    elif a.cmd == "promote":
        if not a.version:
            sys.exit("--version required for promote")
        ix.promote(a.root, a.version, actor="manual_cli", reason="explicit_promote")
        print(json.dumps(ix.alias(a.root)))
    elif a.cmd == "drift":
        print(json.dumps(telemetry.summarize(log, sample_pct=cfg.sample_pct), indent=2))
    elif a.cmd == "alerts":
        summary = telemetry.summarize(log, sample_pct=cfg.sample_pct)
        print(json.dumps({"summary": summary, "alerts": telemetry.check_alerts(summary)}, indent=2))
    else:
        from .server import make_server, serve_forever_graceful

        key = os.environ.get("RAG_HMAC_KEY", "")
        if len(key) < 16:
            sys.exit("set RAG_HMAC_KEY (16+ characters)")
        with open(a.principals, encoding="utf-8") as f:
            principals = json.load(f)
        embedder = build_embedder(cfg, cache_dir="" if not cfg.embed_cache_enabled else os.path.join(a.root, "embed_cache"))
        reranker = build_reranker(cfg)
        llm_provider = build_llm_provider(cfg)
        judge = build_judge(cfg, llm_provider=llm_provider if cfg.judge_provider == "llm" else None)
        srv = make_server(
            a.root, principals, log, key.encode("utf-8"), a.host, a.port,
            rate_limit_rps=cfg.rate_limit_rps,
            rate_limit_burst=cfg.rate_limit_burst,
            request_timeout_s=cfg.request_timeout_s,
            max_body_bytes=cfg.max_body_bytes,
            embedder=embedder,
            reranker=reranker,
            llm_provider=llm_provider,
            judge=judge,
            sample_pct=cfg.sample_pct,
        )
        serve_forever_graceful(srv)


main()
