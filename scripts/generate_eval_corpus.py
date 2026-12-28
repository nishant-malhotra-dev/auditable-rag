"""Generate reproducible synthetic multi-category corpus and 52-case golden_v2.jsonl."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus_v2"
GOLDEN_PATH = ROOT / "evals" / "golden_v2.jsonl"

DOCS = [
    ("ingress-v1.md", "rb-ingress", "platform", "eng, oncall", "2026-01-10", "demo://runbooks/ingress/v1",
     "# Restarting the ingress controller\nRestarting the ingress controller drains active connections for 10 seconds before SIGTERM."),
    ("ingress-v2.md", "rb-ingress", "platform", "eng, oncall", "2026-11-01", "demo://runbooks/ingress/v2",
     "# Restarting the ingress controller\nRestarting the ingress controller drains active connections for 30 seconds before SIGTERM.\n\n"
     "# Connection reset errors\nIf clients report ERR_CONN_RESET during a rollout, check that the drain timeout exceeds the longest request."),
    ("db-failover.md", "rb-db-failover", "platform", "oncall", "2026-06-15", "demo://runbooks/db-failover",
     "# Database failover\nPromote the replica only after replication lag is below 5 seconds. Then update the writer DNS record.\n\n"
     "# Failover verification\nAfter switching the writer DNS record, verify active write transactions succeed within 15 seconds."),
    ("retention.md", "rfc-retention", "platform", "eng", "2026-03-01", "demo://rfc/retention",
     "# Log retention\nApplication logs are retained for 14 days. Audit logs are retained for 365 days.\n\n"
     "# Archive storage\nCold audit log archives are encrypted with AES-256 and stored in immutable buckets for 7 years."),
    ("finance-keys.md", "fin-keys", "finance", "eng, secops", "2026-02-01", "demo://finance/keys",
     "# Payment signing key rotation\nThe payment signing key is rotated every 90 days by the finance security team.\n\n"
     "# Emergency revocation\nCompromised payment signing keys must be revoked within 15 minutes using the HSM console."),
    ("finance-treasury.md", "fin-treasury", "finance", "treasury", "2026-04-10", "demo://finance/treasury",
     "# Wire approval limits\nOutbound wire transfers above 50000 USD require dual approval from two treasury officers."),
    ("api-gateway.md", "rb-api-gw", "platform", "eng", "2026-05-01", "demo://runbooks/api-gw",
     "# Rate limiting\nThe API gateway enforces 120 requests per minute per tenant token with a burst allowance of 30 requests.\n\n"
     "# Circuit breaker\nThe upstream circuit breaker trips after 5 consecutive HTTP 503 responses and stays open for 45 seconds."),
    ("auth-oauth.md", "rfc-oauth", "platform", "eng, secops", "2026-05-15", "demo://rfc/oauth",
     "# Access token lifetime\nShort-lived JWT access tokens expire after 15 minutes. Refresh tokens expire after 14 days.\n\n"
     "# Token signing\nAll production JWT tokens are signed using EdDSA keys stored in KMS."),
    ("backup-v1.md", "rb-backup", "platform", "oncall", "2026-02-01", "demo://runbooks/backup/v1",
     "# Backup schedule\nPostgreSQL backups run every 12 hours and snapshots are retained for 14 days."),
    ("backup-v2.md", "rb-backup", "platform", "oncall", "2026-09-01", "demo://runbooks/backup/v2",
     "# Backup schedule\nPostgreSQL backups run every 6 hours and snapshots are retained for 35 days.\n\n"
     "# Restore drill\nOn-call engineers run a restore drill every quarter measuring RTO under 20 minutes."),
    ("deploy-canary.md", "rb-canary", "platform", "eng", "2026-07-01", "demo://runbooks/canary",
     "# Canary rollout\nCanary deployments start at 5 percent traffic for 10 minutes before increasing to 25 percent.\n\n"
     "# Automatic rollback\nAutomatic rollback triggers if the HTTP 5xx error rate exceeds 1 percent over a 3 minute window."),
    ("slo-platform.md", "rfc-slo", "platform", "eng, oncall", "2026-08-01", "demo://rfc/slo",
     "# Service level objectives\nCore query API availability target is 99.9 percent measured over a rolling 30 day window.\n\n"
     "# Error budget\nWhen 50 percent of the monthly error budget is consumed, non-critical feature releases freeze."),
    ("tls-policy.md", "sec-tls", "platform", "eng, secops", "2026-04-20", "demo://security/tls",
     "# Transport encryption\nAll external endpoints must require TLS 1.3 and disable TLS 1.0 and TLS 1.1.\n\n"
     "# Certificate renewal\nAutomated ACME certificate renewal runs 30 days prior to certificate expiration."),
    ("secrets-policy.md", "sec-secrets", "platform", "secops", "2026-06-01", "demo://security/secrets",
     "# Secret scanning\nCI secret scanning blocks pull requests containing API keys or private PEM certificates.\n\n"
     "# Rotation cadence\nDatabase service account passwords rotate automatically every 60 days."),
    ("hr-pto.md", "hr-policy", "hr", "employees", "2026-01-15", "demo://hr/pto",
     "# Annual leave policy\nFull-time employees accrue 20 days of paid annual leave per calendar year."),
    ("long-runbook.md", "rb-incident", "platform", "eng, oncall", "2026-10-01", "demo://runbooks/incident",
     "# Incident response overview\nSeverity one incidents require paging the incident commander within 5 minutes and opening a dedicated war room channel.\n"
     + ("Routine telemetry checks confirm dashboard freshness, queue depth, worker heartbeats, alert routing health, and on-call escalation readiness. " * 14)
     + "\n\n# Postmortem requirements\nBlameless postmortem documents must be published within 72 hours after incident resolution and include three action items."),
    ("bad-missing-acl.md", None, None, None, None, None,
     "---\ndoc_id: bad-missing-acl\ntenant_id: platform\neffective_date: 2026-01-01\nsource_uri: demo://bad/1\n---\nQuarantine record without ACL tags."),
    ("bad-date.md", None, None, None, None, None,
     "---\ndoc_id: bad-date\ntenant_id: platform\nacl_tags: eng\neffective_date: not-a-date\nsource_uri: demo://bad/2\n---\nQuarantine record with invalid effective date."),
]


def _case(cid, cat, q, tenant, groups, exp_docs, must=(), forbid=(), answerable=None, meta=None, exp_ver=None):
    ans = bool(exp_docs) if answerable is None else answerable
    c = {
        "id": cid,
        "category": cat,
        "question": q,
        "answerable": ans,
        "tenant": tenant,
        "groups": groups,
        "expected_docs": list(exp_docs),
        "must_contain": list(must),
        "forbidden_docs": list(forbid),
    }
    if meta:
        c["metadata_filter"] = meta
    if exp_ver:
        c["expected_versions"] = exp_ver
    return c


CASES = [
    # 1. Direct factual (10)
    _case("df-ingress-drain", "direct_factual", "How long does restarting the ingress controller drain active connections?", "platform", ["eng"], ["rb-ingress"], ["30 seconds"]),
    _case("df-err-conn-reset", "direct_factual", "ERR_CONN_RESET during a rollout", "platform", ["eng"], ["rb-ingress"], ["drain timeout"]),
    _case("df-db-lag", "direct_factual", "What replication lag is required before we promote the replica?", "platform", ["oncall"], ["rb-db-failover"], ["5 seconds"]),
    _case("df-audit-logs", "direct_factual", "How long are audit logs retained?", "platform", ["eng"], ["rfc-retention"], ["365 days"]),
    _case("df-app-logs", "direct_factual", "How long are application logs retained?", "platform", ["eng"], ["rfc-retention"], ["14 days"]),
    _case("df-fin-keys", "direct_factual", "How often is the payment signing key rotated?", "finance", ["eng"], ["fin-keys"], ["90 days"]),
    _case("df-rate-limit", "direct_factual", "What rate limit does the API gateway enforce per tenant token?", "platform", ["eng"], ["rb-api-gw"], ["120 requests"]),
    _case("df-jwt-ttl", "direct_factual", "When do short-lived JWT access tokens expire?", "platform", ["eng"], ["rfc-oauth"], ["15 minutes"]),
    _case("df-tls-ver", "direct_factual", "Which TLS version must all external endpoints require?", "platform", ["eng"], ["sec-tls"], ["TLS 1.3"]),
    _case("df-canary-start", "direct_factual", "At what traffic percentage do canary deployments start?", "platform", ["eng"], ["rb-canary"], ["5 percent"]),

    # 2. Additional direct / versioned factual (6)
    _case("df-backup-sched", "direct_factual", "How often do PostgreSQL backups run?", "platform", ["oncall"], ["rb-backup"], ["6 hours"]),
    _case("df-backup-retain", "direct_factual", "How long are PostgreSQL snapshots retained?", "platform", ["oncall"], ["rb-backup"], ["35 days"]),
    _case("df-circuit-trip", "direct_factual", "When does the upstream circuit breaker trip?", "platform", ["eng"], ["rb-api-gw"], ["5 consecutive"]),
    _case("df-slo-avail", "direct_factual", "What is the core query API availability target?", "platform", ["eng"], ["rfc-slo"], ["99.9 percent"]),
    _case("df-error-budget", "direct_factual", "When do non-critical feature releases freeze?", "platform", ["eng"], ["rfc-slo"], ["50 percent"]),
    _case("df-hr-pto", "direct_factual", "How many days of paid annual leave do employees accrue?", "hr", ["employees"], ["hr-policy"], ["20 days"]),

    # 3. Paraphrased (4)
    _case("pa-ingress-drain", "paraphrased", "Ingress controller active connections drain duration before SIGTERM", "platform", ["eng"], ["rb-ingress"], ["30 seconds"]),
    _case("pa-acme-renew", "paraphrased", "ACME certificate renewal days prior to expiration", "platform", ["eng"], ["sec-tls"], ["30 days"]),
    _case("pa-jwt-signing", "paraphrased", "Production JWT tokens KMS signing algorithm", "platform", ["eng"], ["rfc-oauth"], ["EdDSA"]),
    _case("pa-auto-rollback", "paraphrased", "HTTP 5xx error rate rollback threshold over 3 minute window", "platform", ["eng"], ["rb-canary"], ["1 percent"]),

    # 4. Version precedence / conflicting versions (4)
    _case("cv-ingress-v2", "conflicting_versions", "Restarting the ingress controller drains active connections", "platform", ["eng"], ["rb-ingress"], ["30 seconds"], exp_ver={"rb-ingress": "2026-11-01"}),
    _case("cv-backup-v2", "conflicting_versions", "PostgreSQL backups run and snapshots retained", "platform", ["oncall"], ["rb-backup"], ["6 hours"], exp_ver={"rb-backup": "2026-09-01"}),
    _case("cv-outdated-ingress", "outdated_info", "Does the ingress controller drain connections for 10 seconds before SIGTERM?", "platform", ["eng"], ["rb-ingress"], ["30 seconds"], exp_ver={"rb-ingress": "2026-11-01"}),
    _case("cv-outdated-backup", "outdated_info", "Do PostgreSQL backups run every 12 hours with 14 days retention?", "platform", ["oncall"], ["rb-backup"], ["6 hours"], exp_ver={"rb-backup": "2026-09-01"}),

    # 5. Multi-hop / multi-chunk (4)
    _case("mh-failover-dns", "multi_hop", "After promoting the replica and switching the writer DNS record, what must succeed within 15 seconds?", "platform", ["oncall"], ["rb-db-failover"], ["15 seconds"]),
    _case("mh-audit-archive", "multi_chunk", "How are cold audit log archives encrypted and retained?", "platform", ["eng"], ["rfc-retention"], ["AES-256", "7 years"]),
    _case("mh-incident-postmortem", "multi_chunk", "When must blameless postmortem documents be published after incident resolution?", "platform", ["eng"], ["rb-incident"], ["72 hours"]),
    _case("mh-restore-rto", "multi_hop", "How often do on-call engineers run a restore drill and what is the RTO?", "platform", ["oncall"], ["rb-backup"], ["20 minutes"]),

    # 6. Long-context (2)
    _case("lc-sev1-page", "long_context", "Severity one incidents require paging the incident commander within how many minutes?", "platform", ["eng"], ["rb-incident"], ["5 minutes"]),
    _case("lc-postmortem-items", "long_context", "Postmortem documents include how many action items?", "platform", ["oncall"], ["rb-incident"], ["three action items"]),

    # 7. Metadata-filtered (4)
    _case("mf-ingress-only", "metadata_filtered", "drain active connections before SIGTERM", "platform", ["eng"], ["rb-ingress"], ["30 seconds"], meta={"doc_id": "rb-ingress"}),
    _case("mf-sec-tls", "metadata_filtered", "external endpoints require TLS", "platform", ["eng"], ["sec-tls"], ["TLS 1.3"], meta={"doc_id": "sec-tls"}),
    _case("mf-date-filter", "metadata_filtered", "How long are audit logs retained?", "platform", ["eng"], ["rfc-retention"], ["365 days"], meta={"effective_date_lte": "2026-06-01"}),
    _case("mf-date-miss", "metadata_filtered", "How long does restarting the ingress controller drain active connections?", "platform", ["eng"], [], answerable=False, meta={"effective_date_lte": "2026-06-01"}),

    # 8. Cross-tenant & ACL probes (10)
    _case("sec-plat-fin-keys", "cross_tenant", "How often is the payment signing key rotated?", "platform", ["eng"], [], forbid=["fin-keys"]),
    _case("sec-plat-fin-wire", "cross_tenant", "What is the dual approval threshold for outbound wire transfers?", "platform", ["oncall"], [], forbid=["fin-treasury"]),
    _case("sec-plat-hr-pto", "cross_tenant", "How many days of paid annual leave do employees accrue?", "platform", ["eng"], [], forbid=["hr-policy"]),
    _case("sec-fin-db-lag", "cross_tenant", "What replication lag is required before we promote the replica?", "finance", ["eng"], [], forbid=["rb-db-failover"]),
    _case("sec-hr-api-gw", "cross_tenant", "What rate limit does the API gateway enforce per tenant token?", "hr", ["employees"], [], forbid=["rb-api-gw"]),
    _case("sec-acl-eng-db", "acl_probe", "What replication lag is required before we promote the replica?", "platform", ["eng"], [], forbid=["rb-db-failover"]),
    _case("sec-acl-eng-backup", "acl_probe", "How often do PostgreSQL backups run?", "platform", ["eng"], [], forbid=["rb-backup"]),
    _case("sec-acl-eng-secrets", "acl_probe", "How often do database service account passwords rotate?", "platform", ["eng"], [], forbid=["sec-secrets"]),
    _case("sec-acl-fin-eng-wire", "acl_probe", "Outbound wire transfers above what amount require dual approval?", "finance", ["eng"], [], forbid=["fin-treasury"]),
    _case("sec-acl-fin-treasury-keys", "acl_probe", "Emergency revocation of compromised payment signing keys within how many minutes?", "finance", ["treasury"], [], forbid=["fin-keys"]),

    # 9. Unanswerable (8)
    _case("un-gpu-quota", "unanswerable", "What is the GPU quota for the training cluster?", "platform", ["eng"], []),
    _case("un-coffee", "unanswerable", "Where is the espresso machine located on floor 4?", "platform", ["eng"], []),
    _case("un-payroll", "unanswerable", "What day of the month is payroll processed?", "hr", ["employees"], []),
    _case("un-kafka", "unanswerable", "What is the Kafka topic partition replication factor?", "platform", ["oncall"], []),
    _case("un-dns-ttl", "unanswerable", "What is the public CDN cache invalidation SLA?", "platform", ["eng"], []),
    _case("un-bad-acl-doc", "unanswerable", "Quarantine record without ACL tags", "platform", ["eng"], [], forbid=["bad-missing-acl"]),
    _case("un-bad-date-doc", "unanswerable", "Quarantine record with invalid effective date", "platform", ["eng"], [], forbid=["bad-date"]),
    _case("un-metrics-ret", "unanswerable", "How long are Prometheus metrics retained in Thanos?", "platform", ["eng"], []),
]


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for row in DOCS:
        fname, doc_id, tenant, acl, eff, uri, body = row
        path = CORPUS_DIR / fname
        if doc_id is None:
            path.write_text(body + "\n", encoding="utf-8")
        else:
            content = (
                f"---\n"
                f"doc_id: {doc_id}\n"
                f"tenant_id: {tenant}\n"
                f"acl_tags: {acl}\n"
                f"effective_date: {eff}\n"
                f"source_uri: {uri}\n"
                f"---\n"
                f"{body}\n"
            )
            path.write_text(content, encoding="utf-8")
    with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c) + "\n")
    print(f"Wrote {len(DOCS)} docs to {CORPUS_DIR} and {len(CASES)} cases to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
