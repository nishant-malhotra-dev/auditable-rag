---
doc_id: rfc-retention
tenant_id: platform
acl_tags: eng
effective_date: 2026-03-01
source_uri: demo://rfc/retention
---
# Log retention
Application logs are retained for 14 days. Audit logs are retained for 365 days.

# Archive storage
Cold audit log archives are encrypted with AES-256 and stored in immutable buckets for 7 years.
