---
doc_id: sec-secrets
tenant_id: platform
acl_tags: secops
effective_date: 2026-06-01
source_uri: demo://security/secrets
---
# Secret scanning
CI secret scanning blocks pull requests containing API keys or private PEM certificates.

# Rotation cadence
Database service account passwords rotate automatically every 60 days.
