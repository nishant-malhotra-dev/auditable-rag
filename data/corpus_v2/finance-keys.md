---
doc_id: fin-keys
tenant_id: finance
acl_tags: eng, secops
effective_date: 2026-02-01
source_uri: demo://finance/keys
---
# Payment signing key rotation
The payment signing key is rotated every 90 days by the finance security team.

# Emergency revocation
Compromised payment signing keys must be revoked within 15 minutes using the HSM console.
