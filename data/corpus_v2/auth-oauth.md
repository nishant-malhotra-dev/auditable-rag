---
doc_id: rfc-oauth
tenant_id: platform
acl_tags: eng, secops
effective_date: 2026-05-15
source_uri: demo://rfc/oauth
---
# Access token lifetime
Short-lived JWT access tokens expire after 15 minutes. Refresh tokens expire after 14 days.

# Token signing
All production JWT tokens are signed using EdDSA keys stored in KMS.
