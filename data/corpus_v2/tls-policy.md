---
doc_id: sec-tls
tenant_id: platform
acl_tags: eng, secops
effective_date: 2026-04-20
source_uri: demo://security/tls
---
# Transport encryption
All external endpoints must require TLS 1.3 and disable TLS 1.0 and TLS 1.1.

# Certificate renewal
Automated ACME certificate renewal runs 30 days prior to certificate expiration.
