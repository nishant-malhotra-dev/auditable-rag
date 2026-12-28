---
doc_id: rb-canary
tenant_id: platform
acl_tags: eng
effective_date: 2026-07-01
source_uri: demo://runbooks/canary
---
# Canary rollout
Canary deployments start at 5 percent traffic for 10 minutes before increasing to 25 percent.

# Automatic rollback
Automatic rollback triggers if the HTTP 5xx error rate exceeds 1 percent over a 3 minute window.
