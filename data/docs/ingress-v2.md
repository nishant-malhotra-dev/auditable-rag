---
doc_id: rb-ingress
tenant_id: platform
acl_tags: eng, oncall
effective_date: 2026-11-01
source_uri: demo://runbooks/ingress/v2
---
# Restarting the ingress controller
Restarting the ingress controller drains active connections for 30 seconds before SIGTERM.

# Connection reset errors
If clients report ERR_CONN_RESET during a rollout, check that the drain timeout exceeds the longest request.
