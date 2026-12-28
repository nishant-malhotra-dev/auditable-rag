---
doc_id: rb-api-gw
tenant_id: platform
acl_tags: eng
effective_date: 2026-05-01
source_uri: demo://runbooks/api-gw
---
# Rate limiting
The API gateway enforces 120 requests per minute per tenant token with a burst allowance of 30 requests.

# Circuit breaker
The upstream circuit breaker trips after 5 consecutive HTTP 503 responses and stays open for 45 seconds.
