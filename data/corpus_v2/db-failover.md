---
doc_id: rb-db-failover
tenant_id: platform
acl_tags: oncall
effective_date: 2026-06-15
source_uri: demo://runbooks/db-failover
---
# Database failover
Promote the replica only after replication lag is below 5 seconds. Then update the writer DNS record.

# Failover verification
After switching the writer DNS record, verify active write transactions succeed within 15 seconds.
