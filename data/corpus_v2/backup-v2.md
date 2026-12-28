---
doc_id: rb-backup
tenant_id: platform
acl_tags: oncall
effective_date: 2026-09-01
source_uri: demo://runbooks/backup/v2
---
# Backup schedule
PostgreSQL backups run every 6 hours and snapshots are retained for 35 days.

# Restore drill
On-call engineers run a restore drill every quarter measuring RTO under 20 minutes.
