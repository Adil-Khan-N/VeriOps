# Runbook: PostgreSQL Lock Contention & Deadlocks

**Service:** `billing-ledger`  
**Database:** PostgreSQL 16 (`ledger_prod`)  
**Error Codes:** `PG_LOCK_WAIT_TIMEOUT`, `SQLSTATE_40P01`

## Symptoms
- Write endpoints fail with `SQLSTATE_40P01: deadlock detected` or `PG_LOCK_WAIT_TIMEOUT: canceling statement due to lock timeout`.
- Migration jobs stall in `ALTER TABLE` waiting for an `ACCESS EXCLUSIVE` lock behind long-running analytics queries.

## Guardrail Settings
- All OLTP web requests must enforce `SET LOCAL lock_timeout = '2000ms'` and `SET LOCAL statement_timeout = '8000ms'`.
- Automated schema migrations run with `MIGRATION_LOCK_TIMEOUT=1500ms` and retry up to `3` times with backoff before aborting.

## Diagnosis Commands
1. Inspect blocked and blocking PIDs using `pg_stat_activity`:
   ```sql
   SELECT pid, wait_event_type, wait_event, state, left(query, 120) AS query_preview
   FROM pg_stat_activity
   WHERE datname = 'ledger_prod' AND state <> 'idle'
   ORDER BY query_start ASC;
   ```
2. Find the exact blocking tree using `pg_blocking_pids(pid)`:
   ```sql
   SELECT pid, pg_blocking_pids(pid) AS blocked_by, query
   FROM pg_stat_activity
   WHERE cardinality(pg_blocking_pids(pid)) > 0;
   ```

## Safe Mitigation Procedure
1. **Cancel first, terminate second:** Try `SELECT pg_cancel_backend(<pid>);` on non-critical read/analytics queries before escalating to `pg_terminate_backend(<pid>)`.
2. **Never terminate active migration DDL mid-commit** unless the DBA on call confirms rollback safety.
3. For recurring `SQLSTATE_40P01` deadlocks between `invoices` and `ledger_entries` updates, enforce consistent row locking order: always lock `invoices` rows by ascending `id` before updating `ledger_entries`.
4. Add missing foreign-key indexes concurrently (`CREATE INDEX CONCURRENTLY`) so parent table updates do not scan child tables.
