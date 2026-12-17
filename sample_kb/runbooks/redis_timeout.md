# Runbook: Redis Connection Pool Exhaustion

**Service:** `checkout-api` / `session-cache`  
**Owner:** Platform Reliability Team  
**Primary Error Code:** `ERR_REDIS_POOL_EXHAUSTED`

## Symptoms
- Application logs emit `ERR_REDIS_POOL_EXHAUSTED: no connections available within 250ms`.
- P99 API latency spikes above `1800ms` while CPU usage on API pods drops below `15%` (threads blocked waiting on socket acquisition).
- Prometheus metric `redis_pool_wait_timeouts_total` increases by more than `25/min`.

## Configuration Defaults
- Default `REDIS_MAX_CONNECTIONS` per worker is `32`.
- Default `REDIS_SOCKET_TIMEOUT_MS` is `500` ms, and `REDIS_POOL_WAIT_MS` is `250` ms.
- Idle connections are evicted after `REDIS_IDLE_TTL_SECONDS=120`.

## Root Cause Checklist
1. **Unclosed pipelines or Pub/Sub clients:** Long-lived `SUBSCRIBE` sessions held outside a context manager leak pool slots.
2. **Oversized `MGET` / Lua scripts:** Blocking Redis single-threaded execution for `> 100ms` stalls every queued caller.
3. **Burst traffic after cache stampede:** When a hot key expires without single-flight locking, hundreds of workers open concurrent Redis calls.

## Immediate Recovery Steps
1. Verify pool saturation in Grafana (`Redis Pool Active vs Max`) or run `redis-cli INFO clients` on the primary node.
2. Check for slow commands blocking the Redis event loop using `redis-cli SLOWLOG GET 10`.
3. Temporarily raise `REDIS_MAX_CONNECTIONS` from `32` to `64` via the `veriops-config` Helm values and perform a rolling restart of `checkout-api`.
4. If a rogue Pub/Sub consumer is leaking sockets, kill idle client connections older than `300s` using `CLIENT KILL TYPE pubsub` (never run `FLUSHALL` in production).
5. Enable request coalescing (`SINGLEFLIGHT_CACHE_ENABLED=true`) before scaling replicas back down.
