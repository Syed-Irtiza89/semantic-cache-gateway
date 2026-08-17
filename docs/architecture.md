# Semantic Cache Gateway — Architecture Notes

## Request path

1. Gateway authenticates / reads `X-Tenant-Id` + `X-Acl-Ids`.
2. gRPC `Search` to Rust engine.
3. Exact `semantic_key` lookup → else embed → HNSW top-k → ACL subset filter → cosine ≥ τ.
4. On miss: Gateway calls LLM, `Upsert`s embedding + completion + dependency IDs.

## Invalidation

- Entries store `dependency_ids` and `generation`.
- `Invalidate(doc_ids, new_generation)` tombstones matching live entries without rebuilding the graph.
- When `tombstone_ratio ≥ CompactThreshold`, worker issues `Compact` which rebuilds a shadow HNSW and atomically swaps via `ArcSwap`.

## Isolation

- **Hard:** `DashMap<tenant_id, TenantShard>` — no cross-tenant graph edges.
- **Soft:** `acl_allows(caller, entry)` requires `entry.acl ⊆ caller.acl`.
