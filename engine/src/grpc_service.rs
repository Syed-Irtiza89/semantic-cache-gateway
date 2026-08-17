//! gRPC service adapter for the semantic store.

use std::sync::Arc;
use tonic::{Request, Response, Status};

use crate::pb::semantic_cache_server::SemanticCache;
use crate::pb::{
    CompactRequest, CompactResponse, InvalidateRequest, InvalidateResponse, SearchRequest,
    SearchResponse, StatsRequest, StatsResponse, TenantStats, UpsertRequest, UpsertResponse,
};
use crate::store::SemanticStore;

pub struct SemanticCacheService {
    store: Arc<SemanticStore>,
}

impl SemanticCacheService {
    pub fn new(store: Arc<SemanticStore>) -> Self {
        Self { store }
    }
}

#[tonic::async_trait]
impl SemanticCache for SemanticCacheService {
    async fn search(
        &self,
        request: Request<SearchRequest>,
    ) -> Result<Response<SearchResponse>, Status> {
        let req = request.into_inner();
        if req.tenant_id.is_empty() {
            return Err(Status::invalid_argument("tenant_id required"));
        }
        if req.query.is_empty() && req.embedding.is_empty() {
            return Err(Status::invalid_argument("query or embedding required"));
        }
        let threshold = if req.similarity_threshold <= 0.0 {
            0.82
        } else {
            req.similarity_threshold
        };
        let top_k = if req.top_k == 0 { 8 } else { req.top_k };
        let emb = if req.embedding.is_empty() {
            None
        } else {
            Some(req.embedding)
        };
        let key = if req.semantic_key.is_empty() {
            None
        } else {
            Some(req.semantic_key.as_str())
        };

        let (hit, latency_ns) = self
            .store
            .search(
                &req.tenant_id,
                &req.query,
                emb,
                &req.acl_ids,
                threshold,
                top_k,
                key,
            )
            .map_err(|e| Status::internal(e.to_string()))?;

        let resp = match hit {
            Some(h) => SearchResponse {
                hit: true,
                entry_id: h.entry_id,
                completion: h.completion,
                similarity: h.similarity,
                latency_ns,
                miss_reason: String::new(),
            },
            None => SearchResponse {
                hit: false,
                entry_id: String::new(),
                completion: String::new(),
                similarity: 0.0,
                latency_ns,
                miss_reason: "no_acl_match_or_below_threshold".into(),
            },
        };
        Ok(Response::new(resp))
    }

    async fn upsert(
        &self,
        request: Request<UpsertRequest>,
    ) -> Result<Response<UpsertResponse>, Status> {
        let req = request.into_inner();
        if req.tenant_id.is_empty() {
            return Err(Status::invalid_argument("tenant_id required"));
        }
        if req.completion.is_empty() {
            return Err(Status::invalid_argument("completion required"));
        }
        let emb = if req.embedding.is_empty() {
            None
        } else {
            Some(req.embedding)
        };
        let entry_id = if req.entry_id.is_empty() {
            None
        } else {
            Some(req.entry_id)
        };
        let semantic_key = if req.semantic_key.is_empty() {
            None
        } else {
            Some(req.semantic_key)
        };
        let content_hash = if req.content_hash.is_empty() {
            None
        } else {
            Some(req.content_hash)
        };
        let generation = if req.generation == 0 { 1 } else { req.generation };

        let (id, live) = self
            .store
            .upsert(
                &req.tenant_id,
                entry_id,
                &req.query,
                emb,
                req.completion,
                req.acl_ids,
                req.dependency_ids,
                generation,
                semantic_key,
                content_hash,
            )
            .map_err(|e| Status::internal(e.to_string()))?;

        Ok(Response::new(UpsertResponse {
            ok: true,
            entry_id: id,
            live_entries: live,
        }))
    }

    async fn invalidate(
        &self,
        request: Request<InvalidateRequest>,
    ) -> Result<Response<InvalidateResponse>, Status> {
        let req = request.into_inner();
        if req.tenant_id.is_empty() {
            return Err(Status::invalid_argument("tenant_id required"));
        }
        let generation = if req.new_generation == 0 {
            u64::MAX
        } else {
            req.new_generation
        };
        let (tombstoned, ratio, compact_recommended) = self.store.invalidate(
            &req.tenant_id,
            &req.dependency_ids,
            generation,
            req.flush_tenant,
        );
        Ok(Response::new(InvalidateResponse {
            tombstoned,
            tombstone_ratio: ratio,
            compact_recommended,
        }))
    }

    async fn compact(
        &self,
        request: Request<CompactRequest>,
    ) -> Result<Response<CompactResponse>, Status> {
        let req = request.into_inner();
        if req.tenant_id.is_empty() {
            return Err(Status::invalid_argument("tenant_id required"));
        }
        let (ok, before, after, duration_ns) = self.store.compact(&req.tenant_id, req.force);
        Ok(Response::new(CompactResponse {
            ok,
            entries_before: before,
            entries_after: after,
            duration_ns,
        }))
    }

    async fn stats(
        &self,
        request: Request<StatsRequest>,
    ) -> Result<Response<StatsResponse>, Status> {
        let req = request.into_inner();
        let tenants = if req.tenant_id.is_empty() {
            self.store
                .all_stats()
                .into_iter()
                .map(|(tenant_id, live, tomb, ratio, search_count, hit_count)| TenantStats {
                    tenant_id,
                    live_entries: live,
                    tombstoned_entries: tomb,
                    tombstone_ratio: ratio,
                    search_count,
                    hit_count,
                })
                .collect()
        } else if let Some((live, tomb, ratio, search_count, hit_count)) =
            self.store.tenant_stats(&req.tenant_id)
        {
            vec![TenantStats {
                tenant_id: req.tenant_id,
                live_entries: live,
                tombstoned_entries: tomb,
                tombstone_ratio: ratio,
                search_count,
                hit_count,
            }]
        } else {
            vec![]
        };
        Ok(Response::new(StatsResponse { tenants }))
    }
}
