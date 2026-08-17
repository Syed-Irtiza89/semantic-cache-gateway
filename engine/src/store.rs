//! Multi-tenant semantic store — hard isolation via per-tenant HNSW roots.

use dashmap::DashMap;
use std::sync::Arc;

use crate::embed::Embedder;
use crate::hnsw::HnswConfig;
use crate::shard::{SearchHit, TenantShard};

pub struct SemanticStore {
    tenants: DashMap<String, Arc<TenantShard>>,
    embedder: Arc<dyn Embedder>,
    hnsw_cfg: HnswConfig,
}

impl SemanticStore {
    pub fn new(embedder: Arc<dyn Embedder>, hnsw_cfg: HnswConfig) -> Self {
        Self {
            tenants: DashMap::new(),
            embedder,
            hnsw_cfg,
        }
    }

    pub fn embedder(&self) -> &dyn Embedder {
        self.embedder.as_ref()
    }

    fn shard(&self, tenant_id: &str) -> Arc<TenantShard> {
        if let Some(s) = self.tenants.get(tenant_id) {
            return s.clone();
        }
        let shard = Arc::new(TenantShard::new(tenant_id, self.hnsw_cfg.clone()));
        self.tenants.insert(tenant_id.to_string(), shard.clone());
        shard
    }

    pub fn search(
        &self,
        tenant_id: &str,
        query: &str,
        embedding: Option<Vec<f32>>,
        acl_ids: &[u64],
        threshold: f32,
        top_k: u32,
        semantic_key: Option<&str>,
    ) -> anyhow::Result<(Option<SearchHit>, u64)> {
        let start = std::time::Instant::now();
        let emb = match embedding {
            Some(mut v) if !v.is_empty() => {
                crate::distance::l2_normalize(&mut v);
                v
            }
            _ => self.embedder.embed(query)?,
        };
        let mut acl: Vec<u64> = acl_ids.to_vec();
        acl.sort_unstable();
        acl.dedup();
        let shard = self.shard(tenant_id);
        let hit = shard.search(
            &emb,
            &acl,
            threshold,
            top_k.max(1) as usize,
            semantic_key,
        );
        Ok((hit, start.elapsed().as_nanos() as u64))
    }

    pub fn upsert(
        &self,
        tenant_id: &str,
        entry_id: Option<String>,
        query: &str,
        embedding: Option<Vec<f32>>,
        completion: String,
        acl_ids: Vec<u64>,
        dependency_ids: Vec<String>,
        generation: u64,
        semantic_key: Option<String>,
        content_hash: Option<String>,
    ) -> anyhow::Result<(String, u32)> {
        let emb = match embedding {
            Some(mut v) if !v.is_empty() => {
                crate::distance::l2_normalize(&mut v);
                v
            }
            _ => self.embedder.embed(query)?,
        };
        let id = entry_id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let shard = self.shard(tenant_id);
        Ok(shard.upsert(
            id,
            emb,
            completion,
            acl_ids,
            dependency_ids,
            generation,
            semantic_key,
            content_hash,
        ))
    }

    pub fn invalidate(
        &self,
        tenant_id: &str,
        dependency_ids: &[String],
        new_generation: u64,
        flush_tenant: bool,
    ) -> (u32, f32, bool) {
        let shard = self.shard(tenant_id);
        shard.invalidate(dependency_ids, new_generation, flush_tenant)
    }

    pub fn compact(&self, tenant_id: &str, force: bool) -> (bool, u32, u32, u64) {
        let shard = self.shard(tenant_id);
        shard.compact(force)
    }

    pub fn all_stats(&self) -> Vec<(String, u32, u32, f32, u64, u64)> {
        self.tenants
            .iter()
            .map(|e| {
                let (live, tomb, ratio, searches, hits) = e.value().stats();
                (e.key().clone(), live, tomb, ratio, searches, hits)
            })
            .collect()
    }

    pub fn tenant_stats(&self, tenant_id: &str) -> Option<(u32, u32, f32, u64, u64)> {
        self.tenants.get(tenant_id).map(|s| s.stats())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;

    #[test]
    fn tenants_cannot_see_each_others_cache() {
        let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
        store
            .upsert(
                "tenant-a",
                Some("e1".into()),
                "reset password",
                None,
                "answer A".into(),
                vec![],
                vec!["d1".into()],
                1,
                Some("k".into()),
                None,
            )
            .unwrap();

        let (hit_b, _) = store
            .search("tenant-b", "reset password", None, &[], 0.1, 8, Some("k"))
            .unwrap();
        assert!(hit_b.is_none(), "cross-tenant semantic_key must not leak");

        let (hit_a, _) = store
            .search("tenant-a", "reset password", None, &[], 0.1, 8, Some("k"))
            .unwrap();
        assert!(hit_a.is_some());
        assert_eq!(hit_a.unwrap().completion, "answer A");
    }
}
