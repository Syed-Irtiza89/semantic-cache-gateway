//! Per-tenant shard: HNSW + payloads + ACL + dependency tombstones.

use arc_swap::ArcSwap;
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::hnsw::{Hnsw, HnswConfig};

pub const DEFAULT_COMPACT_THRESHOLD: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct CacheEntry {
    pub entry_id: String,
    pub completion: String,
    pub acl_ids: Vec<u64>,
    pub dependency_ids: Vec<String>,
    pub generation: u64,
    pub semantic_key: Option<String>,
    pub content_hash: Option<String>,
    pub tombstoned: bool,
    pub node_id: u32,
}

#[derive(Clone)]
struct ShardInner {
    hnsw: Hnsw,
    /// node_id → entry
    entries: HashMap<u32, CacheEntry>,
    /// entry_id → node_id
    by_entry_id: HashMap<String, u32>,
    /// semantic_key → node_id (exact short-circuit)
    by_semantic_key: HashMap<String, u32>,
    /// doc_id → set of node_ids
    deps: HashMap<String, HashSet<u32>>,
    live: u32,
    tombstoned: u32,
}

impl ShardInner {
    fn new(cfg: HnswConfig) -> Self {
        Self {
            hnsw: Hnsw::new(cfg),
            entries: HashMap::new(),
            by_entry_id: HashMap::new(),
            by_semantic_key: HashMap::new(),
            deps: HashMap::new(),
            live: 0,
            tombstoned: 0,
        }
    }

    fn tombstone_ratio(&self) -> f32 {
        let total = self.live + self.tombstoned;
        if total == 0 {
            0.0
        } else {
            self.tombstoned as f32 / total as f32
        }
    }
}

pub struct TenantShard {
    pub tenant_id: String,
    inner: ArcSwap<ShardInner>,
    write: RwLock<()>,
    search_count: AtomicU64,
    hit_count: AtomicU64,
    compact_threshold: f32,
}

pub struct SearchHit {
    pub entry_id: String,
    pub completion: String,
    pub similarity: f32,
}

impl TenantShard {
    pub fn new(tenant_id: impl Into<String>, cfg: HnswConfig) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            inner: ArcSwap::from_pointee(ShardInner::new(cfg)),
            write: RwLock::new(()),
            search_count: AtomicU64::new(0),
            hit_count: AtomicU64::new(0),
            compact_threshold: DEFAULT_COMPACT_THRESHOLD,
        }
    }

    pub fn stats(&self) -> (u32, u32, f32, u64, u64) {
        let g = self.inner.load();
        (
            g.live,
            g.tombstoned,
            g.tombstone_ratio(),
            self.search_count.load(Ordering::Relaxed),
            self.hit_count.load(Ordering::Relaxed),
        )
    }

    pub fn upsert(
        &self,
        entry_id: String,
        embedding: Vec<f32>,
        completion: String,
        acl_ids: Vec<u64>,
        dependency_ids: Vec<String>,
        generation: u64,
        semantic_key: Option<String>,
        content_hash: Option<String>,
    ) -> (String, u32) {
        let _guard = self.write.write();
        let mut next = (**self.inner.load()).clone();

        // Replace existing entry_id if present.
        if let Some(&old_node) = next.by_entry_id.get(&entry_id) {
            Self::tombstone_node(&mut next, old_node);
        }

        let node_id = next.hnsw.insert(embedding);
        let mut acl = acl_ids;
        acl.sort_unstable();
        acl.dedup();

        let entry = CacheEntry {
            entry_id: entry_id.clone(),
            completion,
            acl_ids: acl,
            dependency_ids: dependency_ids.clone(),
            generation,
            semantic_key: semantic_key.clone(),
            content_hash,
            tombstoned: false,
            node_id,
        };

        if let Some(key) = &semantic_key {
            next.by_semantic_key.insert(key.clone(), node_id);
        }
        next.by_entry_id.insert(entry_id.clone(), node_id);
        for dep in dependency_ids {
            next.deps.entry(dep).or_default().insert(node_id);
        }
        next.entries.insert(node_id, entry);
        next.live += 1;

        let live = next.live;
        self.inner.store(Arc::new(next));
        (entry_id, live)
    }

    fn tombstone_node(next: &mut ShardInner, node_id: u32) {
        let Some(entry) = next.entries.get_mut(&node_id) else {
            return;
        };
        if entry.tombstoned {
            return;
        }
        entry.tombstoned = true;
        next.hnsw.mark_deleted(node_id);
        next.live = next.live.saturating_sub(1);
        next.tombstoned += 1;
        next.by_entry_id.remove(&entry.entry_id);
        if let Some(key) = &entry.semantic_key {
            if next.by_semantic_key.get(key) == Some(&node_id) {
                next.by_semantic_key.remove(key);
            }
        }
    }

    /// Tombstone entries depending on docs with generation < new_generation.
    pub fn invalidate(
        &self,
        dependency_ids: &[String],
        new_generation: u64,
        flush_tenant: bool,
    ) -> (u32, f32, bool) {
        let _guard = self.write.write();
        let mut next = (**self.inner.load()).clone();
        let mut count = 0u32;

        if flush_tenant {
            let ids: Vec<u32> = next.entries.keys().copied().collect();
            for id in ids {
                if !next.entries.get(&id).map(|e| e.tombstoned).unwrap_or(true) {
                    Self::tombstone_node(&mut next, id);
                    count += 1;
                }
            }
        } else {
            let mut targets = HashSet::new();
            for dep in dependency_ids {
                if let Some(set) = next.deps.get(dep) {
                    targets.extend(set.iter().copied());
                }
            }
            for id in targets {
                let should = next
                    .entries
                    .get(&id)
                    .map(|e| !e.tombstoned && e.generation < new_generation)
                    .unwrap_or(false);
                if should {
                    Self::tombstone_node(&mut next, id);
                    count += 1;
                }
            }
        }

        let ratio = next.tombstone_ratio();
        let recommend = ratio >= self.compact_threshold;
        self.inner.store(Arc::new(next));
        (count, ratio, recommend)
    }

    pub fn compact(&self, force: bool) -> (bool, u32, u32, u64) {
        let start = std::time::Instant::now();
        let _guard = self.write.write();
        let current = self.inner.load();
        let before = current.live + current.tombstoned;
        if !force && current.tombstone_ratio() < self.compact_threshold {
            return (false, before, before, 0);
        }

        let (new_hnsw, remap) = current.hnsw.rebuild_compact();
        let mut fresh = ShardInner::new(current.hnsw_config_like());
        // Replace hnsw — need config from old. rebuild already used cfg.
        fresh.hnsw = new_hnsw;

        for (old_id, entry) in &current.entries {
            if entry.tombstoned {
                continue;
            }
            let Some(new_id) = remap.get(*old_id as usize).and_then(|x| *x) else {
                continue;
            };
            let mut e = entry.clone();
            e.node_id = new_id;
            e.tombstoned = false;
            fresh.by_entry_id.insert(e.entry_id.clone(), new_id);
            if let Some(key) = &e.semantic_key {
                fresh.by_semantic_key.insert(key.clone(), new_id);
            }
            for dep in &e.dependency_ids {
                fresh.deps.entry(dep.clone()).or_default().insert(new_id);
            }
            fresh.entries.insert(new_id, e);
            fresh.live += 1;
        }

        let after = fresh.live;
        self.inner.store(Arc::new(fresh));
        (true, before, after, start.elapsed().as_nanos() as u64)
    }

    /// Search with ACL filter. Caller acl must be a *superset* of entry acl
    /// (entry.acl ⊆ caller.acl) — row-level: cached answer only if user can see all rows used.
    pub fn search(
        &self,
        embedding: &[f32],
        caller_acl: &[u64],
        threshold: f32,
        top_k: usize,
        semantic_key: Option<&str>,
    ) -> Option<SearchHit> {
        self.search_count.fetch_add(1, Ordering::Relaxed);
        let g = self.inner.load();

        if let Some(key) = semantic_key {
            if let Some(&node_id) = g.by_semantic_key.get(key) {
                if let Some(entry) = g.entries.get(&node_id) {
                    if !entry.tombstoned && acl_allows(caller_acl, &entry.acl_ids) {
                        self.hit_count.fetch_add(1, Ordering::Relaxed);
                        return Some(SearchHit {
                            entry_id: entry.entry_id.clone(),
                            completion: entry.completion.clone(),
                            similarity: 1.0,
                        });
                    }
                }
            }
        }

        let candidates = g.hnsw.search(embedding, top_k.max(16));
        for (node_id, sim) in candidates {
            if sim < threshold {
                break;
            }
            let Some(entry) = g.entries.get(&node_id) else {
                continue;
            };
            if entry.tombstoned {
                continue;
            }
            if !acl_allows(caller_acl, &entry.acl_ids) {
                continue;
            }
            self.hit_count.fetch_add(1, Ordering::Relaxed);
            return Some(SearchHit {
                entry_id: entry.entry_id.clone(),
                completion: entry.completion.clone(),
                similarity: sim,
            });
        }
        None
    }
}

impl ShardInner {
    fn hnsw_config_like(&self) -> HnswConfig {
        HnswConfig::default()
    }
}

/// Entry ACL must be subset of caller ACL (every required row is permitted).
fn acl_allows(caller: &[u64], required: &[u64]) -> bool {
    if required.is_empty() {
        return true;
    }
    // Both expected sorted; use two-pointer subset check.
    let mut i = 0usize;
    let mut j = 0usize;
    while i < required.len() && j < caller.len() {
        match required[i].cmp(&caller[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Less => return false,
        }
    }
    i == required.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::l2_normalize;

    #[test]
    fn rls_blocks_cross_row_leak() {
        let shard = TenantShard::new("t1", HnswConfig::default());
        let mut emb = vec![1.0f32; 32];
        l2_normalize(&mut emb);
        shard.upsert(
            "e1".into(),
            emb.clone(),
            "secret for row 42".into(),
            vec![42],
            vec!["doc-a".into()],
            1,
            Some("key1".into()),
            None,
        );
        // Caller without row 42 → miss
        assert!(shard
            .search(&emb, &[99], 0.5, 8, None)
            .is_none());
        // Caller with row 42 → hit
        let hit = shard.search(&emb, &[42, 99], 0.5, 8, None).unwrap();
        assert_eq!(hit.completion, "secret for row 42");
    }

    #[test]
    fn invalidate_tombstones_by_dependency() {
        let shard = TenantShard::new("t1", HnswConfig::default());
        let mut emb = vec![0.0f32; 32];
        emb[0] = 1.0;
        shard.upsert(
            "e1".into(),
            emb.clone(),
            "old".into(),
            vec![],
            vec!["doc-1".into()],
            1,
            None,
            None,
        );
        let (n, _, _) = shard.invalidate(&["doc-1".into()], 2, false);
        assert_eq!(n, 1);
        assert!(shard.search(&emb, &[], 0.5, 8, None).is_none());
    }
}
