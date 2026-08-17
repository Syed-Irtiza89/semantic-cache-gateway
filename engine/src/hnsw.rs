//! Hierarchical Navigable Small World (HNSW) graph for in-memory ANN search.
//!
//! Embeddings live in a **single contiguous `Vec<f32>` slab** so AVX2 distance
//! kernels stream sequentially through cache lines instead of chasing per-node
//! heap pointers.

use crate::distance::{cosine_from_l2_sq_unit, l2_sq_distance};
use rand::RngExt;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

#[derive(Clone)]
pub struct HnswConfig {
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub max_level: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            ef_search: 64,
            max_level: 16,
        }
    }
}

#[derive(Clone)]
struct Neighbor {
    id: u32,
    /// L2² distance (lower is closer). Equivalent ranking to cosine on unit vectors.
    dist: f32,
}

impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for Neighbor {}
impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
    }
}

#[derive(Clone)]
struct Node {
    /// neighbors[level] = neighbor ids
    neighbors: Vec<Vec<u32>>,
    deleted: bool,
}

/// In-memory HNSW. Distance = AVX2 L2² over contiguous embedding rows.
#[derive(Clone)]
pub struct Hnsw {
    cfg: HnswConfig,
    dim: usize,
    /// Contiguous rows: embeddings[id * dim .. (id+1) * dim]
    embeddings: Vec<f32>,
    nodes: Vec<Node>,
    entry_point: Option<u32>,
    max_level: isize,
}

impl Hnsw {
    pub fn new(cfg: HnswConfig) -> Self {
        Self {
            cfg,
            dim: 0,
            embeddings: Vec::new(),
            nodes: Vec::new(),
            entry_point: None,
            max_level: -1,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.iter().filter(|n| !n.deleted).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Flat embedding matrix for SIMD / cache analysis (row-major).
    pub fn embedding_slab(&self) -> &[f32] {
        &self.embeddings
    }

    pub fn mark_deleted(&mut self, id: u32) {
        if let Some(n) = self.nodes.get_mut(id as usize) {
            n.deleted = true;
        }
    }

    pub fn is_deleted(&self, id: u32) -> bool {
        self.nodes
            .get(id as usize)
            .map(|n| n.deleted)
            .unwrap_or(true)
    }

    pub fn embedding(&self, id: u32) -> Option<&[f32]> {
        if self.dim == 0 || id as usize >= self.nodes.len() {
            return None;
        }
        let start = id as usize * self.dim;
        Some(&self.embeddings[start..start + self.dim])
    }

    fn random_level(&self) -> usize {
        let mut rng = rand::rng();
        let mut level = 0usize;
        while level < self.cfg.max_level && rng.random_bool(1.0 / self.cfg.m as f64) {
            level += 1;
        }
        level
    }

    #[inline]
    fn distance(&self, query: &[f32], id: u32) -> f32 {
        if self.is_deleted(id) {
            return f32::MAX;
        }
        let Some(row) = self.embedding(id) else {
            return f32::MAX;
        };
        l2_sq_distance(query, row)
    }

    #[inline]
    fn distance_between(&self, a: u32, b: u32) -> f32 {
        let (Some(va), Some(vb)) = (self.embedding(a), self.embedding(b)) else {
            return f32::MAX;
        };
        l2_sq_distance(va, vb)
    }

    pub fn insert(&mut self, embedding: Vec<f32>) -> u32 {
        if self.dim == 0 {
            self.dim = embedding.len();
        } else {
            debug_assert_eq!(embedding.len(), self.dim);
        }

        let id = self.nodes.len() as u32;
        let level = self.random_level();
        let mut neighbors = vec![Vec::new(); level + 1];

        // Append row into contiguous slab *before* neighbor linking so distance works.
        self.embeddings.extend_from_slice(&embedding);

        if self.entry_point.is_none() {
            self.nodes.push(Node {
                neighbors,
                deleted: false,
            });
            self.entry_point = Some(id);
            self.max_level = level as isize;
            return id;
        }

        let mut curr = self.entry_point.unwrap();
        for l in (level + 1..=self.max_level as usize).rev() {
            curr = self.greedy_search(&embedding, curr, l);
        }

        for l in (0..=level).rev() {
            let candidates = self.search_layer(&embedding, curr, self.cfg.ef_construction, l);
            let selected = self.select_neighbors(&candidates, self.cfg.m);
            neighbors[l] = selected.iter().map(|n| n.id).collect();

            for nb in &selected {
                let nb_id = nb.id;
                {
                    if let Some(node) = self.nodes.get_mut(nb_id as usize) {
                        while node.neighbors.len() <= l {
                            node.neighbors.push(Vec::new());
                        }
                        node.neighbors[l].push(id);
                    }
                }
                let needs_prune = self
                    .nodes
                    .get(nb_id as usize)
                    .map(|n| n.neighbors.get(l).map(|v| v.len()).unwrap_or(0) > self.cfg.m)
                    .unwrap_or(false);
                if needs_prune {
                    let neighbor_ids = self.nodes[nb_id as usize].neighbors[l].clone();
                    let mut scored: Vec<Neighbor> = neighbor_ids
                        .iter()
                        .map(|&oid| Neighbor {
                            id: oid,
                            dist: self.distance_between(nb_id, oid),
                        })
                        .collect();
                    scored.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
                    scored.truncate(self.cfg.m);
                    self.nodes[nb_id as usize].neighbors[l] =
                        scored.into_iter().map(|n| n.id).collect();
                }
            }
            if let Some(best) = selected.first() {
                curr = best.id;
            }
        }

        self.nodes.push(Node {
            neighbors,
            deleted: false,
        });

        if level as isize > self.max_level {
            self.max_level = level as isize;
            self.entry_point = Some(id);
        }
        id
    }

    fn greedy_search(&self, query: &[f32], mut curr: u32, level: usize) -> u32 {
        loop {
            let mut changed = false;
            let Some(node) = self.nodes.get(curr as usize) else {
                break;
            };
            let neigh = node.neighbors.get(level).cloned().unwrap_or_default();
            let mut best_dist = self.distance(query, curr);
            for &nb in &neigh {
                let d = self.distance(query, nb);
                if d < best_dist {
                    best_dist = d;
                    curr = nb;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        curr
    }

    fn search_layer(
        &self,
        query: &[f32],
        entry: u32,
        ef: usize,
        level: usize,
    ) -> Vec<Neighbor> {
        let mut visited = HashSet::new();
        let mut candidates: BinaryHeap<std::cmp::Reverse<Neighbor>> = BinaryHeap::new();
        let mut w: BinaryHeap<Neighbor> = BinaryHeap::new();

        let d0 = self.distance(query, entry);
        let n0 = Neighbor { id: entry, dist: d0 };
        candidates.push(std::cmp::Reverse(Neighbor {
            id: entry,
            dist: d0,
        }));
        w.push(n0);
        visited.insert(entry);

        while let Some(std::cmp::Reverse(c)) = candidates.pop() {
            let furthest = w.peek().map(|x| x.dist).unwrap_or(f32::MAX);
            if c.dist > furthest {
                break;
            }
            let Some(node) = self.nodes.get(c.id as usize) else {
                continue;
            };
            let neigh = node.neighbors.get(level).cloned().unwrap_or_default();
            for &nb in &neigh {
                if !visited.insert(nb) {
                    continue;
                }
                if self.is_deleted(nb) {
                    continue;
                }
                let d = self.distance(query, nb);
                let furthest = w.peek().map(|x| x.dist).unwrap_or(f32::MAX);
                if d < furthest || w.len() < ef {
                    candidates.push(std::cmp::Reverse(Neighbor { id: nb, dist: d }));
                    w.push(Neighbor { id: nb, dist: d });
                    if w.len() > ef {
                        w.pop();
                    }
                }
            }
        }

        let mut result: Vec<Neighbor> = w.into_vec();
        result.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        result
    }

    fn select_neighbors(&self, candidates: &[Neighbor], m: usize) -> Vec<Neighbor> {
        candidates.iter().take(m).cloned().collect()
    }

    /// Returns (node_id, cosine_similarity) pairs, best first. Skips deleted.
    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        if self.entry_point.is_none() || self.is_empty() {
            return Vec::new();
        }
        let mut curr = self.entry_point.unwrap();
        if self.is_deleted(curr) {
            if let Some((id, _)) = self.nodes.iter().enumerate().find(|(_, n)| !n.deleted) {
                curr = id as u32;
            } else {
                return Vec::new();
            }
        }

        for l in (1..=self.max_level as usize).rev() {
            curr = self.greedy_search(query, curr, l);
        }
        let ef = self.cfg.ef_search.max(top_k);
        let layer0 = self.search_layer(query, curr, ef, 0);
        layer0
            .into_iter()
            .filter(|n| !self.is_deleted(n.id))
            .take(top_k)
            .map(|n| (n.id, cosine_from_l2_sq_unit(n.dist)))
            .collect()
    }

    /// Rebuild without deleted nodes (used by compaction). Remap is old_id → new_id.
    pub fn rebuild_compact(&self) -> (Hnsw, Vec<Option<u32>>) {
        let mut fresh = Hnsw::new(self.cfg.clone());
        let mut remap = vec![None; self.nodes.len()];
        for old_id in 0..self.nodes.len() {
            if self.nodes[old_id].deleted {
                continue;
            }
            let emb = self.embedding(old_id as u32).unwrap().to_vec();
            let new_id = fresh.insert(emb);
            remap[old_id] = Some(new_id);
        }
        (fresh, remap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::l2_normalize;

    #[test]
    fn finds_nearest_neighbor() {
        let mut h = Hnsw::new(HnswConfig::default());
        let mut vectors = Vec::new();
        for i in 0..50 {
            let mut v = vec![0.0f32; 32];
            v[i % 32] = 1.0;
            v[(i * 3) % 32] += 0.5;
            l2_normalize(&mut v);
            vectors.push(v.clone());
            h.insert(v);
        }
        assert_eq!(h.embedding_slab().len(), 50 * 32);
        let q = vectors[7].clone();
        let hits = h.search(&q, 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, 7);
        assert!(hits[0].1 > 0.99);
    }
}
