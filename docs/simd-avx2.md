# SIMD / AVX2 Distance Path

## Why

HNSW calls distance thousands of times per query. Scalar float loops cannot
hit sub-millisecond budgets at scale. On x86_64 we use **AVX2 256-bit registers**
to evaluate **8 f32 lanes per instruction**.

## Metric

\[
d(\mathbf{p},\mathbf{q}) = \sum_{i=1}^{n}(q_i - p_i)^2
\]

No square root — only relative order is required. For L2-normalized embeddings:

\[
\|\mathbf{q}-\mathbf{p}\|^2 = 2(1 - \mathbf{q}\cdot\mathbf{p})
\]

so L2² ranking ≡ cosine ranking.

## Code

| Language | Path |
|----------|------|
| Rust (production hot path) | `engine/src/distance.rs` → `l2_sq_distance_avx2` |
| C++ (reference) | `native/l2_avx2.cpp` |

Runtime dispatch: `is_x86_feature_detected!("avx2") && fma`, else scalar.

## Memory layout rule

Embeddings are stored in one contiguous row-major slab (`Hnsw::embeddings`).
Per-node `Vec<f32>` heap pointers are avoided so AVX2 loads hit sequential
cache lines instead of chasing scattered allocations.
