//! Semantic cache engine — tenant-sharded HNSW with tombstone invalidation.

pub mod distance;
pub mod embed;
pub mod ffi;
pub mod grpc_service;
pub mod hnsw;
pub mod onnx_support;
pub mod shard;
pub mod store;

pub use embed::{Embedder, HashEmbedder, OnnxEmbedder};
pub use store::SemanticStore;

pub mod pb {
    tonic::include_proto!("semantic.cache.v1");
}
