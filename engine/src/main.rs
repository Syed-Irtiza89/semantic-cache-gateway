use std::net::SocketAddr;
use std::sync::Arc;

use clap::Parser;
use HnswEngine::embed::default_embedder;
use HnswEngine::grpc_service::SemanticCacheService;
use HnswEngine::hnsw::HnswConfig;
use HnswEngine::pb::semantic_cache_server::SemanticCacheServer;
use HnswEngine::store::SemanticStore;
use tonic::transport::Server;
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(name = "semantic-engine", about = "High-throughput semantic cache data plane")]
struct Args {
    /// Listen address, e.g. 0.0.0.0:50051
    #[arg(long, default_value = "0.0.0.0:50051")]
    listen: SocketAddr,

    /// HNSW M (max edges per node)
    #[arg(long, default_value_t = 16)]
    hnsw_m: usize,

    /// HNSW efSearch
    #[arg(long, default_value_t = 64)]
    ef_search: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let args = Args::parse();
    let embedder = default_embedder();
    let cfg = HnswConfig {
        m: args.hnsw_m,
        ef_search: args.ef_search,
        ..HnswConfig::default()
    };
    let store = Arc::new(SemanticStore::new(embedder, cfg));
    let service = SemanticCacheService::new(store);

    tracing::info!(%args.listen, "semantic cache engine listening");
    Server::builder()
        .add_service(SemanticCacheServer::new(service))
        .serve(args.listen)
        .await?;
    Ok(())
}
