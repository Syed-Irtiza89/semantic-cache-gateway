use criterion::{criterion_group, criterion_main, Criterion};
use HnswEngine::distance::{cosine_unit, l2_normalize, l2_sq_distance, simd_backend};
use HnswEngine::embed::{Embedder, HashEmbedder};
use HnswEngine::hnsw::{Hnsw, HnswConfig};
use HnswEngine::store::SemanticStore;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

fn bench_distance(c: &mut Criterion) {
    let mut a = vec![0.0f32; 384];
    let mut b = vec![0.0f32; 384];
    for i in 0..384 {
        a[i] = (i as f32 * 0.01).sin();
        b[i] = (i as f32 * 0.02).cos();
    }
    l2_normalize(&mut a);
    l2_normalize(&mut b);
    eprintln!("simd_backend={}", simd_backend());
    c.bench_function("l2_sq_384", |ben| {
        ben.iter(|| l2_sq_distance(black_box(&a), black_box(&b)))
    });
    c.bench_function("cosine_384", |ben| {
        ben.iter(|| cosine_unit(black_box(&a), black_box(&b)))
    });
}

fn bench_hnsw_search(c: &mut Criterion) {
    let mut h = Hnsw::new(HnswConfig {
        m: 16,
        ef_construction: 64,
        ef_search: 64,
        max_level: 12,
    });
    let mut first = None;
    for i in 0..5_000 {
        let mut v = vec![0.0f32; 64];
        for d in 0..64 {
            v[d] = ((i * 17 + d * 3) as f32).sin();
        }
        l2_normalize(&mut v);
        if first.is_none() {
            first = Some(v.clone());
        }
        h.insert(v);
    }
    let q = first.unwrap();
    c.bench_function("hnsw_search_5k_dim64", |ben| {
        ben.iter(|| h.search(black_box(&q), black_box(8)))
    });
}

fn bench_store_hit(c: &mut Criterion) {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    store
        .upsert(
            "bench",
            Some("e1".into()),
            "How do I reset my password?",
            None,
            "Go to settings > security > reset.".into(),
            vec![1, 2],
            vec!["doc:reset".into()],
            1,
            Some("how do i reset my password".into()),
            None,
        )
        .unwrap();

    c.bench_function("store_search_hit", |ben| {
        ben.iter(|| {
            store
                .search(
                    black_box("bench"),
                    black_box("How do I reset my password?"),
                    None,
                    black_box(&[1, 2]),
                    0.5,
                    8,
                    Some("how do i reset my password"),
                )
                .unwrap()
        })
    });
}

fn latency_report(_c: &mut Criterion) {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    let emb = HashEmbedder::new().embed("latency probe").unwrap();
    for i in 0..2_000 {
        let mut v = emb.clone();
        v[i % 384] += 0.01;
        l2_normalize(&mut v);
        store
            .upsert(
                "lat",
                None,
                &format!("query {i}"),
                Some(v),
                format!("answer {i}"),
                vec![1],
                vec![format!("doc:{i}")],
                1,
                None,
                None,
            )
            .unwrap();
    }
    let q = HashEmbedder::new().embed("query 100").unwrap();
    let mut times = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let t0 = Instant::now();
        let _ = store.search("lat", "query 100", Some(q.clone()), &[1], 0.3, 8, None);
        times.push(t0.elapsed().as_nanos());
    }
    times.sort_unstable();
    let p50 = times[times.len() / 2];
    let p99 = times[(times.len() as f64 * 0.99) as usize];
    eprintln!("store_search_latency_ns p50={p50} p99={p99} (precomputed embedding)");
}

criterion_group!(benches, bench_distance, bench_hnsw_search, bench_store_hit, latency_report);
criterion_main!(benches);
