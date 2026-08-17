//! Native-path ops regression: upsert → hit → invalidate → miss → compact → stats.

use HnswEngine::embed::HashEmbedder;
use HnswEngine::hnsw::HnswConfig;
use HnswEngine::store::SemanticStore;
use std::sync::Arc;

#[test]
fn upsert_invalidate_miss_compact_drops_live() {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    let tenant = "ops-demo";
    let query = "How do I reset my password?";

    store
        .upsert(
            tenant,
            Some("e-reset".into()),
            query,
            None,
            "Go to Settings > Security > Reset password.".into(),
            vec![1, 2],
            vec!["doc:reset".into()],
            1,
            Some("how do i reset my password".into()),
            None,
        )
        .unwrap();

    let (hit, _) = store
        .search(tenant, query, None, &[1, 2], 0.5, 8, None)
        .unwrap();
    assert!(hit.is_some(), "expected cache hit after upsert");

    let (tombstoned, ratio, _) = store.invalidate(tenant, &["doc:reset".into()], 2, false);
    assert!(tombstoned >= 1, "expected at least one tombstone");
    assert!(ratio > 0.0);

    let (miss, _) = store
        .search(tenant, query, None, &[1, 2], 0.5, 8, None)
        .unwrap();
    assert!(miss.is_none(), "expected miss after invalidate");

    let (ok, before, after, _dur) = store.compact(tenant, true);
    assert!(ok, "forced compact should run");
    assert!(before >= after);

    let (live, tomb, _, _, _) = store.tenant_stats(tenant).expect("tenant stats");
    assert_eq!(live, after);
    assert_eq!(tomb, 0, "compact should clear tombstones");
}
