//! Cross-tenant isolation and RLS regression tests.

use HnswEngine::embed::HashEmbedder;
use HnswEngine::hnsw::HnswConfig;
use HnswEngine::store::SemanticStore;
use std::sync::Arc;

#[test]
fn cross_tenant_exact_key_does_not_leak() {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    store
        .upsert(
            "acme",
            Some("e1".into()),
            "payroll report",
            None,
            "ACME confidential payroll".into(),
            vec![10],
            vec!["doc:payroll".into()],
            1,
            Some("payroll report".into()),
            None,
        )
        .unwrap();

    let (hit, _) = store
        .search(
            "globex",
            "payroll report",
            None,
            &[10],
            0.01,
            16,
            Some("payroll report"),
        )
        .unwrap();
    assert!(hit.is_none(), "tenant globex must not see acme cache");
}

#[test]
fn rls_subset_check_enforced() {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    store
        .upsert(
            "t1",
            Some("e1".into()),
            "row locked answer",
            None,
            "secret row 7+9".into(),
            vec![7, 9],
            vec!["doc:x".into()],
            1,
            Some("row locked answer".into()),
            None,
        )
        .unwrap();

    let (denied, _) = store
        .search("t1", "row locked answer", None, &[7], 0.01, 8, Some("row locked answer"))
        .unwrap();
    assert!(denied.is_none(), "missing row 9 must deny");

    let (allowed, _) = store
        .search(
            "t1",
            "row locked answer",
            None,
            &[7, 9, 100],
            0.01,
            8,
            Some("row locked answer"),
        )
        .unwrap();
    assert_eq!(allowed.unwrap().completion, "secret row 7+9");
}

#[test]
fn invalidate_then_miss_then_compact() {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    for i in 0..20 {
        store
            .upsert(
                "t1",
                None,
                &format!("q{i}"),
                None,
                format!("a{i}"),
                vec![],
                vec!["doc:shared".into()],
                1,
                None,
                None,
            )
            .unwrap();
    }
    let (n, ratio, recommend) = store.invalidate("t1", &["doc:shared".into()], 2, false);
    assert_eq!(n, 20);
    assert!(ratio > 0.9);
    assert!(recommend);

    let (ok, before, after, _) = store.compact("t1", true);
    assert!(ok);
    assert!(before >= 20);
    assert_eq!(after, 0);
}

#[test]
fn paraphrase_can_hit_above_threshold() {
    let store = SemanticStore::new(Arc::new(HashEmbedder::new()), HnswConfig::default());
    store
        .upsert(
            "t1",
            None,
            "How do I reset my password?",
            None,
            "Use the reset link.".into(),
            vec![],
            vec!["doc:reset".into()],
            1,
            None,
            None,
        )
        .unwrap();

    let (hit, latency_ns) = store
        .search(
            "t1",
            "Steps to change lost password",
            None,
            &[],
            0.15, // hash embedder is coarse; threshold low for unit test
            8,
            None,
        )
        .unwrap();
    assert!(hit.is_some(), "paraphrase should hit");
    assert!(latency_ns > 0);
}
