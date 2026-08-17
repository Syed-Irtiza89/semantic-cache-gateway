//! C ABI for P/Invoke from .NET (`HnswEngine.dll`).
//!
//! Keeps the contiguous HNSW / embedding slab in native memory so the .NET GC
//! never relocates vector pages mid-search.

use crate::distance::l2_normalize;
use crate::embed::{default_embedder, Embedder};
use crate::hnsw::HnswConfig;
use crate::store::SemanticStore;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int, c_uint};
use std::sync::{Arc, OnceLock};

static STORE: OnceLock<Arc<SemanticStore>> = OnceLock::new();
static EMBEDDER: OnceLock<Arc<dyn Embedder>> = OnceLock::new();

fn store() -> &'static Arc<SemanticStore> {
    STORE.get_or_init(|| {
        let embedder = EMBEDDER.get_or_init(|| default_embedder()).clone();
        Arc::new(SemanticStore::new(embedder, HnswConfig::default()))
    })
}

fn embedder() -> &'static Arc<dyn Embedder> {
    EMBEDDER.get_or_init(|| default_embedder())
}

fn cstr<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// Parse a packed multi-string: `a\0b\0c\0\0` (double-NUL terminated).
fn packed_strings(ptr: *const c_char) -> Vec<String> {
    if ptr.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut p = ptr;
    unsafe {
        loop {
            if *p == 0 {
                // empty string → end of list
                break;
            }
            let s = match CStr::from_ptr(p).to_str() {
                Ok(v) => v.to_string(),
                Err(_) => break,
            };
            out.push(s);
            // advance past this C string + NUL
            while *p != 0 {
                p = p.add(1);
            }
            p = p.add(1);
        }
    }
    out
}

fn write_cstr(buf: *mut c_char, cap: c_int, s: &str) -> c_int {
    if buf.is_null() || cap <= 0 {
        return -1;
    }
    let bytes = s.as_bytes();
    let max = (cap as usize).saturating_sub(1);
    let n = bytes.len().min(max);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
    0
}

/// Initialize the native engine (idempotent). Returns 0 on success.
#[no_mangle]
pub extern "C" fn HnswEngine_Init() -> c_int {
    let _ = store();
    0
}

/// Embed text into a caller-owned float buffer (`dim` must be 384).
/// Returns 0 on success, -1 on error.
#[no_mangle]
pub extern "C" fn EmbedText(text: *const c_char, out: *mut c_float, dim: c_int) -> c_int {
    if out.is_null() || dim <= 0 {
        return -1;
    }
    let Some(t) = cstr(text) else {
        return -1;
    };
    let emb = match embedder().embed(t) {
        Ok(v) => v,
        Err(_) => return -1,
    };
    let n = (dim as usize).min(emb.len());
    unsafe {
        std::ptr::copy_nonoverlapping(emb.as_ptr(), out, n);
        for i in n..(dim as usize) {
            *out.add(i) = 0.0;
        }
    }
    0
}

/// Search a tenant shard. Returns node/entry index-like id (>=0) or -1 on miss.
#[no_mangle]
pub extern "C" fn SearchNearestNeighbor(query_vector: *const c_float, threshold: c_float) -> c_int {
    SearchNearestNeighborEx(
        std::ptr::null(),
        query_vector,
        384,
        threshold,
        std::ptr::null(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    )
}

/// Extended search with tenant, ACL, completion buffer, and similarity out-param.
#[no_mangle]
pub extern "C" fn SearchNearestNeighborEx(
    tenant_id: *const c_char,
    query_vector: *const c_float,
    dim: c_int,
    threshold: c_float,
    acl_ids: *const u64,
    acl_len: c_int,
    completion_out: *mut c_char,
    completion_cap: c_int,
    similarity_out: *mut c_float,
) -> c_int {
    if query_vector.is_null() || dim <= 0 {
        return -1;
    }
    let tenant = cstr(tenant_id).unwrap_or("default");
    let dim = dim as usize;
    let mut emb = unsafe { std::slice::from_raw_parts(query_vector, dim) }.to_vec();
    l2_normalize(&mut emb);

    let acl: &[u64] = if acl_ids.is_null() || acl_len <= 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(acl_ids, acl_len as usize) }
    };

    let thr = if threshold <= 0.0 { 0.85 } else { threshold };
    let Ok((hit, _)) = store().search(tenant, "", Some(emb), acl, thr, 8, None) else {
        return -1;
    };
    let Some(h) = hit else {
        return -1;
    };
    if !similarity_out.is_null() {
        unsafe {
            *similarity_out = h.similarity;
        }
    }
    if !completion_out.is_null() && completion_cap > 0 {
        let _ = write_cstr(completion_out, completion_cap, &h.completion);
    }
    (fxhash(&h.entry_id) & 0x7FFF_FFFF) as c_int
}

/// Legacy upsert. Returns opaque id (>=0) or -1.
#[no_mangle]
pub extern "C" fn UpsertCachedResponse(
    tenant_id: *const c_char,
    query_vector: *const c_float,
    dim: c_int,
    completion: *const c_char,
    acl_ids: *const u64,
    acl_len: c_int,
) -> c_int {
    let mut live: c_uint = 0;
    // Legacy path: single synthetic dependency so Ops demos still have a handle.
    let legacy_deps = b"doc:native\0\0";
    UpsertCachedResponseEx(
        tenant_id,
        query_vector,
        dim,
        std::ptr::null(),
        completion,
        acl_ids,
        acl_len,
        legacy_deps.as_ptr() as *const c_char,
        1,
        std::ptr::null(),
        std::ptr::null(),
        &mut live,
    )
}

/// Full upsert with query, semantic key, packed deps (`a\0b\0\0`), generation, entry id.
/// Returns opaque id (>=0) or -1. Writes live entry count to `live_out` when non-null.
#[no_mangle]
pub extern "C" fn UpsertCachedResponseEx(
    tenant_id: *const c_char,
    query_vector: *const c_float,
    dim: c_int,
    query: *const c_char,
    completion: *const c_char,
    acl_ids: *const u64,
    acl_len: c_int,
    dependency_ids_packed: *const c_char,
    generation: u64,
    semantic_key: *const c_char,
    entry_id: *const c_char,
    live_out: *mut c_uint,
) -> c_int {
    if completion.is_null() {
        return -1;
    }
    let tenant = cstr(tenant_id).unwrap_or("default");
    let Some(comp) = cstr(completion) else {
        return -1;
    };
    let q = cstr(query).unwrap_or("");
    let sem = cstr(semantic_key).map(|s| s.to_string());
    let eid = cstr(entry_id).map(|s| s.to_string());
    let deps = packed_strings(dependency_ids_packed);
    let gen = if generation == 0 { 1 } else { generation };

    let acl: Vec<u64> = if acl_ids.is_null() || acl_len <= 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(acl_ids, acl_len as usize) }.to_vec()
    };

    let emb = if !query_vector.is_null() && dim > 0 {
        let dim = dim as usize;
        let mut v = unsafe { std::slice::from_raw_parts(query_vector, dim) }.to_vec();
        l2_normalize(&mut v);
        Some(v)
    } else {
        None
    };

    if emb.is_none() && q.is_empty() {
        return -1;
    }

    match store().upsert(
        tenant,
        eid,
        q,
        emb,
        comp.to_string(),
        acl,
        deps,
        gen,
        sem,
        None,
    ) {
        Ok((id, live)) => {
            if !live_out.is_null() {
                unsafe {
                    *live_out = live;
                }
            }
            (fxhash(&id) & 0x7FFF_FFFF) as c_int
        }
        Err(_) => -1,
    }
}

/// Invalidate entries by packed dependency ids. Returns tombstoned count (>=0) or -1.
#[no_mangle]
pub extern "C" fn InvalidateByDeps(
    tenant_id: *const c_char,
    dependency_ids_packed: *const c_char,
    new_generation: u64,
    flush_tenant: c_int,
    tombstone_ratio_out: *mut c_float,
    compact_recommended_out: *mut c_int,
) -> c_int {
    let tenant = cstr(tenant_id).unwrap_or("default");
    let deps = packed_strings(dependency_ids_packed);
    let gen = if new_generation == 0 { 1 } else { new_generation };
    let (tombstoned, ratio, compact) =
        store().invalidate(tenant, &deps, gen, flush_tenant != 0);
    if !tombstone_ratio_out.is_null() {
        unsafe {
            *tombstone_ratio_out = ratio;
        }
    }
    if !compact_recommended_out.is_null() {
        unsafe {
            *compact_recommended_out = if compact { 1 } else { 0 };
        }
    }
    tombstoned as c_int
}

/// Compact a tenant shard. Returns 0 when a compact ran, -1 when skipped/failed.
/// Out-params: entries_before, entries_after, duration_ns.
#[no_mangle]
pub extern "C" fn CompactTenant(
    tenant_id: *const c_char,
    force: c_int,
    entries_before_out: *mut c_uint,
    entries_after_out: *mut c_uint,
    duration_ns_out: *mut u64,
) -> c_int {
    let tenant = cstr(tenant_id).unwrap_or("default");
    let (ok, before, after, duration_ns) = store().compact(tenant, force != 0);
    if !entries_before_out.is_null() {
        unsafe {
            *entries_before_out = before;
        }
    }
    if !entries_after_out.is_null() {
        unsafe {
            *entries_after_out = after;
        }
    }
    if !duration_ns_out.is_null() {
        unsafe {
            *duration_ns_out = duration_ns;
        }
    }
    if ok {
        0
    } else {
        -1
    }
}

/// Write stats JSON into `json_out`. If `tenant_id` is non-null/non-empty, single tenant;
/// otherwise all tenants. Returns 0 on success, -1 on error.
#[no_mangle]
pub extern "C" fn GetStatsJson(
    tenant_id: *const c_char,
    json_out: *mut c_char,
    json_cap: c_int,
) -> c_int {
    let tenant = cstr(tenant_id).unwrap_or("");
    let json = if tenant.is_empty() {
        let rows: Vec<String> = store()
            .all_stats()
            .into_iter()
            .map(|(t, live, tomb, ratio, searches, hits)| {
                format!(
                    "{{\"tenantId\":\"{}\",\"liveEntries\":{},\"tombstoned\":{},\"tombstoneRatio\":{:.6},\"searches\":{},\"hits\":{}}}",
                    escape_json(&t),
                    live,
                    tomb,
                    ratio,
                    searches,
                    hits
                )
            })
            .collect();
        format!("{{\"tenants\":[{}]}}", rows.join(","))
    } else {
        match store().tenant_stats(tenant) {
            Some((live, tomb, ratio, searches, hits)) => format!(
                "{{\"tenants\":[{{\"tenantId\":\"{}\",\"liveEntries\":{},\"tombstoned\":{},\"tombstoneRatio\":{:.6},\"searches\":{},\"hits\":{}}}]}}",
                escape_json(tenant),
                live,
                tomb,
                ratio,
                searches,
                hits
            ),
            None => format!(
                "{{\"tenants\":[{{\"tenantId\":\"{}\",\"liveEntries\":0,\"tombstoned\":0,\"tombstoneRatio\":0,\"searches\":0,\"hits\":0}}]}}",
                escape_json(tenant)
            ),
        }
    };
    write_cstr(json_out, json_cap, &json)
}

/// Free a CString allocated by this library (reserved for future string returns).
#[no_mangle]
pub extern "C" fn HnswEngine_FreeString(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(CString::from_raw(ptr));
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn fxhash(s: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn pack_deps(deps: &[&str]) -> Vec<u8> {
        let mut buf = Vec::new();
        for d in deps {
            buf.extend_from_slice(d.as_bytes());
            buf.push(0);
        }
        buf.push(0);
        buf
    }

    #[test]
    fn ffi_upsert_invalidate_compact_stats() {
        assert_eq!(HnswEngine_Init(), 0);
        let tenant = CString::new("ffi-demo").unwrap();
        let query = CString::new("How do I reset my password?").unwrap();
        let completion = CString::new("Reset via Settings > Security.").unwrap();
        let sem = CString::new("how do i reset my password").unwrap();
        let deps = pack_deps(&["doc:reset"]);
        let mut emb = [0f32; 384];
        assert_eq!(EmbedText(query.as_ptr(), emb.as_mut_ptr(), 384), 0);

        let mut live: c_uint = 0;
        let id = UpsertCachedResponseEx(
            tenant.as_ptr(),
            emb.as_ptr(),
            384,
            query.as_ptr(),
            completion.as_ptr(),
            std::ptr::null(),
            0,
            deps.as_ptr() as *const c_char,
            1,
            sem.as_ptr(),
            std::ptr::null(),
            &mut live,
        );
        assert!(id >= 0, "upsert failed");
        assert!(live >= 1);

        let mut sim = 0f32;
        let mut out = vec![0i8; 512];
        let hit = SearchNearestNeighborEx(
            tenant.as_ptr(),
            emb.as_ptr(),
            384,
            0.5,
            std::ptr::null(),
            0,
            out.as_mut_ptr(),
            out.len() as c_int,
            &mut sim,
        );
        assert!(hit >= 0, "expected hit after upsert");

        let mut ratio = 0f32;
        let mut compact_rec = 0;
        let tomb = InvalidateByDeps(
            tenant.as_ptr(),
            deps.as_ptr() as *const c_char,
            2,
            0,
            &mut ratio,
            &mut compact_rec,
        );
        assert!(tomb >= 1, "expected tombstones");

        let miss = SearchNearestNeighborEx(
            tenant.as_ptr(),
            emb.as_ptr(),
            384,
            0.5,
            std::ptr::null(),
            0,
            out.as_mut_ptr(),
            out.len() as c_int,
            &mut sim,
        );
        assert_eq!(miss, -1, "expected miss after invalidate");

        let mut before = 0u32;
        let mut after = 0u32;
        let mut dur = 0u64;
        assert_eq!(
            CompactTenant(tenant.as_ptr(), 1, &mut before, &mut after, &mut dur),
            0
        );

        let mut json = vec![0i8; 2048];
        assert_eq!(GetStatsJson(tenant.as_ptr(), json.as_mut_ptr(), 2048), 0);
        let s = unsafe { CStr::from_ptr(json.as_ptr()) }.to_string_lossy();
        assert!(s.contains("liveEntries"), "stats json: {s}");
    }
}
