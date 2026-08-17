# .NET ↔ Native HNSW (P/Invoke)

## Why P/Invoke

The .NET GC must not relocate the contiguous embedding slab used by AVX2/HNSW.
Native code owns the index; ASP.NET Core owns HTTP ingress, auth, and LLM miss path.

```
HTTP → Gateway (.NET, async) ──P/Invoke──► HnswEngine.dll (Rust/C ABI)
                     │                          │
                     └── miss → LLM ──upsert────┘
```

Default gateway mode is **`Engine:Mode=Native`**. Invalidate, compact, and stats are implemented on the same in-process store (not stubs).

`Mode: Grpc` still talks to a separate `engine` process on `:50051` (use that when the invalidation worker should share the same cache as the gateway).

## Build the DLL

```bat
call "%VS%\VC\Auxiliary\Build\vcvars64.bat"
cd engine
cargo build --release
:: produces target\release\HnswEngine.dll
```

Or run `scripts/build_native_dll.ps1`.

Point the gateway at it:

```json
"Engine": {
  "Mode": "Native",
  "NativeLibraryPath": "../engine/target/release",
  "NativeSimilarityThreshold": 0.55
}
```

## C ABI

Declared in `native/HnswEngine.h`, implemented in `engine/src/ffi.rs`:

| Export | Purpose |
|--------|---------|
| `HnswEngine_Init` | Idempotent store init |
| `EmbedText` | Shared embedder (hash or ONNX when enabled) |
| `SearchNearestNeighbor` / `Ex` | Tenant + ACL search |
| `UpsertCachedResponse` | Legacy upsert |
| `UpsertCachedResponseEx` | Query, semantic key, packed deps, generation |
| `InvalidateByDeps` | Tombstone by dependency ids (`a\0b\0\0`) |
| `CompactTenant` | Offline rebuild + ArcSwap |
| `GetStatsJson` | Tenant stats as JSON |

Dependency / multi-string args use a **double-NUL-terminated** packed buffer: `dep1\0dep2\0\0`.

## C# surface

`gateway/Services/NativeSemanticCache.cs` — P/Invoke + `PackStrings`.

`gateway/Services/NativeSemanticEngineClient.cs` — full `ISemanticEngineClient` (Search / Upsert / Invalidate / Compact / Stats).
