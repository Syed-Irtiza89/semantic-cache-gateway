# Semantic Cache Gateway

High-throughput real-time semantic cache for AI workloads: a **Rust data plane** (hand-rolled AVX2 L2² + tenant-sharded HNSW, tombstone invalidation, RLS filtering) behind an **ASP.NET Core** control plane.

## Architecture

```
Client → ASP.NET Gateway ──P/Invoke──► HnswEngine.dll (in-process Native, default)
                │              └── or gRPC → engine process (:50051)
                └─ miss → LLM ──upsert──┘
```

| Component | Path | Role |
|-----------|------|------|
| Proto | `proto/semantic_cache.proto` | Search / Upsert / Invalidate / Compact / Stats |
| Engine | `engine/` | Rust gRPC server + `HnswEngine.dll` FFI, HNSW, embedders |
| Gateway | `gateway/` | HTTP ingress, tenant/RLS headers, hit/miss LLM, console UI |
| Invalidation | `invalidation/` | Change-feed → gRPC Invalidate / Compact (use with `Mode=Grpc`) |
| Contracts | `contracts/` | Shared models + generated gRPC client |

## Hard constraints (how they are solved)

1. **SIMD & HNSW** — AVX2 L2² distance (`engine/src/distance.rs`); per-tenant in-memory HNSW; exact `semantic_key` short-circuit before ANN.
2. **Atomic invalidation** — dependency map `doc_id → entries`; soft tombstones; offline compact with atomic `ArcSwap` root swap.
3. **Multi-tenant + RLS** — separate HNSW root per tenant; entry ACL must be a subset of caller ACL before a hit is returned.

## Prerequisites

- .NET SDK 10+
- Rust stable + **MSVC Build Tools** (Windows) or equivalent linker
- Optional: Python + `optimum[onnxruntime]` to export MiniLM ONNX

## Quick start (Native — default)

```powershell
# Build the native DLL once
.\scripts\build_native_dll.ps1

# Gateway (loads ../engine/target/release/HnswEngine.dll)
cd gateway
dotnet run
# → http://localhost:5176
```

Open the console UI, or:

```powershell
$headers = @{
  "X-Tenant-Id" = "demo"
  "X-Acl-Ids"   = "1,2"
  "Content-Type" = "application/json"
}
$body = '{"query":"How do I reset my password?","similarityThreshold":0.55}'
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:5176/v1/query -Headers $headers -Body $body
```

### Invalidate / compact (same Native store)

```powershell
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:5176/v1/invalidate -ContentType application/json -Body '{
  "tenantId":"demo",
  "dependencyIds":["doc:reset"],
  "newGeneration":2
}'
Invoke-RestMethod -Method POST -Uri "http://127.0.0.1:5176/v1/compact/demo?force=true"
Invoke-RestMethod -Uri "http://127.0.0.1:5176/v1/stats?tenantId=demo"
```

### Optional: gRPC engine + invalidation worker

```powershell
# Terminal 1 — Rust engine
cd engine
cargo run --release -- --listen 127.0.0.1:50051

# Terminal 2 — Gateway with Mode=Grpc
cd gateway
$env:Engine__Mode = "Grpc"
dotnet run

# Terminal 3 — Invalidation worker
cd invalidation
dotnet run
```

## ONNX MiniLM

```powershell
pip install "optimum[onnxruntime]" transformers
python scripts/export_minilm_onnx.py
$env:SEMANTIC_ONNX_MODEL = "$PWD\models\minilm\model.onnx"
cd engine
cargo run --release --features onnx
```

Without ONNX, the engine uses a deterministic 384-d `HashEmbedder` (good for tests / demos).

## Tests & benches

```powershell
cd engine
cargo test
cargo bench

cd ..
dotnet test
```

Isolation regressions live in `engine/tests/isolation.rs`. Native FFI invalidate→miss→compact is covered in `engine/src/ffi.rs` unit tests.

## Configuration

| Variable / key | Meaning |
|----------------|---------|
| `Engine:Mode` | `Native` (default) or `Grpc` |
| `Engine:NativeLibraryPath` | Directory with `HnswEngine.dll` |
| `Engine:Address` | gRPC endpoint (`http://127.0.0.1:50051`) |
| `Llm:Endpoint` | Real LLM URL; empty = mock completions |
| `SEMANTIC_ONNX_MODEL` | Path to MiniLM `model.onnx` |
| `Invalidation:CompactThreshold` | Tombstone ratio that triggers compact (default 0.25) |

## Auth headers

| Header | Purpose |
|--------|---------|
| `X-Tenant-Id` | Tenant shard key |
| `X-Acl-Ids` | Comma-separated row/capability IDs (RLS) |
| `X-User-Id` | Optional audit identity |
