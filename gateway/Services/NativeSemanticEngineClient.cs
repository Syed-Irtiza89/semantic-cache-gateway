using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using SemanticCache.V1;

namespace Gateway.Services;

/// <summary>
/// ISemanticEngineClient backed by P/Invoke into HnswEngine.dll.
/// Prefer this on the hot path so GC pressure never touches the vector slab.
/// </summary>
public sealed class NativeSemanticEngineClient : ISemanticEngineClient
{
    private readonly NativeSemanticCache _cache;
    private readonly EngineOptions _options;
    private readonly ILogger<NativeSemanticEngineClient> _logger;

    public NativeSemanticEngineClient(
        NativeSemanticCache cache,
        IOptions<EngineOptions> options,
        ILogger<NativeSemanticEngineClient> logger)
    {
        _cache = cache;
        _options = options.Value;
        _logger = logger;
    }

    public bool IsAvailable => _cache.NativeAvailable;

    public async Task<SearchResponse> SearchAsync(SearchRequest request, CancellationToken ct = default)
    {
        EnsureNative();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var threshold = request.SimilarityThreshold > 0
            ? request.SimilarityThreshold
            : _options.NativeSimilarityThreshold;

        float[] emb;
        if (request.Embedding.Count > 0)
        {
            emb = request.Embedding.ToArray();
        }
        else
        {
            emb = await _cache.GenerateEmbeddingAsync(request.Query, ct);
        }

        var sb = new StringBuilder(8192);
        var acl = request.AclIds.Count > 0 ? request.AclIds.ToArray() : null;
        float sim;
        int id = HnswEngineNative.SearchNearestNeighborEx(
            request.TenantId,
            emb,
            emb.Length,
            threshold <= 0 ? 0.85f : threshold,
            acl,
            acl?.Length ?? 0,
            sb,
            sb.Capacity,
            out sim);

        sw.Stop();
        if (id == -1)
        {
            return new SearchResponse
            {
                Hit = false,
                LatencyNs = (ulong)(sw.Elapsed.TotalNanoseconds),
                MissReason = "no_acl_match_or_below_threshold",
            };
        }

        return new SearchResponse
        {
            Hit = true,
            EntryId = id.ToString(),
            Completion = sb.ToString(),
            Similarity = sim,
            LatencyNs = (ulong)(sw.Elapsed.TotalNanoseconds),
        };
    }

    public async Task<UpsertResponse> UpsertAsync(UpsertRequest request, CancellationToken ct = default)
    {
        EnsureNative();

        float[]? emb = null;
        if (request.Embedding.Count > 0)
            emb = request.Embedding.ToArray();
        else if (!string.IsNullOrEmpty(request.Query))
            emb = await _cache.GenerateEmbeddingAsync(request.Query, ct);
        else
            return new UpsertResponse { Ok = false };

        var acl = request.AclIds.Count > 0 ? request.AclIds.ToArray() : null;
        var packed = HnswEngineNative.PackStrings(request.DependencyIds);
        var gen = request.Generation == 0 ? 1UL : request.Generation;

        int id = HnswEngineNative.UpsertCachedResponseEx(
            request.TenantId,
            emb,
            emb.Length,
            request.Query,
            request.Completion,
            acl,
            acl?.Length ?? 0,
            packed,
            gen,
            string.IsNullOrEmpty(request.SemanticKey) ? null : request.SemanticKey,
            string.IsNullOrEmpty(request.EntryId) ? null : request.EntryId,
            out var live);

        return new UpsertResponse
        {
            Ok = id >= 0,
            EntryId = id >= 0 ? id.ToString() : "",
            LiveEntries = id >= 0 ? live : 0u,
        };
    }

    public Task<InvalidateResponse> InvalidateAsync(InvalidateRequest request, CancellationToken ct = default)
    {
        EnsureNative();
        ct.ThrowIfCancellationRequested();

        var packed = HnswEngineNative.PackStrings(request.DependencyIds);
        var gen = request.NewGeneration == 0 ? 1UL : request.NewGeneration;
        int tombstoned = HnswEngineNative.InvalidateByDeps(
            request.TenantId,
            packed,
            gen,
            request.FlushTenant ? 1 : 0,
            out var ratio,
            out var compactRec);

        if (tombstoned < 0)
        {
            _logger.LogWarning("Native InvalidateByDeps failed for tenant {Tenant}", request.TenantId);
            return Task.FromResult(new InvalidateResponse());
        }

        return Task.FromResult(new InvalidateResponse
        {
            Tombstoned = (uint)tombstoned,
            TombstoneRatio = ratio,
            CompactRecommended = compactRec != 0,
        });
    }

    public Task<CompactResponse> CompactAsync(CompactRequest request, CancellationToken ct = default)
    {
        EnsureNative();
        ct.ThrowIfCancellationRequested();

        int rc = HnswEngineNative.CompactTenant(
            request.TenantId,
            request.Force ? 1 : 0,
            out var before,
            out var after,
            out var durationNs);

        return Task.FromResult(new CompactResponse
        {
            Ok = rc == 0,
            EntriesBefore = before,
            EntriesAfter = after,
            DurationNs = durationNs,
        });
    }

    public Task<StatsResponse> StatsAsync(StatsRequest request, CancellationToken ct = default)
    {
        EnsureNative();
        ct.ThrowIfCancellationRequested();

        var sb = new StringBuilder(8192);
        var tenant = string.IsNullOrWhiteSpace(request.TenantId) ? null : request.TenantId;
        int rc = HnswEngineNative.GetStatsJson(tenant, sb, sb.Capacity);
        if (rc != 0)
        {
            _logger.LogWarning("Native GetStatsJson failed");
            return Task.FromResult(new StatsResponse());
        }

        var resp = new StatsResponse();
        try
        {
            using var doc = JsonDocument.Parse(sb.ToString());
            if (doc.RootElement.TryGetProperty("tenants", out var tenants))
            {
                foreach (var t in tenants.EnumerateArray())
                {
                    resp.Tenants.Add(new TenantStats
                    {
                        TenantId = t.TryGetProperty("tenantId", out var id) ? id.GetString() ?? "" : "",
                        LiveEntries = t.TryGetProperty("liveEntries", out var live) ? live.GetUInt32() : 0,
                        TombstonedEntries = t.TryGetProperty("tombstoned", out var tomb) ? tomb.GetUInt32() : 0,
                        TombstoneRatio = t.TryGetProperty("tombstoneRatio", out var ratio) ? ratio.GetSingle() : 0,
                        SearchCount = t.TryGetProperty("searches", out var s) ? s.GetUInt64() : 0,
                        HitCount = t.TryGetProperty("hits", out var h) ? h.GetUInt64() : 0,
                    });
                }
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to parse native stats JSON: {Json}", sb.ToString());
        }

        return Task.FromResult(resp);
    }

    private void EnsureNative()
    {
        if (!_cache.NativeAvailable)
            throw new InvalidOperationException("HnswEngine.dll is not loaded");
    }
}
