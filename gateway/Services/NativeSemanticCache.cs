using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Extensions.Options;

namespace Gateway.Services;

/// <summary>
/// P/Invoke bridge to the native HNSW engine (AVX2 + contiguous slab).
/// Vector index memory lives outside the .NET GC heap.
/// </summary>
public static class HnswEngineNative
{
    public const string DllName = "HnswEngine";

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int HnswEngine_Init();

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int SearchNearestNeighbor(float[] queryVector, float threshold);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int EmbedText(
        [MarshalAs(UnmanagedType.LPStr)] string text,
        [Out] float[] output,
        int dim);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int SearchNearestNeighborEx(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        float[] queryVector,
        int dim,
        float threshold,
        [In] ulong[]? aclIds,
        int aclLen,
        StringBuilder? completionOut,
        int completionCap,
        out float similarity);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int UpsertCachedResponse(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        float[] queryVector,
        int dim,
        [MarshalAs(UnmanagedType.LPStr)] string completion,
        [In] ulong[]? aclIds,
        int aclLen);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int UpsertCachedResponseEx(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        float[]? queryVector,
        int dim,
        [MarshalAs(UnmanagedType.LPStr)] string? query,
        [MarshalAs(UnmanagedType.LPStr)] string completion,
        [In] ulong[]? aclIds,
        int aclLen,
        byte[]? dependencyIdsPacked,
        ulong generation,
        [MarshalAs(UnmanagedType.LPStr)] string? semanticKey,
        [MarshalAs(UnmanagedType.LPStr)] string? entryId,
        out uint liveOut);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int InvalidateByDeps(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        byte[]? dependencyIdsPacked,
        ulong newGeneration,
        int flushTenant,
        out float tombstoneRatioOut,
        out int compactRecommendedOut);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int CompactTenant(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        int force,
        out uint entriesBeforeOut,
        out uint entriesAfterOut,
        out ulong durationNsOut);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    public static extern int GetStatsJson(
        [MarshalAs(UnmanagedType.LPStr)] string? tenantId,
        StringBuilder jsonOut,
        int jsonCap);

    /// <summary>Pack dependency ids as a\0b\0\0 for the native ABI.</summary>
    public static byte[] PackStrings(IEnumerable<string>? values)
    {
        var list = values?.Where(v => !string.IsNullOrEmpty(v)).ToList() ?? [];
        if (list.Count == 0)
            return [0];

        using var ms = new MemoryStream();
        foreach (var v in list)
        {
            var bytes = Encoding.UTF8.GetBytes(v);
            ms.Write(bytes, 0, bytes.Length);
            ms.WriteByte(0);
        }
        ms.WriteByte(0);
        return ms.ToArray();
    }
}

/// <summary>
/// High-level cache facade matching the gateway integration sample.
/// .NET owns HTTP/async; native owns the HNSW index.
/// </summary>
public sealed class NativeSemanticCache
{
    private readonly float _similarityThreshold;
    private readonly ILogger<NativeSemanticCache> _logger;
    private readonly Dictionary<int, string> _responseFallback = new();
    private readonly object _gate = new();

    public NativeSemanticCache(IOptions<EngineOptions> options, ILogger<NativeSemanticCache> logger)
    {
        _similarityThreshold = options.Value.NativeSimilarityThreshold <= 0
            ? 0.85f
            : options.Value.NativeSimilarityThreshold;
        _logger = logger;
        try
        {
            HnswEngineNative.HnswEngine_Init();
            NativeAvailable = true;
        }
        catch (DllNotFoundException ex)
        {
            _logger.LogWarning(ex, "HnswEngine.dll not found — native cache path disabled");
            NativeAvailable = false;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Failed to init HnswEngine");
            NativeAvailable = false;
        }
    }

    public bool NativeAvailable { get; }

    public Task<float[]> GenerateEmbeddingAsync(string userQuery, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        var embedding = new float[384];
        if (!NativeAvailable)
            throw new InvalidOperationException("HnswEngine.dll is not loaded");

        var rc = HnswEngineNative.EmbedText(userQuery, embedding, embedding.Length);
        if (rc != 0)
            throw new InvalidOperationException("EmbedText failed");
        return Task.FromResult(embedding);
    }

    public async Task<string?> GetCachedResponseAsync(
        string userQuery,
        string? tenantId = null,
        IReadOnlyList<ulong>? aclIds = null,
        CancellationToken ct = default)
    {
        if (!NativeAvailable)
            return null;

        float[] queryEmbedding = await GenerateEmbeddingAsync(userQuery, ct);

        var sb = new StringBuilder(4096);
        var acl = aclIds?.ToArray();
        float sim;
        int cachedNodeId = HnswEngineNative.SearchNearestNeighborEx(
            string.IsNullOrEmpty(tenantId) ? "default" : tenantId,
            queryEmbedding,
            queryEmbedding.Length,
            _similarityThreshold,
            acl,
            acl?.Length ?? 0,
            sb,
            sb.Capacity,
            out sim);

        if (cachedNodeId != -1)
        {
            var text = sb.ToString();
            if (!string.IsNullOrEmpty(text))
            {
                lock (_gate)
                    _responseFallback[cachedNodeId] = text;
                return text;
            }
            return RetrieveResponseFromMemory(cachedNodeId);
        }

        return null;
    }

    public async Task<int> PutCachedResponseAsync(
        string userQuery,
        string completion,
        string? tenantId = null,
        IReadOnlyList<ulong>? aclIds = null,
        IEnumerable<string>? dependencyIds = null,
        string? semanticKey = null,
        ulong generation = 1,
        CancellationToken ct = default)
    {
        if (!NativeAvailable)
            return -1;

        float[] emb = await GenerateEmbeddingAsync(userQuery, ct);
        var acl = aclIds?.ToArray();
        var packed = HnswEngineNative.PackStrings(dependencyIds);
        int id = HnswEngineNative.UpsertCachedResponseEx(
            tenantId,
            emb,
            emb.Length,
            userQuery,
            completion,
            acl,
            acl?.Length ?? 0,
            packed,
            generation == 0 ? 1UL : generation,
            semanticKey,
            null,
            out _);

        if (id >= 0)
        {
            lock (_gate)
                _responseFallback[id] = completion;
        }
        return id;
    }

    private string? RetrieveResponseFromMemory(int cachedNodeId)
    {
        lock (_gate)
            return _responseFallback.TryGetValue(cachedNodeId, out var s) ? s : null;
    }
}
