using Grpc.Net.Client;
using Microsoft.Extensions.Options;
using SemanticCache.V1;

namespace Gateway.Services;

public sealed class EngineOptions
{
    public const string Section = "Engine";

    /// <summary>Native (P/Invoke HnswEngine.dll, default) or Grpc.</summary>
    public string Mode { get; set; } = "Native";

    public string Address { get; set; } = "http://127.0.0.1:50051";

    /// <summary>Directory containing HnswEngine.dll (optional; defaults to app base).</summary>
    public string? NativeLibraryPath { get; set; }

    public float NativeSimilarityThreshold { get; set; } = 0.55f;
}

public interface ISemanticEngineClient
{
    Task<SearchResponse> SearchAsync(SearchRequest request, CancellationToken ct = default);
    Task<UpsertResponse> UpsertAsync(UpsertRequest request, CancellationToken ct = default);
    Task<InvalidateResponse> InvalidateAsync(InvalidateRequest request, CancellationToken ct = default);
    Task<CompactResponse> CompactAsync(CompactRequest request, CancellationToken ct = default);
    Task<StatsResponse> StatsAsync(StatsRequest request, CancellationToken ct = default);
}

public sealed class SemanticEngineClient : ISemanticEngineClient, IDisposable
{
    private readonly GrpcChannel _channel;
    private readonly SemanticCache.V1.SemanticCache.SemanticCacheClient _client;

    public SemanticEngineClient(IOptions<EngineOptions> options)
    {
        var address = options.Value.Address;
        _channel = GrpcChannel.ForAddress(address);
        _client = new SemanticCache.V1.SemanticCache.SemanticCacheClient(_channel);
    }

    public Task<SearchResponse> SearchAsync(SearchRequest request, CancellationToken ct = default) =>
        _client.SearchAsync(request, cancellationToken: ct).ResponseAsync;

    public Task<UpsertResponse> UpsertAsync(UpsertRequest request, CancellationToken ct = default) =>
        _client.UpsertAsync(request, cancellationToken: ct).ResponseAsync;

    public Task<InvalidateResponse> InvalidateAsync(InvalidateRequest request, CancellationToken ct = default) =>
        _client.InvalidateAsync(request, cancellationToken: ct).ResponseAsync;

    public Task<CompactResponse> CompactAsync(CompactRequest request, CancellationToken ct = default) =>
        _client.CompactAsync(request, cancellationToken: ct).ResponseAsync;

    public Task<StatsResponse> StatsAsync(StatsRequest request, CancellationToken ct = default) =>
        _client.StatsAsync(request, cancellationToken: ct).ResponseAsync;

    public void Dispose() => _channel.Dispose();
}

/// <summary>Chooses Native P/Invoke when Mode=Native and DLL loads; otherwise gRPC.</summary>
public sealed class CompositeSemanticEngineClient : ISemanticEngineClient
{
    private readonly ISemanticEngineClient _inner;

    public string ActiveMode { get; }
    public bool NativeAvailable { get; }

    public CompositeSemanticEngineClient(
        IOptions<EngineOptions> options,
        NativeSemanticCache nativeCache,
        ILogger<NativeSemanticEngineClient> nativeLog,
        ILogger<SemanticEngineClient> grpcLog)
    {
        NativeAvailable = nativeCache.NativeAvailable;
        var mode = options.Value.Mode?.Trim() ?? "Grpc";
        if (mode.Equals("Native", StringComparison.OrdinalIgnoreCase) && nativeCache.NativeAvailable)
        {
            _inner = new NativeSemanticEngineClient(nativeCache, options, nativeLog);
            ActiveMode = "Native";
        }
        else
        {
            if (mode.Equals("Native", StringComparison.OrdinalIgnoreCase))
                nativeLog.LogWarning("Native mode requested but HnswEngine.dll missing; falling back to gRPC");
            _inner = new SemanticEngineClient(options);
            ActiveMode = "Grpc";
            _ = grpcLog;
        }
    }

    public Task<SearchResponse> SearchAsync(SearchRequest request, CancellationToken ct = default) =>
        _inner.SearchAsync(request, ct);

    public Task<UpsertResponse> UpsertAsync(UpsertRequest request, CancellationToken ct = default) =>
        _inner.UpsertAsync(request, ct);

    public Task<InvalidateResponse> InvalidateAsync(InvalidateRequest request, CancellationToken ct = default) =>
        _inner.InvalidateAsync(request, ct);

    public Task<CompactResponse> CompactAsync(CompactRequest request, CancellationToken ct = default) =>
        _inner.CompactAsync(request, ct);

    public Task<StatsResponse> StatsAsync(StatsRequest request, CancellationToken ct = default) =>
        _inner.StatsAsync(request, ct);
}
