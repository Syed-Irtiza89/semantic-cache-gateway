using System.Threading.Channels;
using Grpc.Net.Client;
using Microsoft.Extensions.Options;
using SemanticCache.Contracts;
using SemanticCache.V1;

namespace Invalidation;

public sealed class EngineOptions
{
    public const string Section = "Engine";
    public string Address { get; set; } = "http://127.0.0.1:50051";
}

public sealed class InvalidationOptions
{
    public const string Section = "Invalidation";
    /// <summary>Tombstone ratio that triggers automatic compact.</summary>
    public float CompactThreshold { get; set; } = 0.25f;
    /// <summary>When true, watch an in-process demo change feed.</summary>
    public bool EnableDemoFeed { get; set; } = true;
    public int DemoIntervalMs { get; set; } = 15_000;
}

/// <summary>In-memory change-feed channel (swap for Kafka/Event Hubs in production).</summary>
public sealed class ChangeFeed
{
    private readonly Channel<DocumentChangeEvent> _channel =
        Channel.CreateUnbounded<DocumentChangeEvent>(new UnboundedChannelOptions
        {
            SingleReader = true,
            SingleWriter = false,
        });

    public ValueTask PublishAsync(DocumentChangeEvent evt, CancellationToken ct = default) =>
        _channel.Writer.WriteAsync(evt, ct);

    public IAsyncEnumerable<DocumentChangeEvent> ReadAllAsync(CancellationToken ct) =>
        _channel.Reader.ReadAllAsync(ct);
}

public sealed class InvalidationWorker : BackgroundService
{
    private readonly ILogger<InvalidationWorker> _logger;
    private readonly ChangeFeed _feed;
    private readonly EngineOptions _engineOptions;
    private readonly InvalidationOptions _options;

    public InvalidationWorker(
        ILogger<InvalidationWorker> logger,
        ChangeFeed feed,
        IOptions<EngineOptions> engineOptions,
        IOptions<InvalidationOptions> options)
    {
        _logger = logger;
        _feed = feed;
        _engineOptions = engineOptions.Value;
        _options = options.Value;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var channel = GrpcChannel.ForAddress(_engineOptions.Address);
        var client = new SemanticCache.V1.SemanticCache.SemanticCacheClient(channel);

        _logger.LogInformation("Invalidation worker connected to {Address}", _engineOptions.Address);

        await foreach (var change in _feed.ReadAllAsync(stoppingToken))
        {
            try
            {
                var req = new InvalidateRequest
                {
                    TenantId = change.TenantId,
                    NewGeneration = change.Generation == 0 ? ulong.MaxValue : change.Generation,
                };
                req.DependencyIds.Add(change.DocumentId);

                var resp = await client.InvalidateAsync(req, cancellationToken: stoppingToken);
                _logger.LogInformation(
                    "Invalidated tenant={Tenant} doc={Doc} tombstoned={Count} ratio={Ratio:F3}",
                    change.TenantId, change.DocumentId, resp.Tombstoned, resp.TombstoneRatio);

                if (resp.CompactRecommended || resp.TombstoneRatio >= _options.CompactThreshold)
                {
                    var compact = await client.CompactAsync(new CompactRequest
                    {
                        TenantId = change.TenantId,
                        Force = true,
                    }, cancellationToken: stoppingToken);
                    _logger.LogInformation(
                        "Compacted tenant={Tenant} {Before}->{After} in {Ns}ns ok={Ok}",
                        change.TenantId, compact.EntriesBefore, compact.EntriesAfter, compact.DurationNs, compact.Ok);
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogError(ex, "Failed to process change for {Doc}", change.DocumentId);
            }
        }
    }
}

/// <summary>Optional demo producer that emits synthetic document updates.</summary>
public sealed class DemoChangeFeedProducer : BackgroundService
{
    private readonly ChangeFeed _feed;
    private readonly InvalidationOptions _options;
    private readonly ILogger<DemoChangeFeedProducer> _logger;

    public DemoChangeFeedProducer(
        ChangeFeed feed,
        IOptions<InvalidationOptions> options,
        ILogger<DemoChangeFeedProducer> logger)
    {
        _feed = feed;
        _options = options.Value;
        _logger = logger;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        if (!_options.EnableDemoFeed)
            return;

        var gen = 2ul;
        while (!stoppingToken.IsCancellationRequested)
        {
            await Task.Delay(_options.DemoIntervalMs, stoppingToken);
            var evt = new DocumentChangeEvent
            {
                TenantId = "demo",
                DocumentId = "doc:reset",
                Generation = gen++,
            };
            await _feed.PublishAsync(evt, stoppingToken);
            _logger.LogDebug("Demo feed published {Doc} gen={Gen}", evt.DocumentId, evt.Generation);
        }
    }
}
