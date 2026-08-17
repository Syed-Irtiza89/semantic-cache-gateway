using Invalidation;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.Configure<EngineOptions>(builder.Configuration.GetSection(EngineOptions.Section));
builder.Services.Configure<InvalidationOptions>(builder.Configuration.GetSection(InvalidationOptions.Section));
builder.Services.AddSingleton<ChangeFeed>();
builder.Services.AddHostedService<InvalidationWorker>();
builder.Services.AddHostedService<DemoChangeFeedProducer>();

// HTTP ingest for change events (production would use Kafka consumer).
builder.Services.AddSingleton<ChangeFeedIngest>();

var host = builder.Build();

// Lightweight HTTP listener for pushing invalidation events without a full web host.
_ = Task.Run(async () =>
{
    var ingest = host.Services.GetRequiredService<ChangeFeedIngest>();
    await ingest.RunAsync(host.Services.GetRequiredService<IHostApplicationLifetime>().ApplicationStopping);
});

host.Run();

/// <summary>POST http://127.0.0.1:5088/changes JSON DocumentChangeEvent</summary>
public sealed class ChangeFeedIngest
{
    private readonly ChangeFeed _feed;
    private readonly ILogger<ChangeFeedIngest> _logger;
    private readonly IConfiguration _config;

    public ChangeFeedIngest(ChangeFeed feed, ILogger<ChangeFeedIngest> logger, IConfiguration config)
    {
        _feed = feed;
        _logger = logger;
        _config = config;
    }

    public async Task RunAsync(CancellationToken ct)
    {
        var prefix = _config["Invalidation:Listen"] ?? "http://127.0.0.1:5088/";
        using var listener = new System.Net.HttpListener();
        listener.Prefixes.Add(prefix);
        try
        {
            listener.Start();
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Change-feed HTTP ingest disabled (could not bind {Prefix})", prefix);
            return;
        }

        _logger.LogInformation("Change-feed ingest listening on {Prefix}", prefix);
        while (!ct.IsCancellationRequested)
        {
            var ctx = await listener.GetContextAsync().WaitAsync(ct);
            _ = Task.Run(async () =>
            {
                try
                {
                    if (ctx.Request.HttpMethod == "POST" &&
                        ctx.Request.Url?.AbsolutePath.TrimEnd('/') == "/changes")
                    {
                        using var reader = new StreamReader(ctx.Request.InputStream);
                        var json = await reader.ReadToEndAsync(ct);
                        var evt = System.Text.Json.JsonSerializer.Deserialize<SemanticCache.Contracts.DocumentChangeEvent>(
                            json,
                            new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true });
                        if (evt is not null)
                        {
                            await _feed.PublishAsync(evt, ct);
                            ctx.Response.StatusCode = 202;
                        }
                        else
                        {
                            ctx.Response.StatusCode = 400;
                        }
                    }
                    else if (ctx.Request.HttpMethod == "GET" &&
                             ctx.Request.Url?.AbsolutePath.TrimEnd('/') == "/health")
                    {
                        ctx.Response.StatusCode = 200;
                        await ctx.Response.OutputStream.WriteAsync(System.Text.Encoding.UTF8.GetBytes("ok"), ct);
                    }
                    else
                    {
                        ctx.Response.StatusCode = 404;
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "ingest error");
                    ctx.Response.StatusCode = 500;
                }
                finally
                {
                    ctx.Response.Close();
                }
            }, ct);
        }
    }
}
