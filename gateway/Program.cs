using Gateway.Auth;
using Gateway.Services;
using SemanticCache.Contracts;
using SemanticCache.V1;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Options;

var builder = WebApplication.CreateBuilder(args);

builder.Services.Configure<EngineOptions>(builder.Configuration.GetSection(EngineOptions.Section));
builder.Services.Configure<LlmOptions>(builder.Configuration.GetSection(LlmOptions.Section));
builder.Services.Configure<MockDataOptions>(builder.Configuration.GetSection(MockDataOptions.Section));

// Resolve native DLL path before first P/Invoke.
var engineOpts = builder.Configuration.GetSection(EngineOptions.Section).Get<EngineOptions>() ?? new EngineOptions();
if (!string.IsNullOrWhiteSpace(engineOpts.NativeLibraryPath))
{
    var dir = Path.GetFullPath(engineOpts.NativeLibraryPath);
    NativeLibrary.SetDllImportResolver(typeof(HnswEngineNative).Assembly, (name, _, _) =>
    {
        if (!name.Equals(HnswEngineNative.DllName, StringComparison.OrdinalIgnoreCase) &&
            !name.Equals(HnswEngineNative.DllName + ".dll", StringComparison.OrdinalIgnoreCase))
            return IntPtr.Zero;
        var candidate = Path.Combine(dir, "HnswEngine.dll");
        return File.Exists(candidate) ? NativeLibrary.Load(candidate) : IntPtr.Zero;
    });
}

builder.Services.AddSingleton<NativeSemanticCache>();
builder.Services.AddSingleton<MockSeedState>();
builder.Services.AddSingleton<ISemanticEngineClient, CompositeSemanticEngineClient>();
builder.Services.AddHttpClient<ILlmClient, LlmClient>();
builder.Services.AddSingleton<ISemanticCacheOrchestrator, SemanticCacheOrchestrator>();
builder.Services.AddSingleton<ITenantContextAccessor, TenantContextAccessor>();
builder.Services.AddHostedService<MockDataSeeder>();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();

var app = builder.Build();

app.UseDefaultFiles();
app.UseStaticFiles();

if (app.Environment.IsDevelopment())
{
    app.UseSwagger();
    app.UseSwaggerUI();
}

app.MapPost("/v1/query", async (
    QueryRequest body,
    HttpContext http,
    ITenantContextAccessor tenants,
    ISemanticCacheOrchestrator orch,
    CancellationToken ct) =>
{
    if (string.IsNullOrWhiteSpace(body.Query))
        return Results.BadRequest(new { error = "query required" });

    var tenant = tenants.Resolve(http, body);
    var result = await orch.QueryAsync(body, tenant, ct);
    return Results.Ok(result);
})
.WithName("Query")
.WithTags("SemanticCache");

app.MapPost("/v1/invalidate", async (
    InvalidateEvent body,
    ISemanticEngineClient engine,
    CancellationToken ct) =>
{
    if (string.IsNullOrWhiteSpace(body.TenantId))
        return Results.BadRequest(new { error = "tenantId required" });

    var req = new InvalidateRequest
    {
        TenantId = body.TenantId,
        NewGeneration = body.NewGeneration == 0 ? ulong.MaxValue : body.NewGeneration,
        FlushTenant = body.FlushTenant,
    };
    req.DependencyIds.AddRange(body.DependencyIds);
    var resp = await engine.InvalidateAsync(req, ct);
    return Results.Ok(new
    {
        resp.Tombstoned,
        resp.TombstoneRatio,
        resp.CompactRecommended,
    });
})
.WithName("Invalidate")
.WithTags("SemanticCache");

app.MapPost("/v1/compact/{tenantId}", async (
    string tenantId,
    bool? force,
    ISemanticEngineClient engine,
    CancellationToken ct) =>
{
    var resp = await engine.CompactAsync(new CompactRequest
    {
        TenantId = tenantId,
        Force = force ?? false,
    }, ct);
    return Results.Ok(resp);
})
.WithName("Compact")
.WithTags("SemanticCache");

app.MapGet("/v1/stats", async (string? tenantId, ISemanticEngineClient engine, CancellationToken ct) =>
{
    var resp = await engine.StatsAsync(new StatsRequest { TenantId = tenantId ?? "" }, ct);
    return Results.Ok(resp);
})
.WithName("Stats")
.WithTags("SemanticCache");

app.MapGet("/v1/status", (
    IOptions<EngineOptions> opts,
    NativeSemanticCache native,
    ISemanticEngineClient engine,
    MockSeedState seed) =>
{
    var composite = engine as CompositeSemanticEngineClient;
    return Results.Ok(new
    {
        status = "ok",
        configuredMode = opts.Value.Mode,
        activeMode = composite?.ActiveMode ?? opts.Value.Mode,
        nativeAvailable = native.NativeAvailable,
        grpcAddress = opts.Value.Address,
        similarityThreshold = opts.Value.NativeSimilarityThreshold,
        mockEntries = MockDataCatalog.Items.Count,
        seededCount = seed.SeededCount,
        seedOk = seed.SeedOk,
        seedError = seed.LastError,
        lastSeedUtc = seed.LastSeedUtc,
        timeUtc = DateTime.UtcNow,
    });
})
.WithName("Status")
.WithTags("SemanticCache");

app.MapGet("/v1/mock-data", () => Results.Ok(MockDataCatalog.ToPublicDto()))
.WithName("MockData")
.WithTags("SemanticCache");

app.MapPost("/v1/seed", async (
    ISemanticEngineClient engine,
    MockSeedState seed,
    ILoggerFactory logs,
    CancellationToken ct) =>
{
    var logger = logs.CreateLogger("MockDataSeeder");
    var n = await MockDataSeeder.SeedAsync(engine, logger, ct);
    seed.Record(n, MockDataCatalog.Items.Count, n == 0 ? "seed produced 0 entries" : null);
    return Results.Ok(new { seeded = n, total = MockDataCatalog.Items.Count, seedOk = n >= MockDataCatalog.Items.Count });
})
.WithName("SeedMockData")
.WithTags("SemanticCache");

app.MapGet("/health", () => Results.Ok(new { status = "ok" }));

app.MapFallbackToFile("index.html");

app.Run();

public partial class Program;
