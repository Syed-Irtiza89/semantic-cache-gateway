using Microsoft.Extensions.Options;
using SemanticCache.V1;

namespace Gateway.Services;

public sealed class MockDataOptions
{
    public const string Section = "MockData";
    public bool SeedOnStartup { get; set; } = true;
    public int SeedRetries { get; set; } = 3;
    public int SeedRetryDelayMs { get; set; } = 250;
}

public sealed record MockCacheItem(
    string TenantId,
    string Query,
    string Completion,
    ulong[] AclIds,
    string[] DependencyIds,
    string? SemanticKey = null);

/// <summary>Tracks last seed outcome for /v1/status.</summary>
public sealed class MockSeedState
{
    private readonly object _gate = new();
    public int SeededCount { get; private set; }
    public int Total { get; private set; } = MockDataCatalog.Items.Count;
    public bool SeedOk => SeededCount > 0 && SeededCount >= Total;
    public DateTimeOffset? LastSeedUtc { get; private set; }
    public string? LastError { get; private set; }

    public void Record(int seeded, int total, string? error = null)
    {
        lock (_gate)
        {
            SeededCount = seeded;
            Total = total;
            LastSeedUtc = DateTimeOffset.UtcNow;
            LastError = error;
        }
    }
}

/// <summary>Demo corpus for local UI / hit demos.</summary>
public static class MockDataCatalog
{
    public static IReadOnlyList<MockCacheItem> Items { get; } =
    [
        new("demo", "How do I reset my password?",
            "Go to Settings > Security > Reset password. Check your email for the link. The link expires in 30 minutes.",
            [1, 2], ["doc:reset"], "how do i reset my password"),
        new("demo", "Steps to change lost password",
            "Go to Settings > Security > Reset password. Check your email for the link. The link expires in 30 minutes.",
            [1, 2], ["doc:reset"], "steps to change lost password"),
        new("demo", "Help me recover account login credentials",
            "Use account recovery: verify email or phone, then set a new password. Contact IT if MFA is locked.",
            [1, 2], ["doc:reset"], "help me recover account login credentials"),
        new("demo", "What is the weather in Paris today?",
            "Mock forecast for Paris: 18 C, light clouds, light wind from the west.",
            [1], ["doc:weather"], "what is the weather in paris today"),
        new("demo", "How do I export my invoices as CSV?",
            "Open Billing > Invoices > Export. Choose CSV and a date range, then Download.",
            [1, 3], ["doc:billing"], "how do i export my invoices as csv"),
        new("demo", "Where is the refund policy?",
            "Refunds are available within 14 days for unused seats. See Policy > Refunds or email billing@example.com.",
            [1], ["doc:policy"], "where is the refund policy"),
        new("demo", "How do I add a teammate to my workspace?",
            "Open Workspace > Members > Invite. Enter their email and role (Viewer, Editor, Admin).",
            [1, 2], ["doc:workspace"], "how do i add a teammate to my workspace"),
        new("demo", "What are your business hours?",
            "Support is available Monday to Friday, 09:00-18:00 UTC. Priority plans include weekend chat.",
            [1], ["doc:support"], "what are your business hours"),
        new("acme", "show me the payroll runbook steps",
            "ACME payroll runbook: 1) Lock timesheets 2) Run payroll draft 3) Manager approve 4) Submit to bank.",
            [42], ["doc:payroll"], "show me the payroll runbook steps"),
        new("acme", "How do I approve overtime for my team?",
            "ACME managers: Time > Overtime > Pending. Approve or reject each request before Friday 15:00.",
            [42, 7], ["doc:payroll"], "how do i approve overtime for my team"),
        new("globex", "What is our VPN setup guide?",
            "GLOBEX VPN: install GlobalProtect, use SSO, then connect to gateway vpn.globex.example.",
            [10], ["doc:vpn"], "what is our vpn setup guide"),
        new("globex", "How do I request a laptop refresh?",
            "GLOBEX IT portal > Hardware > Refresh. Approvals need manager and asset tag photos.",
            [10, 11], ["doc:hardware"], "how do i request a laptop refresh"),
    ];

    public static object ToPublicDto() => new
    {
        tenants = new[] { "demo", "acme", "globex" },
        examples = Items.Select(i => new { i.TenantId, i.Query, i.Completion, acl = i.AclIds }).ToArray(),
        batchLines = Items.Where(i => i.TenantId == "demo").Select(i => i.Query).Take(6).ToArray(),
        savedDefaults = Items.Where(i => i.TenantId == "demo").Take(4).Select(i => new
        {
            query = i.Query,
            tenant = i.TenantId,
            acl = string.Join(",", i.AclIds),
        }).ToArray(),
    };
}

public sealed class MockDataSeeder : IHostedService
{
    private readonly IServiceProvider _sp;
    private readonly ILogger<MockDataSeeder> _logger;
    private readonly MockDataOptions _options;
    private readonly MockSeedState _state;

    public MockDataSeeder(
        IServiceProvider sp,
        IOptions<MockDataOptions> options,
        MockSeedState state,
        ILogger<MockDataSeeder> logger)
    {
        _sp = sp;
        _options = options.Value;
        _state = state;
        _logger = logger;
    }

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        if (!_options.SeedOnStartup)
            return;

        await Task.Yield();
        var retries = Math.Max(1, _options.SeedRetries);
        Exception? last = null;
        for (var attempt = 1; attempt <= retries; attempt++)
        {
            try
            {
                using var scope = _sp.CreateScope();
                var engine = scope.ServiceProvider.GetRequiredService<ISemanticEngineClient>();
                var n = await SeedAsync(engine, _logger, cancellationToken);
                _state.Record(n, MockDataCatalog.Items.Count);
                _logger.LogInformation(
                    "Seeded {Count}/{Total} mock cache entries (attempt {Attempt})",
                    n,
                    MockDataCatalog.Items.Count,
                    attempt);
                if (n > 0)
                    return;
            }
            catch (Exception ex)
            {
                last = ex;
                _logger.LogWarning(ex, "Mock seed attempt {Attempt}/{Retries} failed", attempt, retries);
            }

            if (attempt < retries)
                await Task.Delay(_options.SeedRetryDelayMs, cancellationToken);
        }

        _state.Record(0, MockDataCatalog.Items.Count, last?.Message ?? "seed produced 0 entries");
        _logger.LogWarning("Mock data seed finished with 0 entries");
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;

    public static Task<int> SeedAsync(ISemanticEngineClient engine, CancellationToken ct = default) =>
        SeedAsync(engine, null, ct);

    public static async Task<int> SeedAsync(
        ISemanticEngineClient engine,
        ILogger? logger,
        CancellationToken ct = default)
    {
        var count = 0;
        foreach (var item in MockDataCatalog.Items)
        {
            var req = new UpsertRequest
            {
                TenantId = item.TenantId,
                Query = item.Query,
                Completion = item.Completion,
                Generation = 1,
                SemanticKey = item.SemanticKey ?? "",
                ContentHash = Convert.ToHexString(
                    System.Security.Cryptography.SHA256.HashData(
                        System.Text.Encoding.UTF8.GetBytes(item.Completion))).ToLowerInvariant(),
            };
            req.AclIds.AddRange(item.AclIds);
            req.DependencyIds.AddRange(item.DependencyIds);
            try
            {
                var resp = await engine.UpsertAsync(req, ct);
                if (resp.Ok)
                {
                    count++;
                }
                else
                {
                    logger?.LogWarning(
                        "Mock upsert returned Ok=false for tenant={Tenant} query={Query}",
                        item.TenantId,
                        item.Query);
                }
            }
            catch (Exception ex)
            {
                logger?.LogWarning(
                    ex,
                    "Mock upsert failed for tenant={Tenant} query={Query}",
                    item.TenantId,
                    item.Query);
            }
        }
        return count;
    }
}
