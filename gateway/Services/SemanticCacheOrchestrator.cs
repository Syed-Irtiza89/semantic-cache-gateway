using System.Diagnostics;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using SemanticCache.Contracts;
using SemanticCache.V1;

namespace Gateway.Services;

public sealed class LlmOptions
{
    public const string Section = "Llm";
    /// <summary>When empty, use the deterministic mock completion.</summary>
    public string? Endpoint { get; set; }
    public string? ApiKey { get; set; }
    public string Model { get; set; } = "mock-gpt";
    public int SimulatedLatencyMs { get; set; } = 50;
}

public interface ILlmClient
{
    Task<string> CompleteAsync(string query, TenantContext tenant, CancellationToken ct = default);
}

public sealed class LlmClient : ILlmClient
{
    private readonly HttpClient _http;
    private readonly LlmOptions _options;
    private readonly ILogger<LlmClient> _logger;

    public LlmClient(HttpClient http, IOptions<LlmOptions> options, ILogger<LlmClient> logger)
    {
        _http = http;
        _options = options.Value;
        _logger = logger;
    }

    public async Task<string> CompleteAsync(string query, TenantContext tenant, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(_options.Endpoint))
        {
            if (_options.SimulatedLatencyMs > 0)
            {
                await Task.Delay(_options.SimulatedLatencyMs, ct);
            }
            return $"[mock:{_options.Model}/tenant={tenant.TenantId}] {Summarize(query)}";
        }

        using var req = new HttpRequestMessage(HttpMethod.Post, _options.Endpoint);
        if (!string.IsNullOrEmpty(_options.ApiKey))
        {
            req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", _options.ApiKey);
        }
        req.Content = JsonContent.Create(new
        {
            model = _options.Model,
            messages = new[] { new { role = "user", content = query } }
        });
        var resp = await _http.SendAsync(req, ct);
        resp.EnsureSuccessStatusCode();
        using var doc = await JsonDocument.ParseAsync(await resp.Content.ReadAsStreamAsync(ct), cancellationToken: ct);
        if (doc.RootElement.TryGetProperty("choices", out var choices) &&
            choices.GetArrayLength() > 0 &&
            choices[0].TryGetProperty("message", out var msg) &&
            msg.TryGetProperty("content", out var content))
        {
            return content.GetString() ?? "";
        }
        _logger.LogWarning("Unexpected LLM response shape; returning raw body");
        return await resp.Content.ReadAsStringAsync(ct);
    }

    private static string Summarize(string query)
    {
        var q = query.Trim();
        if (q.Length > 120) q = q[..120] + "…";
        return $"Answer for: {q}";
    }
}

public interface ISemanticCacheOrchestrator
{
    Task<QueryResponse> QueryAsync(QueryRequest request, TenantContext tenant, CancellationToken ct = default);
}

public sealed class SemanticCacheOrchestrator : ISemanticCacheOrchestrator
{
    private readonly ISemanticEngineClient _engine;
    private readonly ILlmClient _llm;
    private readonly ILogger<SemanticCacheOrchestrator> _logger;

    public SemanticCacheOrchestrator(
        ISemanticEngineClient engine,
        ILlmClient llm,
        ILogger<SemanticCacheOrchestrator> logger)
    {
        _engine = engine;
        _llm = llm;
        _logger = logger;
    }

    public async Task<QueryResponse> QueryAsync(QueryRequest request, TenantContext tenant, CancellationToken ct = default)
    {
        var sw = Stopwatch.StartNew();
        var search = new SearchRequest
        {
            TenantId = tenant.TenantId,
            Query = request.Query,
            SimilarityThreshold = request.SimilarityThreshold,
            TopK = request.TopK == 0 ? 8u : request.TopK,
            SemanticKey = request.SemanticKey ?? NormalizeSemanticKey(request.Query),
        };
        search.AclIds.AddRange(tenant.AclIds);

        SearchResponse? hit = null;
        try
        {
            hit = await _engine.SearchAsync(search, ct);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Engine search failed; treating as miss");
        }

        if (hit is { Hit: true })
        {
            return new QueryResponse
            {
                CacheHit = true,
                Completion = hit.Completion,
                Similarity = hit.Similarity,
                EntryId = hit.EntryId,
                EngineLatencyNs = (long)hit.LatencyNs,
            };
        }

        var completion = await _llm.CompleteAsync(request.Query, tenant, ct);
        var deps = InferDependencies(request.Query);
        var upsert = new UpsertRequest
        {
            TenantId = tenant.TenantId,
            Query = request.Query,
            Completion = completion,
            Generation = 1,
            SemanticKey = search.SemanticKey,
            ContentHash = Sha256Hex(completion),
        };
        upsert.AclIds.AddRange(tenant.AclIds);
        upsert.DependencyIds.AddRange(deps);

        try
        {
            var stored = await _engine.UpsertAsync(upsert, ct);
            return new QueryResponse
            {
                CacheHit = false,
                Completion = completion,
                Similarity = 0,
                EntryId = stored.EntryId,
                EngineLatencyNs = sw.Elapsed.Ticks * 100,
                MissReason = hit?.MissReason ?? "miss",
            };
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Engine upsert failed; returning LLM response without cache");
            return new QueryResponse
            {
                CacheHit = false,
                Completion = completion,
                MissReason = "upsert_failed",
                EngineLatencyNs = sw.Elapsed.Ticks * 100,
            };
        }
    }

    public static string NormalizeSemanticKey(string query)
    {
        var sb = new StringBuilder(query.Length);
        var prevSpace = false;
        foreach (var ch in query.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(ch))
            {
                sb.Append(ch);
                prevSpace = false;
            }
            else if (!prevSpace)
            {
                sb.Append(' ');
                prevSpace = true;
            }
        }
        return sb.ToString().Trim();
    }

    private static IEnumerable<string> InferDependencies(string query)
    {
        // MVP: single synthetic doc dependency bucket keyed by coarse topic token.
        var key = NormalizeSemanticKey(query);
        var token = key.Split(' ', StringSplitOptions.RemoveEmptyEntries).FirstOrDefault() ?? "general";
        yield return $"doc:{token}";
    }

    private static string Sha256Hex(string text)
    {
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(text));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }
}
