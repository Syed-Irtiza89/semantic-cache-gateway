namespace SemanticCache.Contracts;

/// <summary>Resolved identity for a request (tenant + RLS row capabilities).</summary>
public sealed record TenantContext(
    string TenantId,
    IReadOnlyList<ulong> AclIds,
    string? UserId = null);

public sealed class QueryRequest
{
    public string Query { get; set; } = "";
    public string? SemanticKey { get; set; }
    public float SimilarityThreshold { get; set; } = 0.82f;
    public uint TopK { get; set; } = 8;
    /// <summary>Optional override; normally taken from auth headers.</summary>
    public string? TenantId { get; set; }
    public List<ulong>? AclIds { get; set; }
}

public sealed class QueryResponse
{
    public bool CacheHit { get; set; }
    public string Completion { get; set; } = "";
    public float Similarity { get; set; }
    public string? EntryId { get; set; }
    public long EngineLatencyNs { get; set; }
    public string? MissReason { get; set; }
}

public sealed class InvalidateEvent
{
    public string TenantId { get; set; } = "";
    public List<string> DependencyIds { get; set; } = new();
    public ulong NewGeneration { get; set; }
    public bool FlushTenant { get; set; }
}

public sealed class DocumentChangeEvent
{
    public string TenantId { get; set; } = "";
    public string DocumentId { get; set; } = "";
    public ulong Generation { get; set; }
}
