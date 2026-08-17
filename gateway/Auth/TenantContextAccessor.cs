using System.Security.Claims;
using SemanticCache.Contracts;

namespace Gateway.Auth;

/// <summary>
/// Resolves tenant + RLS ACL from headers / claims.
/// Headers: X-Tenant-Id, X-Acl-Ids (comma-separated ulong row ids), X-User-Id.
/// </summary>
public interface ITenantContextAccessor
{
    TenantContext Resolve(HttpContext http, QueryRequest? body = null);
}

public sealed class TenantContextAccessor : ITenantContextAccessor
{
    public TenantContext Resolve(HttpContext http, QueryRequest? body = null)
    {
        var tenant = http.Request.Headers["X-Tenant-Id"].FirstOrDefault()
                     ?? body?.TenantId
                     ?? http.User.FindFirstValue("tenant_id")
                     ?? "default";

        var aclHeader = http.Request.Headers["X-Acl-Ids"].FirstOrDefault();
        var acl = new List<ulong>();
        if (!string.IsNullOrWhiteSpace(aclHeader))
        {
            foreach (var part in aclHeader.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (ulong.TryParse(part, out var id))
                    acl.Add(id);
            }
        }
        else if (body?.AclIds is { Count: > 0 })
        {
            acl.AddRange(body.AclIds);
        }
        else
        {
            foreach (var claim in http.User.FindAll("acl_id"))
            {
                if (ulong.TryParse(claim.Value, out var id))
                    acl.Add(id);
            }
        }

        acl.Sort();
        // Distinct after sort
        for (var i = acl.Count - 1; i > 0; i--)
        {
            if (acl[i] == acl[i - 1])
                acl.RemoveAt(i);
        }
        var userId = http.Request.Headers["X-User-Id"].FirstOrDefault()
                     ?? http.User.FindFirstValue(ClaimTypes.NameIdentifier);

        return new TenantContext(tenant, acl, userId);
    }
}
