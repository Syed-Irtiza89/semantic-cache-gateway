using Gateway.Services;
using Microsoft.AspNetCore.Http;

namespace Gateway.Tests;

public class SemanticKeyTests
{
    [Fact]
    public void Normalize_collapses_punctuation_and_case()
    {
        var a = SemanticCacheOrchestrator.NormalizeSemanticKey("How do I reset my password?");
        var b = SemanticCacheOrchestrator.NormalizeSemanticKey("how do i reset my password!");
        Assert.Equal(a, b);
    }
}

public class TenantHeaderTests
{
    [Fact]
    public void Parses_acl_header()
    {
        var accessor = new Gateway.Auth.TenantContextAccessor();
        var ctx = new DefaultHttpContext();
        ctx.Request.Headers["X-Tenant-Id"] = "acme";
        ctx.Request.Headers["X-Acl-Ids"] = "3,1,2,2";
        var tenant = accessor.Resolve(ctx);
        Assert.Equal("acme", tenant.TenantId);
        Assert.Equal(new ulong[] { 1, 2, 3 }, tenant.AclIds.ToArray());
    }
}
