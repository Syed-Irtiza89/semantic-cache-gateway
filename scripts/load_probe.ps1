param(
  [string]$Url = "http://127.0.0.1:5176",
  [int]$Requests = 200,
  [int]$Parallel = 16,
  [string]$Tenant = "bench",
  [string]$Acl = "1,2"
)

$ErrorActionPreference = "Stop"
$body = '{"query":"How do I reset my password?"}'
$headers = @{ "X-Tenant-Id" = $Tenant; "X-Acl-Ids" = $Acl; "Content-Type" = "application/json" }
Invoke-RestMethod -Method POST -Uri "$Url/v1/query" -Headers $headers -Body $body | Out-Null

$hitCount = 0
$missCount = 0
$errors = 0
$latencies = [System.Collections.Generic.List[double]]::new()
$lockObj = [object]::new()

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$tasks = 1..$Requests | ForEach-Object {
  Start-Job -ScriptBlock {
    param($Url, $Headers, $Body)
    $t0 = [System.Diagnostics.Stopwatch]::StartNew()
    try {
      $r = Invoke-RestMethod -Method POST -Uri "$Url/v1/query" -Headers $Headers -Body $Body
      return @{ Ok = $true; Hit = [bool]$r.cacheHit; Ms = $t0.Elapsed.TotalMilliseconds }
    } catch {
      return @{ Ok = $false; Hit = $false; Ms = $t0.Elapsed.TotalMilliseconds }
    }
  } -ArgumentList $Url, $headers, $body
}
# Throttle manually in batches
# Rebuild with runspaces for parallel without too many jobs
Get-Job | Remove-Job -Force -ErrorAction SilentlyContinue

$pool = [runspacefactory]::CreateRunspacePool(1, $Parallel)
$pool.Open()
$runners = @()
1..$Requests | ForEach-Object {
  $ps = [powershell]::Create().AddScript({
    param($Url, $Tenant, $Acl, $Body)
    $h = @{ "X-Tenant-Id" = $Tenant; "X-Acl-Ids" = $Acl; "Content-Type" = "application/json" }
    $t0 = [System.Diagnostics.Stopwatch]::StartNew()
    try {
      $r = Invoke-RestMethod -Method POST -Uri "$Url/v1/query" -Headers $h -Body $Body
      [pscustomobject]@{ Ok = $true; Hit = [bool]$r.cacheHit; Ms = $t0.Elapsed.TotalMilliseconds }
    } catch {
      [pscustomobject]@{ Ok = $false; Hit = $false; Ms = $t0.Elapsed.TotalMilliseconds }
    }
  }).AddArgument($Url).AddArgument($Tenant).AddArgument($Acl).AddArgument($body)
  $ps.RunspacePool = $pool
  $runners += [pscustomobject]@{ Ps = $ps; Handle = $ps.BeginInvoke() }
}
foreach ($r in $runners) {
  $result = $r.Ps.EndInvoke($r.Handle)
  $r.Ps.Dispose()
  if (-not $result.Ok) { $errors++ }
  elseif ($result.Hit) { $hitCount++ }
  else { $missCount++ }
  $latencies.Add([double]$result.Ms) | Out-Null
}
$pool.Close()
$sw.Stop()

$arr = $latencies | Sort-Object
$p50 = $arr[[math]::Floor($arr.Count * 0.5)]
$p99 = $arr[[math]::Min($arr.Count - 1, [math]::Floor($arr.Count * 0.99))]
$rps = [math]::Round($Requests / $sw.Elapsed.TotalSeconds, 1)
Write-Host "requests=$Requests rps=$rps p50_ms=$([math]::Round($p50,2)) p99_ms=$([math]::Round($p99,2)) hits=$hitCount misses=$missCount errors=$errors"
