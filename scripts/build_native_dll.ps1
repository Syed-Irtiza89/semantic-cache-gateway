# Build HnswEngine.dll and copy beside the gateway output.
$ErrorActionPreference = "Stop"
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$root = Split-Path $PSScriptRoot -Parent
$engine = Join-Path $root "engine"
$script = @"
call "$vcvars" >nul
cd /d "$engine"
set PATH=%USERPROFILE%\.cargo\bin;$root\tools\protoc\bin;%PATH%
set PROTOC=$root\tools\protoc\bin\protoc.exe
cargo build --release
"@
$bat = Join-Path $env:TEMP "build_hnsw_dll.bat"
Set-Content $bat $script -Encoding ASCII
cmd /c $bat
$dll = Join-Path $engine "target\release\HnswEngine.dll"
if (-not (Test-Path $dll)) { throw "HnswEngine.dll not produced" }
$dest = Join-Path $root "gateway\bin\Debug\net10.0"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item $dll $dest -Force
Copy-Item $dll (Join-Path $root "gateway") -Force
Write-Host "Installed $dll"
