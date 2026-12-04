# Build the renderer and launch Electron, which owns backend readiness and shutdown.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    npm.cmd --prefix frontend start
    if ($LASTEXITCODE -ne 0) { throw 'Electron exited with an error.' }
} finally {
    Pop-Location
}
