# Builds and starts the desktop and its loopback backend, then cleans up the backend.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$backend = $null
$previousPort = $env:ADAML_PORT
try {
    $python = Join-Path $root '.venv\Scripts\python.exe'
    $env:ADAML_PORT = & $python -c 'from backend.app.core.config import Settings; print(Settings().port)'
    if ($LASTEXITCODE -ne 0) { throw 'Unable to load backend settings.' }
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }

    $backend = Start-Process -FilePath $python -ArgumentList '-m', 'backend.app.main' -WorkingDirectory $root -WindowStyle Hidden -PassThru
    $ready = $false
    for ($attempt = 0; $attempt -lt 50; $attempt++) {
        if ($backend.HasExited) { throw 'Backend exited during startup.' }
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$env:ADAML_PORT/health" -TimeoutSec 1
            if ($health.service -eq 'adaml' -and $health.status -eq 'ok') {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 200
        }
    }
    if (-not $ready) { throw 'Backend health check timed out.' }
    npm.cmd --prefix frontend start
    if ($LASTEXITCODE -ne 0) { throw 'Electron exited with an error.' }
} finally {
    if ($backend -and -not $backend.HasExited) { taskkill.exe /PID $backend.Id /T /F | Out-Null }
    $env:ADAML_PORT = $previousPort
    Pop-Location
}
