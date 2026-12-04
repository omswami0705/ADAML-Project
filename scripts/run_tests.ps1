# Run backend, frontend and production-build checks in order from the project root.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & ./.venv/Scripts/python.exe -m pytest backend/tests -q
    if ($LASTEXITCODE -ne 0) { throw 'Backend test suite failed.' }
    foreach ($task in @('test', 'typecheck', 'build')) {
        npm.cmd --prefix frontend run $task
        if ($LASTEXITCODE -ne 0) { throw "Frontend check failed: $task" }
    }
} finally { Pop-Location }
