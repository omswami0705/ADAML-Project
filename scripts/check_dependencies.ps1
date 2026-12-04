# Check the existing Windows environment and distinguish required and optional services.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$desktopPython = if ($env:ADAML_PYTHON) { $env:ADAML_PYTHON } else { Join-Path $root '.venv/Scripts/pythonw.exe' }
if (!(Test-Path $python)) { throw 'Run scripts/setup.ps1 to create the Python environment.' }
if (!(Get-Command $desktopPython -ErrorAction SilentlyContinue)) { throw 'The configured desktop Python executable is missing.' }
if (!(Get-Command node -ErrorAction SilentlyContinue) -or !(Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    throw 'Install Node.js 22.12 or later with npm.'
}
& $python -c 'import fastapi, langgraph, sklearn, shap'
if ($LASTEXITCODE -ne 0) { throw 'Backend dependencies are missing. Run scripts/setup.ps1.' }
if (!(Test-Path (Join-Path $root 'frontend/node_modules/.bin/electron.cmd'))) { throw 'Desktop dependencies are missing. Run scripts/setup.ps1.' }
Write-Output 'Required desktop and backend dependencies were found.'
if (!(Get-Command ollama -ErrorAction SilentlyContinue)) { Write-Warning 'Optional Ollama CLI is unavailable.' }
else {
    $installed = & ollama list 2>$null
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Optional Ollama server is unavailable.' }
    else {
        foreach ($model in @('qwen3:1.7b','qwen2.5-coder:3b','nomic-embed-text:latest')) {
            if (!($installed | Select-String -SimpleMatch $model)) { Write-Warning "Optional model missing: $model" }
        }
    }
}
Push-Location $root
try {
    & $python -c 'from backend.app.core.config import Settings; from backend.app.dspm.model_registry import versions; print("Local DSPM versions:", len(versions(Settings().workspace_path / "dspm")))'
} finally { Pop-Location }
