<#
.SYNOPSIS
    Launch the StudentMind AI single-page ML application on http://127.0.0.1:8000
#>

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $Py = $VenvPython
} else {
    $Py = "python"
}

Write-Host "Starting StudentMind AI at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Write-Host "API docs available at http://127.0.0.1:8000/docs" -ForegroundColor DarkGray
& $Py -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
