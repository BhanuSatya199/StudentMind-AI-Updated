<#
.SYNOPSIS
    Automated Windows PowerShell setup script for StudentMind AI.
    Checks prerequisites, creates virtual environment, installs dependencies,
    downloads & verifies official OULAD, runs preprocessing, trains 4 ML models,
    generates evaluation reports/figures, builds the single-page React UI (if Node.js
    is installed), and verifies FastAPI model loading.
#>

[CmdletBinding()]
param(
    [switch]$ForceDownload,
    [switch]$SkipFrontendBuild
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Write-Step([string]$msg) {
    Write-Host ""
    Write-Host "==> $msg" -ForegroundColor Cyan
}

function Fail-Setup([string]$msg) {
    Write-Host ""
    Write-Host "[SETUP FAILED] $msg" -ForegroundColor Red
    exit 1
}

Write-Host "=================================================================" -ForegroundColor DarkCyan
Write-Host "  StudentMind AI — Automated Environment & ML Setup (Windows)    " -ForegroundColor White
Write-Host "=================================================================" -ForegroundColor DarkCyan

# 1. Check Python
Write-Step "1/11 Checking Python installation..."
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    Fail-Setup "Python was not found on PATH. Install Python 3.10+ from https://www.python.org/downloads/ and check 'Add Python to PATH'."
}
$pyVersion = & python --version 2>&1
Write-Host "    Found: $pyVersion"

# 2. Check Node.js (optional for prebuilt dist; required only to rebuild UI)
Write-Step "2/11 Checking Node.js / npm..."
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
$npmCmd = Get-Command npm -ErrorAction SilentlyContinue
if ($nodeCmd -and $npmCmd) {
    Write-Host "    Found: Node $(& node --version) / npm $(& npm --version)"
} else {
    Write-Host "    Node.js not found. Prebuilt frontend (app/frontend/dist) will be used if present." -ForegroundColor Yellow
}

# 3. Create virtual environment (safe rerun)
Write-Step "3/11 Setting up Python virtual environment (.venv)..."
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail-Setup "Failed to create virtual environment at .venv" }
    Write-Host "    Created .venv"
} else {
    Write-Host "    Reusing existing .venv"
}

# 4. Install Python dependencies
Write-Step "4/11 Installing Python dependencies from requirements.txt..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail-Setup "Failed to upgrade pip." }
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail-Setup "Failed to install Python dependencies." }

# 5. Download official OULAD dataset
Write-Step "5/11 Downloading official OULAD dataset..."
if ($ForceDownload) {
    & $VenvPython -m ml.data_collection.download_oulad --force
} else {
    & $VenvPython -m ml.data_collection.download_oulad
}
if ($LASTEXITCODE -ne 0) { Fail-Setup "OULAD dataset download failed. Check network access or place anonymisedData.zip in data/raw." }

# 6. Verify downloaded files
Write-Step "6/11 Verifying OULAD raw CSV files..."
$verifyScript = @"
from ml.data_collection.download_oulad import verify_raw_files
import sys
res = verify_raw_files()
if not res['all_present']:
    print('Missing files:', res['missing'])
    sys.exit(1)
print('All 7 OULAD CSV files verified.')
"@
& $VenvPython -c $verifyScript
if ($LASTEXITCODE -ne 0) { Fail-Setup "OULAD file verification failed." }

# 7. Inspect & preprocess dataset
Write-Step "7/11 Running dataset inspection and preprocessing..."
& $VenvPython -m ml.preprocessing.inspect_data
if ($LASTEXITCODE -ne 0) { Fail-Setup "Dataset inspection failed." }
& $VenvPython -m ml.preprocessing.preprocess
if ($LASTEXITCODE -ne 0) { Fail-Setup "Data preprocessing failed." }

# 8. Train models & generate evaluation reports/figures
Write-Step "8/11 Training Logistic Regression, Decision Tree, Random Forest, and XGBoost..."
& $VenvPython -m ml.training.train_models
if ($LASTEXITCODE -ne 0) { Fail-Setup "Model training and evaluation failed." }

# 9. Verify saved model artifacts
Write-Step "9/11 Verifying saved model artifacts and metadata..."
if (-not (Test-Path "ml/saved_models/best_model.joblib") -or -not (Test-Path "ml/saved_models/model_metadata.json")) {
    Fail-Setup "Expected model artifacts missing under ml/saved_models/."
}
Write-Host "    Saved model artifacts verified."

# 10. Build single-page React frontend (optional if dist already exists)
Write-Step "10/11 Preparing single-page React frontend..."
$distIndex = Join-Path $ProjectRoot "app\frontend\dist\index.html"
if (-not $SkipFrontendBuild -and $nodeCmd -and $npmCmd) {
    Push-Location (Join-Path $ProjectRoot "app\frontend")
    try {
        & npm install
        if ($LASTEXITCODE -ne 0) { Fail-Setup "npm install failed in app/frontend." }
        & npm run build
        if ($LASTEXITCODE -ne 0) { Fail-Setup "npm run build failed in app/frontend." }
    } finally {
        Pop-Location
    }
    Write-Host "    Frontend built successfully."
} elseif (Test-Path $distIndex) {
    Write-Host "    Using existing built frontend at app/frontend/dist/index.html"
} else {
    Write-Host "    WARNING: Frontend dist not found and Node.js is unavailable. API will still work at /docs." -ForegroundColor Yellow
}

# 11. Verify FastAPI app & model loading
Write-Step "11/11 Verifying FastAPI model loading via /health..."
$healthCheckScript = @"
from fastapi.testclient import TestClient
from app.api.main import app
import sys
client = TestClient(app)
r = client.get('/health')
data = r.json()
print('Health response:', data)
if r.status_code != 200 or not data.get('model_loaded'):
    sys.exit(1)
"@
& $VenvPython -c $healthCheckScript
if ($LASTEXITCODE -ne 0) { Fail-Setup "FastAPI model loading verification failed." }

Write-Host ""
Write-Host "=================================================================" -ForegroundColor Green
Write-Host "  SETUP COMPLETE — StudentMind AI is ready to run!               " -ForegroundColor Green
Write-Host "  Start the app with:  .\run_app.ps1                             " -ForegroundColor White
Write-Host "  Then open:           http://127.0.0.1:8000                     " -ForegroundColor White
Write-Host "=================================================================" -ForegroundColor Green
