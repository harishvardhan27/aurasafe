# Run all AuraSafe services natively on Windows, each in its own window.
#   .\run.ps1            demo mode: no API key, region dropdown enabled
#   .\run.ps1 -Prod      require API keys from .env (API_KEYS=...)
param([switch]$Prod)

$Root = $PSScriptRoot
Set-Location $Root
$Python = if (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }
$PsExe = if (Get-Command pwsh -ErrorAction SilentlyContinue) { "pwsh" } else { "powershell" }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not found on PATH: video scanning will fail. Install with: winget install Gyan.FFmpeg"
}
if (-not (Test-Path "$Root\models\nsfw_classifier.pth") -and -not (Test-Path "$Root\models\nsfw_resnet.pth")) {
    Write-Warning "No image model in models\. Train one: python -m ai_pipelines.cnn_training"
}

$Common = @"
`$env:IMAGE_SERVICE_URL='http://127.0.0.1:8001';
`$env:VIDEO_SERVICE_URL='http://127.0.0.1:8002';
`$env:TEXT_SERVICE_URL='http://127.0.0.1:8003';
`$env:MODEL_DIR='$Root\models';
`$env:LOG_FORMAT='text';
Set-Location '$Root';
"@
$GatewayEnv = if ($Prod) { "`$env:AURASAFE_ENV='prod';" } else { "`$env:AURASAFE_ENV='dev'; `$env:ALLOW_REGION_OVERRIDE='true';" }
if ($Prod -and (Test-Path "$Root\.env")) {
    $keys = (Get-Content "$Root\.env" | Where-Object { $_ -match '^API_KEYS=' }) -replace '^API_KEYS=', ''
    $GatewayEnv += " `$env:API_KEYS='$keys';"
}

function Start-AuraService([string]$Name, [string]$Module, [int]$Port, [string]$Extra = "") {
    Write-Host "Starting $Name on port $Port..."
    $cmd = "$Common $Extra `$host.UI.RawUI.WindowTitle='AuraSafe $Name'; & '$Python' -m uvicorn ${Module}:app --host 127.0.0.1 --port $Port"
    Start-Process $PsExe -ArgumentList "-NoExit", "-Command", $cmd
}

Start-AuraService "image-service" "image_service.main" 8001
Start-AuraService "text-service" "text_service.main" 8003
Start-AuraService "video-service" "video_service.main" 8002
Start-Sleep -Seconds 2
Start-AuraService "gateway" "gateway_service.main" 8000 $GatewayEnv

Write-Host "Open http://localhost:8000 (API docs: http://localhost:8000/docs)" -ForegroundColor Green
