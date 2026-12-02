# Build dist\FormGuardAI.zip: just what another Windows computer needs to run the app.
# Excluded on purpose: .venv (not portable), the training datasets (about 1 GB),
# tests/tools scratch, caches and model backups.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root "dist\FormGuardAI"
$zip = Join-Path $root "dist\FormGuardAI.zip"

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
if (Test-Path $zip) { Remove-Item $zip -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

$files = "app.py", "bootstrap.py", "live_monitor.py", "requirements.txt", "setup.cmd", "run.cmd", "run_live_monitor.cmd"
foreach ($f in $files) { Copy-Item (Join-Path $root $f) $stage }

Copy-Item (Join-Path $root "workout_monitor") (Join-Path $stage "workout_monitor") -Recurse
Copy-Item (Join-Path $root "workout_icons") (Join-Path $stage "workout_icons") -Recurse
Copy-Item (Join-Path $root "models") (Join-Path $stage "models") -Recurse

# Trained models only (no backups).
$modelDir = Join-Path $stage "trained_models"
New-Item -ItemType Directory -Force $modelDir | Out-Null
Get-ChildItem (Join-Path $root "trained_models") -File | Copy-Item -Destination $modelDir

Get-ChildItem $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
New-Item -ItemType Directory -Force (Join-Path $stage "sessions") | Out-Null

Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal
"{0}  ({1:N0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
