# Build a standalone Windows app (no Python needed on the target computer).
#   powershell -ExecutionPolicy Bypass -File tools\build_exe.ps1
# Output: dist\exe\FormGuardAI\FormGuardAI.exe  and  dist\FormGuardAI-Windows.zip
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Find-Python {
    $ErrorActionPreference = "Continue"  # "py -3.x" prints to stderr when that version is missing
    foreach ($v in "3.12", "3.11", "3.13") {
        & py "-$v" --version *> $null
        if ($LASTEXITCODE -eq 0) { return @("py", "-$v") }
    }
    throw "Python 3.11+ was not found (install it from python.org)."
}

# 1. Clean build environment with the pinned runtime libraries + PyInstaller.
$venv = Join-Path $root ".build_venv"
$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    $found = Find-Python
    & $found[0] $found[1..($found.Length - 1)] -m venv $venv
}
& $python -m pip install --quiet --upgrade pip
& $python -m pip install --quiet -r (Join-Path $root "requirements.txt") pyinstaller
if ($LASTEXITCODE -ne 0) { throw "Installing build dependencies failed." }

# 2. Stage only what the app needs at runtime (no backups, no datasets).
$stage = Join-Path $root "build\stage"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force "$stage\trained_models" | Out-Null
Copy-Item (Join-Path $root "models") "$stage\models" -Recurse
Copy-Item (Join-Path $root "workout_icons") "$stage\workout_icons" -Recurse
Get-ChildItem (Join-Path $root "trained_models") -File | Copy-Item -Destination "$stage\trained_models"

# 3. Application icon.
$icon = Join-Path $stage "formguard.ico"
& $python -c "from PIL import Image; im = Image.open(r'$root\workout_icons\squat.png').convert('RGBA'); im.save(r'$icon', sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])"

# 4. Freeze.
& $python -m PyInstaller --noconfirm --clean --windowed --onedir `
    --name FormGuardAI `
    --distpath (Join-Path $root "dist\exe") `
    --workpath (Join-Path $root "build\pyinstaller") `
    --specpath (Join-Path $root "build") `
    --icon $icon `
    --paths $root `
    --add-data "$stage\models;models" `
    --add-data "$stage\trained_models;trained_models" `
    --add-data "$stage\workout_icons;workout_icons" `
    --collect-all mediapipe `
    --collect-submodules sklearn `
    --exclude-module pandas `
    --exclude-module pytest `
    (Join-Path $root "live_monitor.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }

# 5. Prove the frozen app works: load the window, all six models and the pose model.
$exe = Join-Path $root "dist\exe\FormGuardAI\FormGuardAI.exe"
$report = Join-Path $root "build\selftest.txt"
if (Test-Path $report) { Remove-Item $report -Force }
$process = Start-Process -FilePath $exe -ArgumentList "--selftest", "`"$report`"" -Wait -PassThru
Get-Content $report
if ($process.ExitCode -ne 0) { throw "The packaged app failed its self-test." }

# 6. Zip for distribution.
$zip = Join-Path $root "dist\FormGuardAI-Windows.zip"
for ($attempt = 1; $attempt -le 6; $attempt++) {
    # A freshly built .exe can be briefly locked by antivirus scanning; wait and retry.
    if (Test-Path $zip) { Remove-Item $zip -Force }
    try {
        Compress-Archive -Path (Join-Path $root "dist\exe\FormGuardAI") -DestinationPath $zip -CompressionLevel Optimal -ErrorAction Stop
        break
    } catch {
        if ($attempt -eq 6) { throw }
        Start-Sleep -Seconds 15
    }
}
"{0}  ({1:N0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
