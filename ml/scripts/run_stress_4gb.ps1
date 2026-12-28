param(
    [string]$PackageName = "com.alerta.peatonal",
    [string]$OutDir = "ml\reports"
)

$ErrorActionPreference = "Stop"
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
if (-not (Test-Path $adb)) {
    throw "No se encontro adb.exe en $adb"
}

Write-Host "=== 1. Dispositivos ADB conectados ==="
& $adb devices

Write-Host "=== 2. Meminfo inicial ==="
& $adb shell dumpsys meminfo $PackageName | Select-String -Pattern "TOTAL PSS|TOTAL:"

Write-Host "=== 3. Inyectando TRIM_MEMORY_RUNNING_CRITICAL (prueba LMKD) ==="
& $adb shell am send-trim-memory $PackageName RUNNING_CRITICAL
Start-Sleep -Seconds 3

Write-Host "=== 4. Meminfo tras trim-memory ==="
& $adb shell dumpsys meminfo $PackageName | Select-String -Pattern "TOTAL PSS|TOTAL:"

Write-Host "=== 5. Extrayendo telemetry_session.csv y analizando ==="
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$csvLocal = Join-Path $OutDir "telemetry_session.csv"
& $adb pull "/sdcard/Android/data/$PackageName/files/telemetry/telemetry_session.csv" $csvLocal
python ml\scripts\analyze_telemetry.py $csvLocal --out-dir $OutDir
