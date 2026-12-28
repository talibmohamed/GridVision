param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$experimentRoot = Join-Path $projectRoot 'results/image-classifiers/baseline-v1'
if (-not (Test-Path -LiteralPath (Join-Path $experimentRoot 'preflight.json'))) {
    throw 'Run python -m gridvision images smoke first.'
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$progressLog = Join-Path $experimentRoot "progress-$stamp.log"
$outputLog = Join-Path $experimentRoot "output-$stamp.log"
$arguments = '-u -m gridvision images train --config configs/images.yaml'
if ($Resume) { $arguments += ' --resume' }
$process = Start-Process -FilePath (Join-Path $projectRoot '.venv/Scripts/python.exe') `
    -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden `
    -RedirectStandardError $progressLog -RedirectStandardOutput $outputLog -PassThru
$record = @{
    pid = $process.Id
    started = (Get-Date).ToUniversalTime().ToString('o')
    progress_log = $progressLog
    output_log = $outputLog
    arguments = $arguments
}
$record | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $experimentRoot "launch-$stamp.json")
$record | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $experimentRoot 'latest-launch.json')
Write-Output "PID $($process.Id)"
Write-Output "Get-Content -LiteralPath '$progressLog' -Tail 30 -Wait"
