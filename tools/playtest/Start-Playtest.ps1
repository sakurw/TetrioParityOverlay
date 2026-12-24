<#
.SYNOPSIS
実機テスト用にアプリを起動します。B = 最初の値だけ、C = 先読みを CPU で、D = 先読みを GPU で。
.EXAMPLE
.\tools\playtest\Start-Playtest.ps1 -Condition B
.\tools\playtest\Start-Playtest.ps1 -Condition D -WhatIf    # 起動せずに設定だけを見る
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][ValidateSet('B', 'C', 'D')][string]$Condition,
    [string]$Python = (Join-Path $env:USERPROFILE '.venvs\tetrio-ml\Scripts\python.exe')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$exe = Join-Path $root 'src\TetrioParity.Desktop\bin\Release\net9.0-windows\TetrioParityOverlay.exe'
$out = Join-Path $root 'benchmarks\results\m2\playtest'
if (-not (Test-Path $exe)) { throw "アプリがありません: $exe" }
if ($Condition -eq 'D' -and -not (Test-Path $Python)) { throw "Python がありません。-Python で指定してください: $Python" }
if (Get-Process TetrioParityOverlay -ErrorAction SilentlyContinue) { throw 'アプリがもう動いています。終了してから、もう一度実行してください。' }

$set = @{ TETRIO_D1_CONTINUATION = '1' }
if ($Condition -eq 'C') { $set.TETRIO_D1_REFINER = 'cpu' }
if ($Condition -eq 'D') { $set.TETRIO_D1_REFINER = 'gpu'; $set.TETRIO_D1_REFINER_PYTHON = $Python }
$set.GetEnumerator() | Sort-Object Name | ForEach-Object { Write-Host ("  {0} = {1}" -f $_.Name, $_.Value) }
if (-not $PSCmdlet.ShouldProcess($exe, "条件 $Condition で起動")) { return }

# 設定は、起動するアプリだけに渡します。この窓や PC の設定は変わりません。
$info = New-Object System.Diagnostics.ProcessStartInfo $exe
$info.UseShellExecute = $false
$info.WorkingDirectory = Split-Path $exe
foreach ($name in @($info.EnvironmentVariables.Keys)) { if ($name -like 'TETRIO_D1_*') { $info.EnvironmentVariables.Remove($name) } }
foreach ($e in $set.GetEnumerator()) { $info.EnvironmentVariables[$e.Name] = $e.Value }
$started = Get-Date
$app = [System.Diagnostics.Process]::Start($info)
$log = $null
for ($i = 0; $i -lt 50 -and -not $log; $i++) {
    Start-Sleep -Milliseconds 200
    $log = Get-ChildItem (Join-Path $env:LOCALAPPDATA "TetrioParityOverlay\logs\session-*-p$($app.Id).log") -ErrorAction SilentlyContinue | Select-Object -First 1
}
New-Item -ItemType Directory -Force $out | Out-Null
$run = [ordered]@{ condition = $Condition; start = $started.ToString('o'); processId = $app.Id; log = $(if ($log) { $log.FullName } else { $null }) }
[System.IO.File]::AppendAllText((Join-Path $out 'runs.jsonl'), (($run | ConvertTo-Json -Compress) + "`n"))
if ($log) { Write-Host "条件 $Condition で起動しました。記録: $($log.FullName)" } else { Write-Warning 'アプリの記録ファイルが見つかりません。この回は集計できません。' }
