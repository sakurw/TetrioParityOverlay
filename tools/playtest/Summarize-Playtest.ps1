<#
.SYNOPSIS
Start-Playtest.ps1 で起動した回を、アプリの記録から条件ごとに集計します。アプリには触りません。
#>
[CmdletBinding()]
param([string]$Runs)
$ErrorActionPreference = 'Stop'
if (-not $Runs) { $Runs = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'benchmarks\results\m2\playtest\runs.jsonl' }
if (-not (Test-Path $Runs)) { throw "まだ記録がありません: $Runs" }
$culture = [System.Globalization.CultureInfo]::InvariantCulture
function Get-Quantile([double[]]$Values, [double]$Q) { if (-not $Values) { return $null }; $s = @($Values | Sort-Object); [math]::Round($s[[math]::Max(0, [math]::Ceiling($Q * $s.Count) - 1)], 0) }

$list = foreach ($line in [System.IO.File]::ReadAllLines($Runs)) { if ($line.Trim()) { $line | ConvertFrom-Json } }
$rows = foreach ($group in ($list | Group-Object condition | Sort-Object Name)) {
    $first = New-Object System.Collections.Generic.List[double]
    $positions = 0; $refined = 0; $tall = 0; $tallSeconds = 0.0; $errors = New-Object System.Collections.Generic.List[string]; $missing = 0
    foreach ($run in $group.Group) {
        if (-not $run.log -or -not (Test-Path $run.log)) { $missing++; continue }
        $asked = @{}; $done = @{}; $better = @{}; $lastTall = $null
        $stream = New-Object System.IO.FileStream $run.log, 'Open', 'Read', 'ReadWrite, Delete'
        $reader = New-Object System.IO.StreamReader $stream, ([System.Text.Encoding]::UTF8)
        try {
            while ($null -ne ($line = $reader.ReadLine())) {
                if ($line -notmatch '^(\S+) \[(\w+)\] \[T\d+\] (.*)$') { continue }
                $stamp, $level, $text = $Matches[1], $Matches[2], $Matches[3]
                if ($level -eq 'ERROR' -or $text -match '^CONTINUATION (failed|refiner off|model unavailable|refiner is still)|^CONTINUATION refiner ended code=(?!0\b)') { $errors.Add($text.Substring(0, [math]::Min(140, $text.Length))) }
                if ($text -notmatch '^CONTINUATION (queued|published) context=(\d+)') { continue }
                $kind, $id = $Matches[1], $Matches[2]
                $at = [DateTimeOffset]::Parse($stamp, $culture)
                if ($kind -eq 'queued') {
                    if ($lastTall) { $tallSeconds += [math]::Min(10, ($at - $lastTall).TotalSeconds); $lastTall = $null }
                    if ($text -notmatch 'state=(Computing|Completed)') { continue }
                    $positions++; $asked[$id] = $at
                    if ($text -match 'lowest=(\d+)' -and [int]$Matches[1] -ge 6) { $tall++; $lastTall = $at }
                }
                elseif ($asked.ContainsKey($id)) {
                    if (-not $done.ContainsKey($id)) { $done[$id] = $true; $first.Add(($at - $asked[$id]).TotalMilliseconds) }
                    if ($text -match '手先' -and -not $better.ContainsKey($id)) { $better[$id] = $true; $refined++ }
                }
            }
        }
        finally { $reader.Dispose() }
    }
    [pscustomobject][ordered]@{
        '条件' = $group.Name; '回数' = $group.Count; '局面' = $positions
        '最初の値 中央値ms' = Get-Quantile $first 0.5; '95%点ms' = Get-Quantile $first 0.95; '最大ms' = Get-Quantile $first 1
        '値が出た局面' = $first.Count; '先読みの答えが出た局面' = $refined
        '最も低い列が6段以上の局面' = $tall; '6段以上の時間(秒)' = [math]::Round($tallSeconds, 1)
        'エラー' = $errors.Count; '記録のない回' = $missing; 'エラーの例' = @($errors | Select-Object -Unique -First 3)
    }
}
$rows | Format-List
$file = Join-Path (Split-Path $Runs) 'summary.json'
[System.IO.File]::WriteAllText($file, (ConvertTo-Json @($rows) -Depth 4))
Write-Host "保存しました: $file"
Write-Host '6段以上の時間は、1 局面を最長 10 秒として数えます。最初の値の時間は、画面の読み取りの時間を含みません。'
