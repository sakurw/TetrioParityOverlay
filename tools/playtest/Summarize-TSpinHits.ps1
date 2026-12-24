<#
.SYNOPSIS
遊んだ手が、T-spin の一覧のどこにあったかを、アプリの記録から集計します。アプリには触りません。
.EXAMPLE
.\tools\playtest\Summarize-TSpinHits.ps1              # Start-Playtest.ps1 で起動した、いちばん新しい回
.\tools\playtest\Summarize-TSpinHits.ps1 -Log <記録ファイル>
#>
[CmdletBinding()]
param([string]$Log, [string]$Runs)
$ErrorActionPreference = 'Stop'
if (-not $Runs) { $Runs = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'benchmarks\results\m2\playtest\runs.jsonl' }
if (-not $Log) {
    if (-not (Test-Path $Runs)) { throw "まだ記録がありません: $Runs" }
    $last = [System.IO.File]::ReadAllLines($Runs) | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.log -and (Test-Path $_.log) } | Select-Object -Last 1
    if (-not $last) { throw '記録ファイルのある回が見つかりません。' }
    $Log = $last.log
}
$n = @{ all = 0; unknown = 0; withList = 0; shown1 = 0; shown23 = 0; row = 0; row10 = 0; mini = 0; other = 0; spin = 0; none = 0 }
$stream = New-Object System.IO.FileStream $Log, 'Open', 'Read', 'ReadWrite, Delete'
$reader = New-Object System.IO.StreamReader $stream, ([System.Text.Encoding]::UTF8)
try {
    while ($null -ne ($line = $reader.ReadLine())) {
        if ($line -notmatch 'TSPIN played as=(\w+) shown=(\d+) rank=(\d+) rows=(\d+) placements=(\d+) lines=(\d+) mini=(\w+) spin=(\w+)') { continue }
        $as, $shown, $rank, $rows, $spin = $Matches[1], [int]$Matches[2], [int]$Matches[3], [int]$Matches[4], ($Matches[8] -eq 'True')
        $n.all++
        if ($as -eq 'Unknown') { $n.unknown++; continue }
        if ($spin) { $n.spin++ }
        if ($rows -eq 0) { $n.none++; continue }
        $n.withList++
        if ($shown -eq 1) { $n.shown1++ } elseif ($shown -gt 1) { $n.shown23++ }
        if ($rank -gt 0) { $n.row++; if ($rank -le 10) { $n.row10++ } } elseif ($as -eq 'Way') { $n.mini++ } else { $n.other++ }
    }
}
finally { $reader.Dispose() }
if ($n.all -eq 0) { Write-Host "この記録には、遊んだ手の行がありません: $Log"; return }
function Get-Share([int]$Part) { if ($n.withList) { '{0}（{1:F1}%）' -f $Part, (100 * $Part / $n.withList) } else { '0' } }
[pscustomobject][ordered]@{
    '置いた手' = $n.all - $n.unknown; '読み取れなかった変化（せり上がりなど）' = $n.unknown; 'mini でない T-spin が一覧になかった局面' = $n.none
    '一覧があった局面' = $n.withList
    '1番目に出した手と同じ' = Get-Share $n.shown1; '2・3番目に出した手と同じ' = Get-Share $n.shown23
    '一覧のどこかにあった' = Get-Share $n.row; 'そのうち上から10件以内' = Get-Share $n.row10
    'mini の手順だけにあった' = Get-Share $n.mini; '一覧になかった' = Get-Share $n.other
    '置いた手がそのまま T-spin' = $n.spin
} | Format-List
Write-Host '割合は、一覧があった局面に対するものです。同じ場所に置いても、一覧を見て置いたとは限りません。'
Write-Host '一覧は、その手を置くまでに見つかっていた分です。遅く見つかる手順は、早く置くほど入りません。'
