# The checks of the frozen A1 files once more: A1 on the three sets (the frozen core's outputs frz-* are kept), replay, SameUnits.
# 12 threads on logical CPUs 0-11, below normal.
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
$env:TSPIN_CORE_MASK = '4095'; $env:TSPIN_CORE_BUILD = 'build-a1'
$runs = @(@('states.tsv', 4, 'k4'), @('states-300.tsv', 5, 'k5'), @('states-100.tsv', 6, 'k6'))
foreach ($r in $runs) { & "$PSScriptRoot\run_core.ps1" 12 0 0 check $r[0] "a1z-$($r[2]).jsonl" "a1z-$($r[2])-plans.jsonl" $r[1] }
foreach ($r in $runs) {
    $p = Start-Process (Join-Path $dir 'build\bin\TspinTruth\release\TspinTruth.exe') -ArgumentList @('verify', (Join-Path $dir 'states.tsv'), (Join-Path $dir "a1z-$($r[2])-plans.jsonl"), (Join-Path $dir "a1z-$($r[2])-verify.jsonl")) -NoNewWindow -PassThru
    $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]::new(4095); $p.WaitForExit()
    "verify $($r[2]) done"
}
foreach ($a in @(@(3, 3), @(7, 3), @(61, 4))) { & "$PSScriptRoot\run_same_units.ps1" 12 4095 $a[0] $a[1] "a1z-core-$($a[0])-$($a[1]).log" }
"all done"
