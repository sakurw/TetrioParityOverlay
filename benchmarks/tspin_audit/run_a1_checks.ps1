# The checks of TSpinCompleteCoreA1 against the frozen core: 800 positions at most 4, 300 at most 5, 100 at most 6, then the replay of
# every way of the A1 runs by the truth tool. 8 threads on logical CPUs 16-31, below normal. Outputs in results/m2/tspin-audit.
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
$runs = @(@('states.tsv', 4, 'k4'), @('states-300.tsv', 5, 'k5'), @('states-100.tsv', 6, 'k6'))
foreach ($r in $runs) {
    $env:TSPIN_CORE_BUILD = 'build-core'; & "$PSScriptRoot\run_core.ps1" 8 16 8 check $r[0] "frz-$($r[2]).jsonl" "frz-$($r[2])-plans.jsonl" $r[1]
    $env:TSPIN_CORE_BUILD = 'build-a1';   & "$PSScriptRoot\run_core.ps1" 8 16 8 check $r[0] "a1f-$($r[2]).jsonl" "a1f-$($r[2])-plans.jsonl" $r[1]
}
foreach ($r in $runs) {
    $p = Start-Process (Join-Path $dir 'build\bin\TspinTruth\release\TspinTruth.exe') -ArgumentList @('verify', (Join-Path $dir 'states.tsv'), (Join-Path $dir "a1f-$($r[2])-plans.jsonl"), (Join-Path $dir "a1f-$($r[2])-verify.jsonl")) -NoNewWindow -PassThru
    $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]::new(0xFF0000); $p.WaitForExit()
    "verify $($r[2]) exit $($p.ExitCode)"
}
