# Clean times of the frozen a1-2 (build-a12): 4 threads on 4 P-cores (logical CPUs 0, 2, 4, 6) against 8 threads on 8 E-cores (16-23),
# below normal; most 5 on 300 positions twice in turn, most 6 on 100 once, then the cancel timing. Stops when TETR.IO is running.
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
$env:TSPIN_CORE_BUILD = 'build-a12'
# the game's own client (not this project's programs, whose names begin with TetrioParity); a game in a browser tab is not seen
function Game { @(Get-Process | Where-Object { $_.ProcessName -in 'TETR.IO', 'tetrio', 'tetrio-desktop' }).Count -gt 0 }
function One($name, $threads, $mask, $rest) {
    if (Game) { "TETR.IO is running: stopped before $name"; exit 1 }
    $env:TSPIN_CORE_MASK = "$mask"
    & "$PSScriptRoot\run_core.ps1" $threads 0 0 @rest
}
"load before: " + ((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples 1).CounterSamples[0].CookedValue).ToString('F1') + " % CPU"
foreach ($round in 1, 2) {
    One "p4-k5-$round" 4 85 @('check', 'states-300.tsv', "clean-p4-k5-$round.jsonl", 'x.jsonl', 5)
    One "e8-k5-$round" 8 0xFF0000 @('check', 'states-300.tsv', "clean-e8-k5-$round.jsonl", 'x.jsonl', 5)
}
One 'p4-k6' 4 85 @('check', 'states-100.tsv', 'clean-p4-k6.jsonl', 'x.jsonl', 6)
One 'e8-k6' 8 0xFF0000 @('check', 'states-100.tsv', 'clean-e8-k6.jsonl', 'x.jsonl', 6)
foreach ($after in 5, 40, 300) {
    One "cancel-p4-$after" 4 85 @('cancel', 'states-300.tsv', "clean-cancel-p4-$after.jsonl", 'x.jsonl', 5, $after, 'warm')
    One "cancel-e8-$after" 8 0xFF0000 @('cancel', 'states-300.tsv', "clean-cancel-e8-$after.jsonl", 'x.jsonl', 5, $after, 'warm')
}
"load after: " + ((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples 1).CounterSamples[0].CookedValue).ToString('F1') + " % CPU"
"clean runs done"
