# The whole ground-truth run, detached: pwsh launch.ps1 run_all.log - pwsh.exe -NoProfile -File <this file>
# Every step continues where it stopped (finished states are read back from the .tsv files), so the same command resumes it.
# Uses 7 threads (step A was run with 8) and at most 7 x 1 GB of tables (the 10-minute step: 7 x 2 GB). GPU: none.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../results/m2/exact-fullboard')
$env:ORDER_NET = 'order2.f32'
$exe = './bin/solver.exe'
function Step($name, $block) { "$(Get-Date -Format s) start $name"; & $block; "$(Get-Date -Format s) done $name exit $LASTEXITCODE" }
Step 'A: population, 60 s per layer, P_1..P_3' { & $exe solve A-population.bin A.tsv 7 1024 60 3 0 600 }
Step 'B: little room, 30 s per layer, P_1..P_5' { & $exe solve B-tall.bin B.tsv 7 1024 30 5 0 800 }
Step 'A: 10 minutes per layer' { & $exe solve A-population.bin A-long.tsv 7 2048 600 4 0 40 }
Step 'play A: lower bounds of P_4, P_5' { & $exe play A-population.bin A-play.tsv 32 7 1024 20000 64 2 0 400 }
Step 'play B' { & $exe play B-tall.bin B-play.tsv 32 7 1024 20000 64 2 0 500 }
Step 'B: rest' { & $exe solve B-tall.bin B.tsv 7 1024 30 5 }
'finished'
