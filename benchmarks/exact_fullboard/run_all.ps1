# The whole ground-truth run, detached: pwsh launch.ps1 run_all.log - pwsh.exe -NoProfile -File <this file>
# Every step continues where it stopped (finished states are read back from the .tsv files), so the same command resumes it.
# 7 CPU threads, at most 7 x 1 GB of tables (the 10-minute step: 7 x 2 GB). GPU: none.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../results/m2/exact-fullboard')
$env:ORDER_NET = 'order2.f32'
$exe = './bin/solver.exe'
function Step($name, $block) { "$(Get-Date -Format s) start $name"; & $block; "$(Get-Date -Format s) done $name exit $LASTEXITCODE" }
function Check($bin, $tsv, $tag, $per) {
  if (Test-Path "$tag.json") { "$tag already done"; return }
  python "$PSScriptRoot/self_check.py" jobs $bin $tsv "$tag.jobs" $per
  & $exe check $bin "$tag.jobs" "$tag.tsv" 16 7 1024 60
  python "$PSScriptRoot/self_check.py" judge $bin "$tag.tsv" "$tag.json"
}
Step 'B: little room, 30 s per layer, P_1..P_5' { & $exe solve B-tall.bin B.tsv 7 1024 30 5 0 800 }
Step 'A: population, 60 s per layer, P_1..P_3' { & $exe solve A-population.bin A.tsv 7 1024 60 3 0 600 }
Step 'self-check A' { Check A-population.bin A.tsv check-A 12 }
Step 'self-check B' { Check B-tall.bin B.tsv check-B 12 }
Step 'A: 10 minutes per layer' { & $exe solve A-population.bin A-long.tsv 7 2048 600 4 0 40 }
Step 'play A: lower bounds of P_4, P_5' { & $exe play A-population.bin A-play.tsv 32 7 1024 20000 64 2 0 400 }
Step 'collect' { python "$PSScriptRoot/build_truth.py"; python "$PSScriptRoot/report.py" ../../exact-fullboard-20261222.json score.json }
'finished'
