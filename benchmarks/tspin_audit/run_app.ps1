# The app's decision search on the audit positions: 4 processes, each on its own pair of logical CPUs (search worker + continuation
# worker), normal priority as in the app. Arguments: output name (without extension), milliseconds per position, state file.
param([string]$Name = 'app', [int]$Budget = 1100, [string]$States = 'states.tsv', [string]$Variant = 'app')
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
$exe = Join-Path $dir 'build-app\bin\TspinAuditApp\release\TspinAuditApp.exe'
$procs = foreach ($j in 0..3) {
    $p = Start-Process $exe -ArgumentList 'run', (Join-Path $dir $States), (Join-Path $dir "$Name-$j.jsonl"), $j, 4, $Budget, $Variant -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $dir "$Name-$j.log") -RedirectStandardError (Join-Path $dir "$Name-$j.err")
    $p.ProcessorAffinity = [IntPtr]::new([long]3 -shl (16 + 2 * $j))
    $p
}
$procs | ForEach-Object { $_.WaitForExit() }
"done: $(($procs | ForEach-Object ExitCode) -join ',')"
