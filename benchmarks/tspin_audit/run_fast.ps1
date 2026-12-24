# One run of the optimised enumerator (benchmarks/tspin_audit/fast) on chosen logical CPUs, below normal priority.
#   run_fast.ps1 <output name> <first CPU> <number of CPUs> <arguments of tspin_all after the output file...>
# e.g. run_fast.ps1 time-t8 20 8 time states-300.tsv 8 5 20000000 1 1 0 1   (the output file name is put in after the state file)
param([string]$Name, [int]$FirstCpu, [int]$Cpus, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
$exe = Join-Path $dir 'fast-target2\release\tspin_all.exe'
$list = @($Rest[0], (Join-Path $dir $Rest[1]), (Join-Path $dir "$Name.jsonl")) + $Rest[2..($Rest.Length - 1)]
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process $exe -ArgumentList $list -NoNewWindow -PassThru -RedirectStandardError (Join-Path $dir "$Name.err") -RedirectStandardOutput (Join-Path $dir "$Name.out")
$p.PriorityClass = 'BelowNormal'
$p.ProcessorAffinity = [IntPtr]::new(((([long]1 -shl $Cpus) - 1) -shl $FirstCpu))
$p.WaitForExit()
"$Name exit $($p.ExitCode) $([int]$sw.Elapsed.TotalSeconds) s"
