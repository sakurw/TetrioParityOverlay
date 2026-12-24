# The C# core's check program (benchmarks/tspin_audit/core) on chosen logical CPUs, process priority below normal.
#   run_core.ps1 <threads of the core> <first CPU> <number of CPUs> <arguments of TSpinCoreCheck...>
# e.g. run_core.ps1 8 16 8 check states.tsv core-t8-k4.jsonl core-t8-k4-plans.jsonl 4      (file names are taken inside results/m2/tspin-audit)
param([int]$Threads, [int]$FirstCpu, [int]$Cpus, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit'
# TSPIN_CORE_BUILD=build-next takes the build of the next version (TSpinCompleteCoreNext) instead of the handed-over one
$build = if ($env:TSPIN_CORE_BUILD) { $env:TSPIN_CORE_BUILD } else { 'build-core' }
$exe = Join-Path $dir "$build\bin\TSpinCoreCheck\release\TSpinCoreCheck.exe"
$env:TSPIN_CORE_THREADS = "$Threads"
$list = @($Rest[0]) + ($Rest[1..3] | ForEach-Object { Join-Path $dir $_ }) + $Rest[4..($Rest.Length - 1)]
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process $exe -ArgumentList $list -NoNewWindow -PassThru
$p.PriorityClass = 'BelowNormal'
# TSPIN_CORE_MASK (a number) replaces the range of CPUs, e.g. 85 = logical CPUs 0, 2, 4, 6
$p.ProcessorAffinity = if ($env:TSPIN_CORE_MASK) { [IntPtr]::new([long]$env:TSPIN_CORE_MASK) } else { [IntPtr]::new(((([long]1 -shl $Cpus) - 1) -shl $FirstCpu)) }
$p.WaitForExit()
"$($Rest[2]) threads $Threads exit $($p.ExitCode) $([int]$sw.Elapsed.TotalSeconds) s"
