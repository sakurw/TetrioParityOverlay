# CoreTests.SameUnits and the unit-by-unit comparison with the reference core, in the copy of the reference tree (results/m2/tspin-audit/r11copy):
#   run_same_units.ps1 <threads> <affinity mask> <every> <most> <log name>
param([int]$Threads, [long]$Mask, [int]$Every, [int]$Most, [string]$Log)
$dir = Join-Path $PSScriptRoot '..\results\m2\tspin-audit\r11copy'
$exe = Join-Path $dir 'out\bin\ContinuationRuntime.Tests\release\TetrioParity.ContinuationRuntime.Tests.exe'
$env:TSPIN_CORE_THREADS = "$Threads"
$p = Start-Process $exe -ArgumentList @('fable-core', (Join-Path $dir 'tools\ContinuationRuntime.Tests\Fixtures\e1-states.bin'), $Every, $Most) -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir $Log) -RedirectStandardError (Join-Path $dir "$Log.err")
$p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]::new($Mask); $p.WaitForExit()
Get-Content (Join-Path $dir $Log) -Tail 4
