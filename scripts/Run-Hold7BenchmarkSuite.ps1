param([string]$SourceRevision = '51b0b0d+hold7-phase12', [string]$Label = 'hold7-final-suite',
    [string]$StartAt = 'goal-directed')
$ErrorActionPreference = 'Stop'
if ($Label -notmatch '^[a-zA-Z0-9-]+$') { throw 'Invalid report label.' }
$suiteRepo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $suiteRepo
try {
    $suiteDll = 'benchmarks/TetrioParity.Search.Benchmarks/bin/Release/net9.0/TetrioParity.Search.Benchmarks.dll'
    if (-not (Test-Path -LiteralPath $suiteDll)) { throw 'Build the Release benchmark first.' }
    # Same legacy workload budgets; the persistent modes publish their own effective options.
    # Modes run serially so independent benchmark processes never compete for CPU.
    $suiteJobs = @(
        @{Name='goal-directed'; Mode=$null; Samples=1},
        @{Name='legacy-anytime'; Mode='--legacy-anytime'; Samples=1},
        @{Name='legacy-exact'; Mode='--exact-corpus'; Samples=1},
        @{Name='persistent-exact'; Mode='--persistent-exact-corpus'; Samples=1},
        @{Name='mitm'; Mode='--anytime-mitm'; Samples=1},
        @{Name='reroot'; Mode='--anytime-reroot'; Samples=3},
        @{Name='ablation'; Mode='--anytime-ablation'; Samples=3},
        @{Name='profiles'; Mode='--anytime-profiles'; Samples=1},
        @{Name='patterns'; Mode='--pattern-database'; Samples=3}
    )
    if ($StartAt -notin $suiteJobs.Name) { throw 'Unknown benchmark resume point.' }
    $suiteStarted = $false
    $suiteReceipts = @()
    foreach ($job in $suiteJobs) {
        if ($job.Name -eq $StartAt) { $suiteStarted = $true }
        if (-not $suiteStarted) { continue }
        $suiteOutput = "artifacts/benchmarks/$Label-$($job.Name).json"
        $suiteLog = "artifacts/benchmarks/$Label-$($job.Name).log"
        $suiteArguments = @($suiteDll)
        if ($job.Mode) { $suiteArguments += $job.Mode }
        $suiteArguments += @('--samples', [string]$job.Samples, '--warmup', '1', '--timeout-ms', '250',
            '--max-states', '2500', '--max-results', '100', '--max-memo', '1000',
            '--source-revision', $SourceRevision, '--output', $suiteOutput, '--no-stdout')
        $suiteWatch = [System.Diagnostics.Stopwatch]::StartNew()
        & dotnet @suiteArguments *> $suiteLog
        $suiteExit = $LASTEXITCODE
        $suiteWatch.Stop()
        Write-Output "$($job.Name) exit=$suiteExit elapsed=$([math]::Round($suiteWatch.Elapsed.TotalSeconds,2))s log=$suiteLog"
        if ($suiteExit -ne 0) { Get-Content -LiteralPath $suiteLog -Tail 45; exit $suiteExit }
        if (-not (Test-Path -LiteralPath $suiteOutput)) { throw "Missing report: $suiteOutput" }
        $suiteReceipts += [ordered]@{ Name=$job.Name; Mode=$job.Mode; Samples=$job.Samples; Warmup=1;
            ElapsedSeconds=$suiteWatch.Elapsed.TotalSeconds; ExitCode=$suiteExit; Output=$suiteOutput;
            Sha256=(Get-FileHash -LiteralPath $suiteOutput -Algorithm SHA256).Hash; Log=$suiteLog }
    }
    $suiteFixtureLog = "artifacts/benchmarks/$Label-fixtures.json"
    & dotnet $suiteDll --anytime-fixtures *> $suiteFixtureLog
    if ($LASTEXITCODE -ne 0) { Get-Content $suiteFixtureLog -Tail 30; exit $LASTEXITCODE }
    [ordered]@{ Schema='tetrio-hold7-benchmark-suite-v1'; SourceRevision=$SourceRevision; StartAt=$StartAt;
        Note='Protocol coverage runs are marked Samples=1 and are not statistical comparisons. Paired anytime, NEXT5 lanes, HOLD vision and positive-frontier results are separate reports.';
        Receipts=$suiteReceipts; FixtureVerification=$suiteFixtureLog } |
        ConvertTo-Json -Depth 12 | Set-Content -LiteralPath "artifacts/benchmarks/$Label-manifest.json" -Encoding utf8
    'HOLD7_BENCHMARK_SUITE=PASS'
}
finally { Pop-Location }
