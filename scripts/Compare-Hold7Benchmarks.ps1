param(
    [Parameter(Mandatory=$true)][string]$Baseline,
    [Parameter(Mandatory=$true)][string]$Current,
    [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = 'Stop'
$before = Get-Content -LiteralPath $Baseline -Raw | ConvertFrom-Json
$after = Get-Content -LiteralPath $Current -Raw | ConvertFrom-Json
if ($before.Corpus.Count -ne $after.Corpus.Count -or $before.Samples.Count -ne $after.Samples.Count) {
    throw 'The paired corpus/sample counts differ.'
}
foreach ($entry in $before.Corpus) {
    $matching = @($after.Corpus | Where-Object Id -EQ $entry.Id)
    if ($matching.Count -ne 1 -or ($entry | ConvertTo-Json -Depth 12 -Compress) -cne
        ($matching[0] | ConvertTo-Json -Depth 12 -Compress)) { throw "Corpus differs: $($entry.Id)" }
}
function SampleKey($sample) { return "$($sample.ScenarioId)|$($sample.Variant)|$($sample.Sample)" }
$currentByKey = @{}
foreach ($sample in $after.Samples) { $currentByKey.Add((SampleKey $sample), $sample) }
foreach ($sample in $before.Samples) {
    $matching = $currentByKey[(SampleKey $sample)]
    if ($null -eq $matching) { throw "Missing paired sample: $(SampleKey $sample)" }
    foreach ($field in $sample.EffectiveOptions.PSObject.Properties) {
        if (($field.Value | ConvertTo-Json -Depth 15 -Compress) -cne
            ($matching.EffectiveOptions.($field.Name) | ConvertTo-Json -Depth 15 -Compress)) {
            throw "An existing effective option differs: $(SampleKey $sample)/$($field.Name)"
        }
    }
}
function Stats($values) {
    $known = @($values | Where-Object { $null -ne $_ } | Sort-Object)
    if ($known.Count -eq 0) { return [ordered]@{ Measured=0; Median=$null; Min=$null; Max=$null } }
    $middle = [int][Math]::Floor($known.Count/2)
    $median = if ($known.Count % 2 -eq 0) { ($known[$middle-1] + $known[$middle]) / 2.0 } else { $known[$middle] }
    return [ordered]@{ Measured=$known.Count; Median=$median;
        Min=$known[0]; Max=$known[-1] }
}
function Summary($samples) {
    $points = @($samples | ForEach-Object { $_.Checkpoints[-1] })
    return [ordered]@{
        FirstResultMs=Stats @($points.FirstResultMs)
        FirstTsdMs=Stats @($points | ForEach-Object { if ($_.PSObject.Properties.Name -contains 'FirstTsdMs') { $_.FirstTsdMs } })
        FirstTstMs=Stats @($points | ForEach-Object { if ($_.PSObject.Properties.Name -contains 'FirstTstMs') { $_.FirstTstMs } })
        FiveFirstMovesMs=Stats @($points | ForEach-Object { if ($_.PSObject.Properties.Name -contains 'FiveDistinctFirstMovesMs') { $_.FiveDistinctFirstMovesMs } })
        RetainedPaths=Stats @($points | ForEach-Object { $_.Retention.RetainedPaths })
        DistinctFirstMoves=Stats @($points | ForEach-Object { $_.Retention.DistinctFirstMoves })
        SevenPiecePaths=Stats @($points | ForEach-Object { @($_.Paths | Where-Object { $_.Rank.TotalPieceCount -eq 7 }).Count })
        States=Stats @($points.StructuralStates)
        OrderedCalls=Stats @($points.OrderedVerifications)
        ReachabilityHits=Stats @($points.ReachabilityHits)
        DagTranspositions=Stats @($points | ForEach-Object { if ($_.VerifiedDag) { $_.VerifiedDag.TranspositionHits } })
        AllocatedBytes=Stats @($points.AllocatedBytes)
        PeakResidentEstimateBytes=Stats @($points.PeakEstimatedResidentBytes)
        FinalCoverage=@($points.CoverageStatus)
        ActualElapsedMs=Stats @($points.ActualElapsedMs)
    }
}
$rows = @($before.Samples | Group-Object ScenarioId,Variant | ForEach-Object {
    $oldSamples = @($_.Group)
    $newSamples = @($oldSamples | ForEach-Object { $currentByKey[(SampleKey $_)] })
    [ordered]@{ Scenario=$oldSamples[0].ScenarioId; Variant=$oldSamples[0].Variant;
        Baseline=(Summary $oldSamples); Current=(Summary $newSamples) }
})
$report = [ordered]@{
    Schema='tetrio-hold7-paired-summary-v1'; CorpusAndExistingEffectiveOptionsIdentical=$true;
    Note='Same corpus and pre-existing profile fields. New capabilities extend candidate scope. Three samples show observed variation, not a population confidence bound. Null means not measured or not observed, never zero latency. New counters unavailable in baseline remain unknown.';
    Baseline=@{ Path=$Baseline; Sha256=(Get-FileHash -LiteralPath $Baseline -Algorithm SHA256).Hash; Environment=$before.Environment };
    Current=@{ Path=$Current; Sha256=(Get-FileHash -LiteralPath $Current -Algorithm SHA256).Hash; Environment=$after.Environment };
    Rows=$rows
}
$report | ConvertTo-Json -Depth 25 | Set-Content -LiteralPath $Output -Encoding utf8
function DisplayTime($value) { if ($null -eq $value) { return 'not observed' }; return [Math]::Round($value,2) }
$rows | ForEach-Object { [pscustomobject]@{ Scenario=$_.Scenario; Variant=$_.Variant;
    BeforeFirstMs=(DisplayTime $_.Baseline.FirstResultMs.Median); AfterFirstMs=(DisplayTime $_.Current.FirstResultMs.Median);
    BeforePaths=$_.Baseline.RetainedPaths.Median; AfterPaths=$_.Current.RetainedPaths.Median;
    BeforeN7=$_.Baseline.SevenPiecePaths.Median; AfterN7=$_.Current.SevenPiecePaths.Median } } | Format-Table -AutoSize
Write-Output "PAIRED_CORPUS_AND_EXISTING_OPTIONS=PASS; report=$Output"
