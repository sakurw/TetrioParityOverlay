param([string]$Baseline = '7d1bd5d')
$ErrorActionPreference = 'Stop'
$acceptanceRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $acceptanceRoot
try {
    function Assert-Acceptance([bool]$condition, [string]$message) {
        if (-not $condition) { throw $message }
    }
    $acceptanceSource = @(& git ls-files -- src) + @(& git ls-files --others --exclude-standard -- src)
    $acceptanceSource = @($acceptanceSource | Sort-Object -Unique | Where-Object { $_.EndsWith('.cs') })
    Assert-Acceptance ($acceptanceSource.Count -gt 0) 'No source files found.'
    $newRecognition = @($acceptanceSource | Where-Object { $_ -match '(ActivePiece|CurrentPiece|GhostPiece)Recognizer\.cs$' })
    Assert-Acceptance ($newRecognition.Count -eq 0) 'A forbidden new active/current/ghost recognizer exists.'
    $holdRecognizer = @( $acceptanceSource | Where-Object { $_ -match '/TetrioHoldRecognizer\.cs$' } )
    Assert-Acceptance ($holdRecognizer.Count -eq 1 -and $holdRecognizer[0] -like 'src/TetrioParity.Tetrio/Vision/*') 'HOLD recognizer ownership changed.'

    [xml]$searchProject = Get-Content -LiteralPath 'src/TetrioParity.Search/TetrioParity.Search.csproj'
    $searchReferences = @($searchProject.Project.ItemGroup.ProjectReference.Include | Where-Object { $_ })
    Assert-Acceptance ($searchReferences.Count -eq 1 -and $searchReferences[0] -match 'TetrioParity\.Core[\\/]TetrioParity\.Core\.csproj$') 'Search must depend only on Core.'
    $mainView = Get-Content -LiteralPath 'src/TetrioParity.Desktop/MainWindow.xaml.cs' -Raw
    Assert-Acceptance ($mainView -notmatch 'DisposeAsync|FinishSession|new\s+DecisionAnalysisRequest|ObserveHold|BeginEpoch') 'Domain/lifecycle ownership leaked into MainWindow.'
    $liveTypes = @($acceptanceSource | Where-Object { $_ -like 'src/TetrioParity.Desktop/Live/*' })
    foreach ($file in $liveTypes) {
        $content = Get-Content -LiteralPath $file -Raw
        Assert-Acceptance ($content -notmatch 'System\.Windows\.Controls|\bTextBlock\b|\bFrameworkElement\b') "WPF control dependency in $file"
    }
    # Constructing the shared classifier at the composition root is allowed;
    # implementing its pixel/ROI classification in Desktop is not.
    foreach ($file in @($acceptanceSource | Where-Object { $_ -like 'src/TetrioParity.Desktop/*' })) {
        $content = Get-Content -LiteralPath $file -Raw
        Assert-Acceptance ($content -notmatch 'class\s+ColorPieceClassifier|\bClassifyPixel\s*\(|\bRecognizeHoldAsync\s*\(') "Pixel/HOLD recognition logic in Desktop: $file"
    }
    $viewMarkup = Get-Content -LiteralPath 'src/TetrioParity.Desktop/MainWindow.xaml' -Raw
    Assert-Acceptance ($mainView.Contains('許可されたソロ／リプレイ研究用途') -and $viewMarkup.Contains('対戦中は使用禁止')) 'Usage restriction was removed.'

    $newFiles = @(& git diff --name-only --diff-filter=A $Baseline -- src)
    Assert-Acceptance ($LASTEXITCODE -eq 0) 'Cannot resolve architecture baseline.'
    $newFiles += @(& git ls-files --others --exclude-standard -- src)
    $checkedNew = 0
    foreach ($file in @($newFiles | Sort-Object -Unique | Where-Object { $_.EndsWith('.cs') })) {
        $lines = @(Get-Content -LiteralPath $file).Count
        Assert-Acceptance ($lines -lt 700) "New production file exceeds the 700-line guideline: $file ($lines). Document and review an exception before changing this guard."
        $checkedNew++
    }
    Write-Output "ARCHITECTURE=PASS source=$($acceptanceSource.Count) newProductionFiles=$checkedNew liveTypes=$($liveTypes.Count)"

    $documents = @('ARCHITECTURE.md','HOLD_VISION_AND_PIECE_FLOW.md','SEVEN_PIECE_TSPIN_SEARCH.md',
        'TSPIN_SEARCH_PRUNING_PROOFS.md','TSPIN_SEARCH_BENCHMARKS.md','HOLD7_FINAL_ACCEPTANCE.md',
        'HOLD7_IMPLEMENTATION_LOG.md','PRODUCTION_PATTERN_DB.md','TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md')
    $linkCount = 0; $tableCount = 0
    foreach ($document in $documents) {
        $file = Join-Path 'docs' $document
        $lines = @(Get-Content -LiteralPath $file)
        $fenced = $false; $columns = 0
        for ($index = 0; $index -lt $lines.Count; $index++) {
            $line = $lines[$index]
            if ($line -match '^\s*```') { $fenced = -not $fenced; $columns = 0; continue }
            if ($fenced) { continue }
            if ($line -match '^#{1,6}\s' -and $index + 1 -lt $lines.Count) {
                Assert-Acceptance ([string]::IsNullOrWhiteSpace($lines[$index + 1])) "Missing blank line after header: $file at $($index+1)"
            }
            if ($line -match '^\|.*\|\s*$') {
                $rowColumns = ([regex]::Matches($line, '(?<!\\)\|')).Count - 1
                if ($columns -eq 0) { $columns = $rowColumns; $tableCount++ }
                Assert-Acceptance ($rowColumns -eq $columns) "Unequal table columns: $file at $($index+1)"
            } else { $columns = 0 }
            foreach ($match in [regex]::Matches($line, '\[[^\]]+\]\((?<target>[^)]+)\)')) {
                $target = $match.Groups['target'].Value.Trim('<','>')
                if ($target -match '^(https?://|mailto:|#)') { continue }
                $relative = [uri]::UnescapeDataString(($target -split '#',2)[0])
                $resolved = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $file) $relative))
                Assert-Acceptance (Test-Path -LiteralPath $resolved) "Missing relative link: $file -> $target"
                $linkCount++
            }
        }
        Assert-Acceptance (-not $fenced) "Unclosed code fence: $file"
    }
    & git diff --check
    Assert-Acceptance ($LASTEXITCODE -eq 0) 'git diff --check failed.'
    Write-Output "DOCUMENTS=PASS files=$($documents.Count) relativeLinks=$linkCount tables=$tableCount fences=balanced"
}
finally { Pop-Location }
