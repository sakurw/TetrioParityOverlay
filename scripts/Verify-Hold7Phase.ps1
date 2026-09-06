param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Phase,
    [string[]]$Projects = @()
)

$ErrorActionPreference = 'Stop'
$phaseRepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $phaseRepoRoot
try {
    $phaseLogRoot = Join-Path $phaseRepoRoot 'artifacts/benchmarks'
    New-Item -ItemType Directory -Path $phaseLogRoot -Force | Out-Null
    $phaseBuildLog = Join-Path $phaseLogRoot "hold7-$Phase-build.log"
    dotnet build TetrioParityOverlay.sln -c Release --no-restore *> $phaseBuildLog
    $phaseBuildExit = $LASTEXITCODE
    Get-Content -LiteralPath $phaseBuildLog -Tail 7
    if ($phaseBuildExit -ne 0) { exit $phaseBuildExit }

    $phaseTestProjects = @(Get-ChildItem -LiteralPath (Join-Path $phaseRepoRoot 'tests') -Filter '*.csproj' -Recurse |
        Where-Object { $Projects.Count -eq 0 -or $_.BaseName -in $Projects } | Sort-Object FullName)
    if ($phaseTestProjects.Count -eq 0) { throw 'No test projects matched.' }
    if ($Projects.Count -gt 0 -and $phaseTestProjects.Count -ne $Projects.Count) { throw 'An explicitly requested test project was not found.' }
    foreach ($phaseTestProject in $phaseTestProjects) {
        [xml]$phaseProjectXml = Get-Content -LiteralPath $phaseTestProject.FullName
        $phaseFramework = @($phaseProjectXml.Project.PropertyGroup.TargetFramework | Where-Object { $_ })[0]
        $phaseTestDll = Join-Path $phaseTestProject.DirectoryName "bin/Release/$phaseFramework/$($phaseTestProject.BaseName).dll"
        $phaseTestLog = Join-Path $phaseLogRoot "hold7-$Phase-$($phaseTestProject.BaseName).log"
        dotnet $phaseTestDll *> $phaseTestLog
        $phaseTestExit = $LASTEXITCODE
        $phasePassCount = @(Select-String -LiteralPath $phaseTestLog -Pattern '^PASS ').Count
        Write-Output "$($phaseTestProject.BaseName) exit=$phaseTestExit PASS=$phasePassCount log=$phaseTestLog"
        if ($phaseTestExit -ne 0) { Get-Content -LiteralPath $phaseTestLog -Tail 100; exit $phaseTestExit }
    }
    Write-Output "PHASE_${Phase}_VERIFICATION=PASS"
}
finally { Pop-Location }
