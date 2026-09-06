using System.Diagnostics;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class PersistentExactCorpusBenchmark
{
    internal static void Run(BenchmarkOptions options)
    {
        var corpus = AnytimeBenchmarkCorpus.Create();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        foreach (var scenario in corpus) _ = Measure(scenario, 2, -1);

        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var scenario in corpus)
        foreach (var depth in new[] { 1, 2 }) samples.Add(Measure(scenario, depth, sample));

        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-exact-corpus-v2", Measurement = "PersistentTSpinSearchSession.Advance",
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Fresh strict persistent N=1/2 sessions; exact structural discovery is resumed to completion. " +
                "100ms/1500-state/40-result/40-ordered slices; cumulative 30s thread CPU/2M states/100k ordered calls/512MiB estimated resident ceilings. " +
                "60s wall safety timeout; every timed and warm-up run must finish CompleteAutoScope or NoReachableTargetT. " +
                "Patterns and heuristic portfolio are disabled; no duty sleeps or forced GC. Timing/allocation include session construction and snapshot publication. " +
                "Full sorted gameplay keys and ranks come from the verified root DAG, before bounded UI retention. " +
                "The N2 physical scope includes every legal setup, so it can be a strict superset of the legacy structural corpus. " +
                "The verified ledger must equal the DAG, every retained path must belong to it, and independent Core auditing occurs outside timing/allocation.",
            Corpus = AnytimeBenchmarkOutput.CorpusReceipt(), Samples = samples,
        }, options);
    }

    private static object Measure(AnytimeScenario scenario, int depth, int sample)
    {
        var configuration = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        {
            ConstructionPolicy = ConstructionPolicy.StrictRelevant,
            CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 2_000_000,
            CumulativeOrderedLimit = 100_000, MaxEstimatedResidentBytes = 512L * 1024 * 1024,
            EnablePatternDatabase = false, EnableHeuristicPortfolio = false,
        };
        var request = new GoalDirectedSearchRequest(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: depth),
            topKOptions: new(AllowParityMaxTieSubsetStop: false, EnableLayerBoundaryTopKCertification: false),
            structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 100_000, MaxMemoEntries: 100),
            objective: SearchObjective.CandidateDiscovery);
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        using var session = new PersistentTSpinSearchSession(request, configuration);
        PersistentSearchSnapshot? snapshot = null;
        double? first = null;
        while (session.CanContinue)
        {
            if (Stopwatch.GetElapsedTime(started) > TimeSpan.FromSeconds(60))
                throw new InvalidOperationException($"{scenario.Id}, N={depth}: persistent exact wall safety timeout; " +
                    $"coverage={snapshot?.Result.CoverageStatus}, states={snapshot?.Metrics.StructuralStates}.");
            snapshot = session.Advance(configuration.Slice);
            if (first is null && session.CandidatePool.Count > 0) first = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        }
        var elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
        if (snapshot is null || snapshot.Result.Completeness is not
            (SearchCompleteness.CompleteAutoScope or SearchCompleteness.NoReachableTargetT))
            throw new InvalidOperationException($"{scenario.Id}, N={depth}: persistent exact scope did not complete: " +
                $"{snapshot?.Result.Completeness}/{snapshot?.Result.CoverageStatus}.");
        var paths = session.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path)
            .OrderBy(path => path.GameplayPathKey, StringComparer.Ordinal).ToArray();
        var keys = paths.Select(path => path.GameplayPathKey).ToHashSet(StringComparer.Ordinal);
        if (snapshot.Metrics.VerifiedPathsSeen != paths.Length || keys.Count != paths.Length ||
            session.CandidatePool.Paths.Any(path => !keys.Contains(path.GameplayPathKey)))
            throw new InvalidOperationException($"{scenario.Id}, N={depth}: verified ledger/DAG/retention disagree; " +
                $"seen={snapshot.Metrics.VerifiedPathsSeen}, DAG={paths.Length}, retained={session.CandidatePool.Count}.");
        var independentAudit = AnytimeCandidateAudit.AuditPaths(scenario, paths);
        return new
        {
            ScenarioId = scenario.Id, Sample = sample, MaxTotalPieces = depth,
            ActualElapsedMs = elapsed, FirstResultMs = first, snapshot.Result.Completeness, snapshot.Result.CoverageStatus,
            WorkMetricsComplete = true, VerifiedPaths = paths.Length,
            DistinctFirstMoves = paths.Select(path => path.FirstMove).Distinct().Count(), snapshot.Result.SameCurrentTSpinCount,
            Tst = paths.Count(path => path.Construction.ActualClearCount == 3),
            Tsd = paths.Count(path => path.Construction.ActualClearCount == 2),
            Tss = paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Full),
            Tsm = paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Mini),
            Retention = snapshot.Metrics.Candidates, IndependentAudit = independentAudit,
            TopFiveRankVector = snapshot.Result.TopCandidates.Select(candidate => candidate.Rank).ToArray(),
            Paths = paths.Select(path => new { path.GameplayPathKey, path.Rank }).ToArray(),
            AllocatedBytes = bytes, EffectiveOptions = configuration, Metrics = snapshot.Metrics,
        };
    }
}
