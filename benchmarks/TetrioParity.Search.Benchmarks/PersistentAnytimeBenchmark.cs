using System.Diagnostics;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class PersistentAnytimeBenchmark
{
    internal static void Run(BenchmarkOptions options, string mode)
    {
        var corpus = AnytimeBenchmarkCorpus.Create();
        if (mode == "ablation") corpus = corpus.Where(s => s.Id is "held-t" or "rare-tst" or "deep-six-tsd").ToArray();
        if (mode == "profiles") corpus = corpus.Where(s => s.Id is "current-t-immediate" or "held-t" or "rare-tst" or "deep-seven-tst" or "one-parking").ToArray();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        foreach (var scenario in corpus)
        foreach (var variant in Variants(scenario, mode)) _ = Measure(scenario, variant, -1, [100]);
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var scenario in corpus)
        foreach (var variant in sample % 2 == 0 ? Variants(scenario, mode) : Variants(scenario, mode).Reverse())
            samples.Add(Measure(scenario, variant, sample, AnytimeBenchmarkOutput.Checkpoints));
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-persistent-anytime-comparison-v1", Mode = mode,
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Fresh MaxN=7 sessions, continued at 100/500/1000/2000ms. 10ms/512-state/8-result/4-ordered observation quanta, clamped to configured slice maxima. " +
                "Includes initialization; first result is an upper bound at slice publication. Default ReviewBalanced except named profile runs, strict unless explicitly labeled one/two. " +
                "Only named feature flags differ in ablation. Actual effective options included. No forced GC or duty sleeps; these are active-search measurements, not UI wall-time under duty control. " +
                "Atomic reachability/verification may overshoot time/state quanta. Finished sessions sampled at actual finish, without artificial waiting. Counts are retained verified gameplay paths, not exhaustive totals. " +
                "Current-thread allocation includes session and observation overhead. Memory is conservative estimated resident payload; process peak is process-lifetime. Exact structural cursor counters exclude heuristic frontier cursors.",
            Corpus = AnytimeBenchmarkOutput.CorpusReceipt(), Samples = samples,
        }, options);
    }

    private static IEnumerable<(string Id, PersistentSearchOptions Options)> Variants(AnytimeScenario scenario, string mode)
    {
        var strict = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
            { ConstructionPolicy = ConstructionPolicy.StrictRelevant };
        if (mode == "profiles")
        {
            foreach (var profile in Enum.GetValues<SearchExecutionProfile>()) yield return (profile.ToString(), PersistentSearchOptions.ForProfile(profile));
            yield break;
        }
        yield return ("strict", strict);
        if (mode == "ablation")
        {
            yield return ("mitm-on", strict with { EnableMitm = true });
            yield return ("patterns-on", strict with { EnablePatternDatabase = true });
            yield return ("heuristics-on", strict with { EnableHeuristicPortfolio = true });
        }
        else if (scenario.Policy != "strict")
            yield return (scenario.Policy, strict with { ConstructionPolicy = scenario.Policy == "one"
                ? ConstructionPolicy.ExactOneParking : ConstructionPolicy.HeuristicTwoParking });
    }

    private static object Measure(AnytimeScenario scenario, (string Id, PersistentSearchOptions Options) variant,
        int sample, IReadOnlyList<int> targets)
    {
        var request = new GoalDirectedSearchRequest(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: scenario.MaxTotalPieces),
            structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 100_000, MaxMemoEntries: 100));
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        using var session = new PersistentTSpinSearchSession(request, variant.Options);
        PersistentSearchSnapshot? snapshot = null;
        double? first = null;
        var checkpoints = new List<object>();
        foreach (var target in targets)
        {
            while (session.CanContinue && (snapshot is null || Stopwatch.GetElapsedTime(started).TotalMilliseconds < target))
            {
                var quantum = TimeSpan.FromMilliseconds(Math.Max(0.1, Math.Min(10,
                    target - Stopwatch.GetElapsedTime(started).TotalMilliseconds)));
                if (quantum > variant.Options.Slice.TimeQuantum) quantum = variant.Options.Slice.TimeQuantum;
                snapshot = session.Advance(new(quantum, Math.Min(512, variant.Options.Slice.StructuralStateQuantum),
                    Math.Min(8, variant.Options.Slice.StructuralResultQuantum), Math.Min(4, variant.Options.Slice.OrderedVerificationQuantum)));
                if (first is null && session.CandidatePool.Count > 0) first = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            }
            snapshot ??= session.Advance(new(TimeSpan.FromMilliseconds(1), 1, 1, 1));
            var paths = session.CandidatePool.Paths;
            var metrics = snapshot.Metrics;
            checkpoints.Add(new
            {
                TargetMs = target, ActualElapsedMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
                snapshot.CanContinue, snapshot.Result.CoverageStatus, snapshot.Result.Completeness, FirstResultMs = first,
                snapshot.Result.SameCurrentTSpinCount, Retention = metrics.Candidates,
                TopFiveRankVector = snapshot.Result.TopCandidates.Select(candidate => candidate.Rank).ToArray(),
                Paths = paths.Select(path => new { path.GameplayPathKey, path.Rank, path.Provenance }).ToArray(),
                MaximumDepthVisited = metrics.Buckets.Where(bucket => bucket.Quanta > 0)
                    .Select(bucket => bucket.Key.TotalPieceCount).DefaultIfEmpty(1).Max(),
                MaximumVerifiedDepth = paths.Select(path => path.Construction.ActualTotalPieceCount).DefaultIfEmpty(0).Max(),
                AllocatedBytes = GC.GetAllocatedBytesForCurrentThread() - allocated,
                metrics.SliceCount, ActiveMs = metrics.ActiveElapsed.TotalMilliseconds, CpuMs = metrics.Cpu?.TotalMilliseconds,
                metrics.StructuralStates, metrics.StructuralResults, metrics.OrderedVerifications, metrics.VerifiedPathsSeen,
                metrics.EstimatedResidentBytes, metrics.PeakEstimatedResidentBytes, metrics.ReachabilityHits,
                metrics.ReachabilityMisses, metrics.ReachabilityEvictions, metrics.Cursors, metrics.Sharing, metrics.Solvers,
                metrics.Parking, metrics.Patterns, metrics.Heuristics, metrics.Reuse, metrics.Buckets,
                metrics.Generators, metrics.GeneratorSchedule,
            });
        }
        return new { ScenarioId = scenario.Id, Variant = variant.Id, Sample = sample, EffectiveOptions = variant.Options, Checkpoints = checkpoints };
    }
}
