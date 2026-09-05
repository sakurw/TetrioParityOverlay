using System.Diagnostics;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

// Compiles unchanged against the baseline. Recording the real aggregator's
// inputs preserves the concrete explorer and its normal request-wide cache.
internal static class LegacyAnytimeBenchmark
{
    internal static void Run(BenchmarkOptions options, bool exact = false)
    {
        var corpus = AnytimeBenchmarkCorpus.Create();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        foreach (var scenario in corpus) _ = Measure(scenario, 100, -1, options, exact ? 2 : null);
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var scenario in corpus)
        foreach (var target in exact ? new[] { 1, 2 } : AnytimeBenchmarkOutput.Checkpoints)
            samples.Add(Measure(scenario, exact ? 30_000 : target, sample, options, exact ? target : null));
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = exact ? "tetrio-exact-corpus-v1" : "tetrio-legacy-anytime-comparison-v1",
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = exact
                ? "Fresh strict N=1/2 searches; Top-K early certificates disabled, 30s/2M states/100k results. Full captured gameplay keys and ranks; completion required when comparing exact sets."
                : "Fresh legacy one-shot per checkpoint, not resumed. 100ms uses supplied state/result/memo baseline limits; larger checkpoints scale states/results by ceil(target/100). " +
                  "FirstResultMs is actual public Search return latency, null when no candidates. Recorder captures real aggregation inputs without replacing the explorer or reachability cache. " +
                  "Cancelled in-progress layers are omitted by legacy API: work counters and candidates are observable lower bounds. No forced GC; no duty sleeps. Peak is process-lifetime, not per-sample.",
            Corpus = AnytimeBenchmarkOutput.CorpusReceipt(), Samples = samples,
        }, options);
    }

    private static object Measure(AnytimeScenario scenario, int target, int sample, BenchmarkOptions options, int? exactDepth)
    {
        var recording = new RecordingAggregator();
        var factor = (target + 99) / 100;
        var states = exactDepth.HasValue ? 2_000_000 : checked(options.MaxVisitedStates * factor);
        var results = exactDepth.HasValue ? 100_000 : checked(options.MaxResults * factor);
        var request = new GoalDirectedSearchRequest(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: exactDepth ?? scenario.MaxTotalPieces),
            topKOptions: exactDepth.HasValue ? new(AllowParityMaxTieSubsetStop: false, EnableLayerBoundaryTopKCertification: false) : null,
            structuralBudget: new SearchBudget(MaxVisitedStates: states, MaxResults: results, MaxMemoEntries: options.MaxMemoEntries),
            timeLimit: TimeSpan.FromMilliseconds(target));
        var planner = new GoalDirectedTSpinSearch(aggregator: recording);
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        var result = planner.Search(request);
        var elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var allocation = GC.GetAllocatedBytesForCurrentThread() - allocated;
        var paths = recording.Paths.Values.OrderBy(path => path.GameplayPathKey, StringComparer.Ordinal).ToArray();
        return new
        {
            ScenarioId = scenario.Id, Sample = sample, TargetMs = target, MaxTotalPieces = exactDepth ?? scenario.MaxTotalPieces,
            ActualElapsedMs = elapsed, FirstResultMs = paths.Length > 0 ? (double?)elapsed : null,
            StateLimit = states, ResultLimit = results, options.MaxMemoEntries, result.Completeness,
            WorkMetricsComplete = result.Completeness is not (SearchCompleteness.TimeLimitReached or SearchCompleteness.CancelledByNewerContext),
            VerifiedPaths = paths.Length, DistinctFirstMoves = result.AllFirstMoves.Count,
            Tst = paths.Count(path => path.Construction.ActualClearCount == 3),
            Tsd = paths.Count(path => path.Construction.ActualClearCount == 2),
            Tss = paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Full),
            Tsm = paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Mini),
            MaximumDepthVisitedLowerBound = result.LayerMetrics.Select(layer => layer.TotalPieceCount).DefaultIfEmpty(1).Max(),
            MaximumVerifiedDepth = paths.Select(path => path.Construction.ActualTotalPieceCount).DefaultIfEmpty(0).Max(),
            TopFiveRankVector = result.TopCandidates.Select(candidate => candidate.Rank).ToArray(),
            Paths = paths.Select(path => new { path.GameplayPathKey, path.Rank }).ToArray(),
            StructuralStatesLowerBound = result.LayerMetrics.Sum(layer => layer.LineFillStates + layer.RoofStates),
            OrderedVerifications = (long?)null,
            OrderedCandidatesLowerBound = result.LayerMetrics.Sum(layer => layer.OrderedCandidates),
            SessionResidentBytes = (long?)null, PatternHits = (long?)null, ParkingHits = (long?)null, Reroot = (object?)null,
            AllocatedBytes = allocation, Layers = result.LayerMetrics,
        };
    }

    private sealed class RecordingAggregator : IFirstMoveAggregator
    {
        internal Dictionary<string, RankedTerminalPath> Paths { get; } = new(StringComparer.Ordinal);
        public FirstMoveAggregationResult Aggregate(IEnumerable<RankedTerminalPath> paths)
        {
            var copy = paths.ToArray();
            foreach (var path in copy) Paths[path.GameplayPathKey] = path;
            return new FirstMoveAggregator().Aggregate(copy);
        }
    }
}
