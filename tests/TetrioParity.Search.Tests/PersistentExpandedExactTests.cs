using System.Diagnostics;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

internal static class PersistentExpandedExactTests
{
    internal static void Register(Action<string, Action> run)
    {
        foreach (var scenario in AnytimeBenchmarkCorpus.Create())
        foreach (var depth in new[] { 1, 2 })
            run($"persistent exact expanded corpus matches exhaustive gameplay keys and ranks: {scenario.Id}, N={depth}",
                () => Compare(scenario, depth));
    }

    private static void Compare(AnytimeScenario scenario, int depth)
    {
        var context = $"{scenario.Id}, N={depth}";
        GoalDirectedSearchRequest Request(SearchObjective objective) => new(scenario.Board, scenario.Flow,
            AnytimeBenchmarkCorpus.Movement(scenario), SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: depth),
            topKOptions: new(AllowParityMaxTieSubsetStop: false, EnableLayerBoundaryTopKCertification: false),
            structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 100_000, MaxMemoEntries: 100),
            timeLimit: TimeSpan.FromSeconds(30), objective: objective);

        // The explicit exhaustive objective and recording aggregator exercise the legacy
        // layer explorer as the oracle; the implementation under test is a real session.
        var recording = new RecordingAggregator();
        var expected = new GoalDirectedTSpinSearch(aggregator: recording).Search(Request(SearchObjective.ExhaustiveInScope));
        Require(IsComplete(expected.Completeness), $"{context}: exhaustive oracle did not complete ({expected.Completeness}).");

        var configuration = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        {
            ConstructionPolicy = ConstructionPolicy.StrictRelevant,
            CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 2_000_000,
            CumulativeOrderedLimit = 100_000, MaxEstimatedResidentBytes = 512L * 1024 * 1024,
            EnablePatternDatabase = false, EnableHeuristicPortfolio = false,
        };
        using var session = new PersistentTSpinSearchSession(Request(SearchObjective.CandidateDiscovery), configuration);
        var started = Stopwatch.GetTimestamp();
        PersistentSearchSnapshot? actual = null;
        // Small state quanta exercise persistent continuation as well as initialization.
        var slice = new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 64, 8, 8);
        while (session.CanContinue)
        {
            Require(Stopwatch.GetElapsedTime(started) < TimeSpan.FromSeconds(60),
                $"{context}: persistent wall safety timeout; coverage={actual?.Result.CoverageStatus}, states={actual?.Metrics.StructuralStates}.");
            actual = session.Advance(slice);
        }
        Require(actual is not null && IsComplete(actual.Result.Completeness),
            $"{context}: persistent scope did not complete ({actual?.Result.Completeness}/{actual?.Result.CoverageStatus}).");
        Require(actual!.Result.Completeness == expected.Completeness,
            $"{context}: completion differs, legacy={expected.Completeness}, persistent={actual.Result.Completeness}.");
        Require(session.CandidatePool.EvictedPaths == 0 && session.CandidatePool.Count < session.CandidatePool.Options.InternalCapacity &&
            actual.Metrics.VerifiedPathsSeen == session.CandidatePool.Count,
            $"{context}: retention prevented a full exact comparison; seen={actual.Metrics.VerifiedPathsSeen}, " +
                $"retained={session.CandidatePool.Count}, evicted={session.CandidatePool.EvictedPaths}.");

        var observed = session.CandidatePool.Paths.ToDictionary(path => path.GameplayPathKey, path => path.Rank, StringComparer.Ordinal);
        var missing = recording.Paths.Keys.Except(observed.Keys, StringComparer.Ordinal).ToArray();
        var unexpected = observed.Keys.Except(recording.Paths.Keys, StringComparer.Ordinal).ToArray();
        Require(missing.Length == 0 && unexpected.Length == 0,
            $"{context}: exact gameplay sets differ; missing=[{string.Join("; ", missing)}], unexpected=[{string.Join("; ", unexpected)}].");
        foreach (var (key, rank) in recording.Paths)
            Require(observed[key] == rank, $"{context}: rank differs for {key}; legacy={rank}, persistent={observed[key]}.");
        Require(actual.Result.SameCurrentTSpinCount == expected.SameCurrentTSpinCount,
            $"{context}: SAME candidate count differs, legacy={expected.SameCurrentTSpinCount}, persistent={actual.Result.SameCurrentTSpinCount}.");
    }

    private static bool IsComplete(SearchCompleteness completeness) =>
        completeness is SearchCompleteness.CompleteAutoScope or SearchCompleteness.NoReachableTargetT;

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private sealed class RecordingAggregator : IFirstMoveAggregator
    {
        internal Dictionary<string, ParityRank> Paths { get; } = new(StringComparer.Ordinal);

        public FirstMoveAggregationResult Aggregate(IEnumerable<RankedTerminalPath> paths)
        {
            var materialized = paths.ToArray();
            foreach (var path in materialized)
            {
                if (Paths.TryGetValue(path.GameplayPathKey, out var previous) && previous != path.Rank)
                    throw new InvalidOperationException($"Exhaustive oracle changed semantic rank for {path.GameplayPathKey}.");
                Paths[path.GameplayPathKey] = path.Rank;
            }
            return new FirstMoveAggregator().Aggregate(materialized);
        }
    }
}
