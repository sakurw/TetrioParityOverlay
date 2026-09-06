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

        // Keep the original strict structural oracle, and independently expand N2
        // to every legal setup lock. This must be a superset, never a lost old route.
        var recording = new RecordingAggregator();
        var expected = new GoalDirectedTSpinSearch(layerExplorer: new GoalDirectedSearchLayerExplorer(),
            aggregator: recording).Search(Request(SearchObjective.ExhaustiveInScope));
        Require(IsComplete(expected.Completeness), $"{context}: exhaustive oracle did not complete ({expected.Completeness}).");
        var expectedPaths = new Dictionary<string, ParityRank>(recording.Paths, StringComparer.Ordinal);
        if (depth == 2)
        {
            var exactTwo = TwoPieceExactOracle.Enumerate(Request(SearchObjective.ExhaustiveInScope));
            var strictTwo = recording.Paths.Keys.Where(key => key.Contains('>')).ToArray();
            Require(strictTwo.All(exactTwo.ContainsKey), $"{context}: independent N2 oracle lost a strict route.");
            foreach (var pair in exactTwo) expectedPaths[pair.Key] = pair.Value.Rank;
        }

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
        // The UI pool is deliberately bounded; the proof trie retains every verified
        // root path, so exact coverage is compared before display retention.
        var observed = session.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path)
            .ToDictionary(path => path.GameplayPathKey, path => path.Rank, StringComparer.Ordinal);
        Require(actual.Metrics.VerifiedPathsSeen == observed.Count, $"{context}: verified ledger and trie differ.");
        var missing = expectedPaths.Keys.Except(observed.Keys, StringComparer.Ordinal).ToArray();
        var unexpected = observed.Keys.Except(expectedPaths.Keys, StringComparer.Ordinal).ToArray();
        Require(missing.Length == 0 && unexpected.Length == 0,
            $"{context}: exact gameplay sets differ; missing=[{string.Join("; ", missing)}], unexpected=[{string.Join("; ", unexpected)}].");
        foreach (var (key, rank) in expectedPaths)
            Require(observed[key] == rank, $"{context}: rank differs for {key}; legacy={rank}, persistent={observed[key]}.");
        Require(actual.Result.SameCurrentTSpinCount == expected.SameCurrentTSpinCount,
            $"{context}: SAME candidate count differs, legacy={expected.SameCurrentTSpinCount}, persistent={actual.Result.SameCurrentTSpinCount}.");
        var expectedTop = new FirstMoveAggregator().Aggregate(session.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path)).TakeTop(5);
        Require(expectedTop.Select(move => (move.Key, move.Rank)).SequenceEqual(actual.Result.TopCandidates.Select(move => (move.Key, move.Rank))),
            $"{context}: bounded retention changed exact distinct-first-move Top 5.");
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
