using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

internal static class ExactShallowIntegrationTests
{
    internal static void Register(Action<string, Action> run)
    {
        foreach (var objective in Enum.GetValues<SearchObjective>())
            run($"one-shot N2 retains full finite movement scope for objective {objective}", () => FullScope(objective));
        run("ranking instrumentation does not disable full finite N2 scope", Instrumented);
        run("one-shot N2 budget and unknown HOLD alternatives cannot certify scope", Incomplete);
    }

    private static GoalDirectedSearchRequest Request(SearchObjective objective, PieceFlowInput? flow = null,
        SearchBudget? budget = null)
    {
        var scenario = AnytimeBenchmarkCorpus.Create().Single(item => item.Id == "rare-tst");
        return new(scenario.Board, flow ?? scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 2),
            new TopKSearchOptions(AllowParityMaxTieSubsetStop: false, EnableLayerBoundaryTopKCertification: false),
            budget ?? new SearchBudget(2_000_000, 100_000, 100), objective: objective);
    }

    private static void FullScope(SearchObjective objective)
    {
        var request = Request(objective);
        var expected = TwoPieceExactOracle.Enumerate(request);
        var result = new GoalDirectedTSpinSearch().Search(request);
        var top = new FirstMoveAggregator().Aggregate(expected.Values).TakeTop(5);
        Require(result.Completeness == SearchCompleteness.CompleteAutoScope && result.TwoPiece is { IsComplete: true } &&
            result.TwoPiece.EmittedCandidates == expected.Count, $"{objective}: full N2 movement scope was not exhausted.");
        Require(top.Select(move => (move.Key, move.Rank)).SequenceEqual(result.TopCandidates.Select(move => (move.Key, move.Rank))),
            $"{objective}: Core oracle and one-shot first-move Top 5 differ.");
        Require(result.TopCandidates.Any(move => move.Rank.LineClearCount == 3), "The non-strict kicked TST was lost.");
    }

    private static void Instrumented()
    {
        var request = Request(SearchObjective.ExhaustiveInScope);
        var expected = TwoPieceExactOracle.Enumerate(request);
        var recording = new Recording();
        var result = new GoalDirectedTSpinSearch(aggregator: recording).Search(request);
        Require(result.TwoPiece is { IsComplete: true } && expected.Keys.ToHashSet().SetEquals(recording.Paths.Keys),
            "Injecting a read-only aggregator silently switched back to structural N2.");
        foreach (var (key, path) in expected)
            Require(path.Rank == recording.Paths[key], $"Instrumented rank differs: {key}.");
    }

    private static void Incomplete()
    {
        foreach (var objective in Enum.GetValues<SearchObjective>())
        {
            var limited = new GoalDirectedTSpinSearch().Search(Request(objective, budget: new SearchBudget(1, 1, 1)));
            Require(limited.Completeness == SearchCompleteness.NodeLimitReached && limited.TwoPiece is { IsComplete: false } &&
                limited.IsProvisional && !limited.IsTopFiveCertified && !limited.IsBestCertified, "One work item completed all N2.");
            var unknown = new GoalDirectedTSpinSearch().Search(Request(objective,
                new PieceFlowInput(CellKind.O, [CellKind.T], holdAvailable: false)));
            Require(unknown.Completeness == SearchCompleteness.UnknownQueueSuffix &&
                unknown.TwoPiece is { KnownPlansExhausted: true, IsComplete: false } && unknown.TopCandidates.Count > 0 &&
                unknown.IsProvisional, "Known N2 candidates either disappeared or hid an unknown terminal HOLD alternative.");
        }
    }

    private sealed class Recording : IFirstMoveAggregator
    {
        internal Dictionary<string, ParityRank> Paths { get; } = [];
        public FirstMoveAggregationResult Aggregate(IEnumerable<RankedTerminalPath> paths)
        {
            var copy = paths.ToArray();
            foreach (var path in copy) Paths[path.GameplayPathKey] = path.Rank;
            return new FirstMoveAggregator().Aggregate(copy);
        }
    }
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
