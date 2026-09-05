using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class DiscoveryWorkTests
{
    public static void Register(Action<string, Action> run)
    {
        run("scheduled discovery preserves strict legacy first-move sets for N1 and N2", SmallScopeRegression);
        run("real scheduled work reaches all available depths despite tiny state slices", RealDepthCoverage);
        run("goal generation exposes resumable progress without changing exact goals", ProgressiveGoals);
        run("one-result structural quota still verifies its boundary construction", BoundaryResultIsVerified);
    }

    private static void SmallScopeRegression()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "####.#####", "####.#####", "####.#####"));
        var flow = new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece, CellKind.T);
        for (var maximum = 1; maximum <= 2; maximum++)
        {
            GoalDirectedSearchRequest Request(SearchObjective objective) => new(board, flow,
                MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
                new TSpinSearchOptions(MaxTotalPieces: maximum),
                structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 50_000), objective: objective);
            var legacy = new GoalDirectedTSpinSearch().Search(Request(SearchObjective.ExhaustiveInScope));
            var scheduled = new GoalDirectedTSpinSearch().Search(Request(SearchObjective.CandidateDiscovery));
            Require(legacy.Completeness == SearchCompleteness.CompleteAutoScope &&
                scheduled.Completeness == SearchCompleteness.CompleteAutoScope, "Small scope did not exhaust.");
            Require(legacy.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))
                .SequenceEqual(scheduled.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))),
                $"N={maximum}: scheduled first-move/rank/path counts differ from strict legacy.");
        }
    }

    private static void RealDepthCoverage()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("###....###", "##......##"));
        var flow = new PieceFlowInput(CellKind.I, Enumerable.Repeat(CellKind.O, 9), HoldKnowledge.KnownPiece, CellKind.T);
        var request = new GoalDirectedSearchRequest(board, flow, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 7));
        var analysis = new PieceFlowAnalyzer().Analyze(flow, 7);
        using var work = new GoalDirectedDiscoveryWork(request, analysis);
        var pool = new CandidatePool();
        var keys = new HashSet<string>(StringComparer.Ordinal);
        var expectedDepths = analysis.Plans.Where(plan => plan.TotalPieceCount > 1)
            .Select(plan => plan.TotalPieceCount).Distinct().Order().ToArray();
        for (var sliceIndex = 0; sliceIndex < 20; sliceIndex++)
        {
            work.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 1, 1, 1), pool, keys);
            var visited = work.Scheduler.BucketMetrics.Where(metric => metric.Quanta > 0)
                .Select(metric => metric.Key.TotalPieceCount).Distinct().Order().ToArray();
            if (visited.SequenceEqual(expectedDepths)) break;
        }
        var observed = work.Scheduler.BucketMetrics.Where(metric => metric.Quanta > 0)
            .Select(metric => metric.Key.TotalPieceCount).Distinct().Order();
        Require(observed.SequenceEqual(expectedDepths), "A heavy early lane starved a deeper reachable T.");
        Require(expectedDepths.Contains(7), "The fixture did not contain a depth-seven plan.");
        Require(!work.IsComplete, "Tiny work quanta falsely completed a deep scope.");
    }

    private static void BoundaryResultIsVerified()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####.#####", "####.#####", "####.#####"));
        var flow = new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S], HoldKnowledge.KnownPiece, CellKind.T);
        var request = new GoalDirectedSearchRequest(board, flow, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 2));
        using var work = new GoalDirectedDiscoveryWork(request, new PieceFlowAnalyzer().Analyze(flow, 2));
        var slice = work.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(10), long.MaxValue, 1, long.MaxValue),
            new CandidatePool(), new HashSet<string>(StringComparer.Ordinal));
        Require(slice.StructuralResults == 1 && slice.OrderedVerifications == 1,
            "The structural quota discarded a generated candidate before exact ordering.");
        Require(!work.IsComplete, "A result quota was reported as exhaustive completion.");
        Require(work.LayerMetrics.All(layer => !layer.Completed), "Unvisited clear classes falsely completed a layer.");
    }

    private static void ProgressiveGoals()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.T], [1]);
        var generator = new TerminalTGoalGenerator();
        var steps = generator.GenerateProgressively(fixture.Board, fixture.Goal.PieceFlowPlan,
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins, 1).ToArray();
        var direct = generator.GenerateForClearCount(fixture.Board, fixture.Goal.PieceFlowPlan,
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins, 1, CancellationToken.None).ToArray();
        Require(steps.Any(step => step is null), "No generator yield boundary was exposed.");
        Require(direct.Length > 0, "The generator fixture contains no goals.");
        static object Key(TSpinGoal goal) => (goal.RequiredOccupied, goal.RequiredEmpty,
            goal.TerminalT.Rotation, goal.TerminalT.OriginX, goal.TerminalT.OriginY,
            string.Join(',', goal.TargetClearRows), goal.Envelope);
        Require(steps.OfType<TSpinGoal>().Select(Key).SequenceEqual(direct.Select(Key)), "Progress boundaries changed goal enumeration.");
    }

    private static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }
}
