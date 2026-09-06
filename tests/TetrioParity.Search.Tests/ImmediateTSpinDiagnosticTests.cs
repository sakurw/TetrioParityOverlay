using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;

internal static class ImmediateTSpinDiagnosticTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("immediate diagnostics preserve Core BFS stage counts for every supply source", AllSources);
        run("immediate diagnostics distinguish unknown alternatives from known terminal proofs", UnknownScope);
        run("immediate diagnostics agree between persistent and one-shot publication", PersistentProjection);
        run("immediate diagnostics without a T source report an exhausted empty scope", NoSource);
        run("immediate diagnostics never mark unsupported movement or spin as complete", Unsupported);
        foreach (var scenario in AnytimeBenchmarkCorpus.Create().Where(item => item.Flow.CurrentPiece == CellKind.T))
            run($"immediate stage funnel equals independent Core oracle: {scenario.Id}", () => CheckCore(scenario));
    }

    private static SearchBoard Ready => AnytimeBenchmarkCorpus.Create().Single(item => item.Id == "one-parking").Board;
    private static GoalDirectedSearchRequest Request(PieceFlowInput flow, SearchBoard? board = null) => new(
        board ?? Ready, flow, MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: 1));

    private static void AllSources()
    {
        var cases = new[]
        {
            (new PieceFlowInput(CellKind.T, [], holdAvailable: false), PieceFlowHoldAction.None),
            (new PieceFlowInput(CellKind.I, [], HoldKnowledge.KnownPiece, CellKind.T), PieceFlowHoldAction.SwapKnownPiece),
            (new PieceFlowInput(CellKind.I, [CellKind.T]), PieceFlowHoldAction.StoreCurrentAndTakeNext),
        };
        var expected = CoreStages(Ready, MovementRuleProfile.TetrioSrsPlus);
        foreach (var (flow, action) in cases)
        {
            var result = new GoalDirectedTSpinSearch().Search(Request(flow));
            Require(result.Immediate.IsComplete && result.Immediate.SourcePlans == 1, $"{action}: scope incomplete.");
            var source = result.Immediate.Sources.Single();
            Require(source.Source == action && source.Stages == Sum(expected.Values), $"{action}: stage mismatch.");
            Require(source.CandidateRetained > 0 && source.CandidateRetained <= source.Stages!.ParityEvaluated,
                $"{action}: retained count did not reconcile.");
            Require(source.CandidateDisplayed == result.TopCandidates.Count && source.CandidateDisplayed <= 5,
                $"{action}: displayed count did not reconcile.");
            Require(source.ByClearCount.Single(item => item.ClearCount == 2).CandidateDisplayed > 0,
                $"{action}: immediate TSD disappeared.");
            Require(result.Immediate.Describe().Contains($"{action}:plans=1,locks="), "Structured detail missing source.");
        }
        var both = new GoalDirectedTSpinSearch().Search(Request(new(CellKind.T, [], HoldKnowledge.KnownPiece, CellKind.T)));
        Require(both.Immediate.SourcePlans == 2 && both.Immediate.Sources.All(source => source.Stages == Sum(expected.Values)),
            "Equivalent geometry must retain both logical HOLD actions without inventing per-source work.");
    }

    private static void UnknownScope()
    {
        foreach (var flow in new[] { new PieceFlowInput(CellKind.T, []),
            new PieceFlowInput(CellKind.T, [], HoldKnowledge.Unknown),
            new PieceFlowInput(null, [], HoldKnowledge.KnownPiece, CellKind.T) })
        {
            var result = new GoalDirectedTSpinSearch().Search(Request(flow));
            Require(!result.Immediate.IsComplete && result.TopCandidates.Count > 0,
                "Unknown alternative either erased a known immediate T or falsely certified scope.");
            Require(result.Completeness is SearchCompleteness.UnknownQueueSuffix or SearchCompleteness.UnknownHold or
                SearchCompleteness.UnknownCurrentPiece, $"Wrong unknown-scope status: {result.Completeness}.");
        }
    }

    private static void PersistentProjection()
    {
        var request = Request(new(CellKind.I, [CellKind.T]));
        var expected = new GoalDirectedTSpinSearch().Search(request);
        using var session = new PersistentTSpinSearchSession(request);
        var actual = session.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 100, 100, 100));
        Require(actual.Result.Immediate.Describe() == expected.Immediate.Describe() &&
            actual.Metrics.Immediate.Describe() == expected.Immediate.Describe(), "Session/source projection differs.");
    }

    private static void NoSource()
    {
        var result = new GoalDirectedTSpinSearch().Search(Request(new(CellKind.I, [], holdAvailable: false)));
        Require(result.Immediate.IsComplete && result.Immediate.SourcePlans == 0 && result.TopCandidates.Count == 0,
            "A complete no-T scope was confused with an unstarted or unknown scope.");
    }

    private static void CheckCore(AnytimeScenario scenario)
    {
        var rules = AnytimeBenchmarkCorpus.Movement(scenario);
        var expected = CoreStages(scenario.Board, rules);
        var actual = new SameCurrentTSpinSearch().Search(scenario.Board, rules, SpinRuleProfile.TetrioAllMiniPlus);
        Require(actual.IsComplete && actual.StageCounters == Sum(expected.Values), "Global funnel differs from Core.");
        Require(expected.Count == actual.ClearStageCounters.Count && actual.ClearStageCounters.All(item =>
            expected[item.ClearCount] == item.Stages), "Clear-class funnel differs from actual Core line collapse.");
    }

    private static void Unsupported()
    {
        var generic = new MovementRuleProfile("generic", MovementRuleProfile.TetrioSrsPlus.KickProvider);
        var invalidSpin = new SpinRuleProfile("invalid", (SpinRecognitionRule)255, MiniPolicy.FrontCorners);
        foreach (var (movement, spin, reason) in new[] {
            (generic, SpinRuleProfile.TetrioAllMiniPlus, SearchCompleteness.UnsupportedMovementRules),
            (MovementRuleProfile.TetrioSrsPlus, invalidSpin, SearchCompleteness.UnsupportedSpinRules) })
        {
            var raw = new SameCurrentTSpinSearch().Search(Ready, movement, spin);
            Require(!raw.IsComplete && raw.Candidates.Count == 0 && raw.StageCounters == new TSpinStageCounters(),
                "Unsupported rules produced an exhausted finite search claim.");
            var request = new GoalDirectedSearchRequest(Ready, new PieceFlowInput(CellKind.T, [], holdAvailable: false),
                movement, spin, new TSpinSearchOptions(MaxTotalPieces: 2));
            var result = new GoalDirectedTSpinSearch().Search(request);
            Require(result.Completeness == reason && !result.Immediate.IsComplete && result.TwoPiece is null,
                "Unsupported one-shot request created an exact shallow layer.");
            using var session = new PersistentTSpinSearchSession(request);
            var snapshot = session.Advance(new(TimeSpan.FromSeconds(1), 100, 100, 100));
            Require(snapshot.Result.Completeness == reason && !snapshot.Result.Immediate.IsComplete &&
                snapshot.Result.TwoPiece is null, "Unsupported persistent request created an exact shallow layer.");
        }
    }

    private static Dictionary<int, TSpinStageCounters> CoreStages(SearchBoard board, MovementRuleProfile rules)
    {
        var before = board.ToBoardSnapshot();
        var locks = new ReachableLockEnumerator().Enumerate(before, CellKind.T, rules);
        var stages = new Dictionary<int, TSpinStageCounters>();
        foreach (var item in locks.Locks)
        {
            var simulation = new LockedPlacementSimulator().Simulate(before, CellKind.T,
                item.Pose.Cells.Select(cell => (GridPoint)cell).ToArray());
            Require(simulation.IsValid, "Core BFS returned an invalid lock.");
            var spin = item.RotationEndEdges.Any(edge => new TSpinRuleEvaluator().Evaluate(new TSpinEvaluationRequest(
                before, item.Pose, true, SpinRuleProfile.TetrioAllMiniPlus, edge.KickEvidence)).IsSpin);
            var clear = spin && simulation.ClearedRows.Count is >= 1 and <= 3;
            var previous = stages.GetValueOrDefault(simulation.ClearedRows.Count) ?? new();
            stages[simulation.ClearedRows.Count] = new(previous.ReachableLocks + 1,
                previous.RotationEndedLocks + (item.CanEndWithRotation ? 1 : 0), previous.SpinValid + (spin ? 1 : 0),
                previous.ClearValid + (clear ? 1 : 0), previous.ParityEvaluated + (clear ? 1 : 0));
        }
        return stages;
    }

    private static TSpinStageCounters Sum(IEnumerable<TSpinStageCounters> values) => values.Aggregate(new TSpinStageCounters(),
        (sum, item) => new(sum.ReachableLocks + item.ReachableLocks, sum.RotationEndedLocks + item.RotationEndedLocks,
            sum.SpinValid + item.SpinValid, sum.ClearValid + item.ClearValid, sum.ParityEvaluated + item.ParityEvaluated));
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
