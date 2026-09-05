using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>
/// A one-lock T-spin is a movement-graph query, not a construction problem.
/// No fixed-well, structural node, memo, or unseen NEXT suffix is required.
/// </summary>
internal static class ImmediateTSpinLayer
{
    internal static IReadOnlyList<PieceFlowHoldAction> Actions(PieceFlowInput flow)
    {
        var actions = new List<PieceFlowHoldAction>(2);
        if (flow.CurrentPiece == CellKind.T) actions.Add(PieceFlowHoldAction.None);
        if (!flow.HoldAvailable) return actions;
        if (flow.HoldKnowledge == HoldKnowledge.KnownPiece && flow.HeldPiece == CellKind.T)
            actions.Add(PieceFlowHoldAction.SwapKnownPiece);
        if (flow.HoldKnowledge == HoldKnowledge.KnownEmpty && flow.NextQueue.FirstOrDefault() == CellKind.T)
            actions.Add(PieceFlowHoldAction.StoreCurrentAndTakeNext);
        return actions;
    }

    internal static IEnumerable<RankedTerminalPath> Rank(
        GoalDirectedSearchRequest request, SameCurrentTSpinSearchResult reachable,
        IReadOnlyList<PieceFlowHoldAction> actions, CancellationToken cancellationToken)
    {
        var evaluator = new OrderedParityEvaluator();
        foreach (var candidate in reachable.Candidates.OrderByDescending(candidate => candidate.ActualClearCount))
        foreach (var action in actions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var poseMask = SearchBitboard.Empty;
            foreach (var cell in candidate.Pose.Cells) poseMask = poseMask.WithCell(cell.X, cell.Y);
            var lines = SearchBitboard.Empty;
            foreach (var row in candidate.Simulation.ClearedRows)
                for (var x = 0; x < SearchBitboard.Width; x++) lines = lines.WithCell(x, row);
            // This goal is a description of an already simulated legal lock,
            // not a hypothesis requiring a structural reconstruction.
            var required = lines & request.InitialBoard.Occupancy;
            var core = new TSpinGoalCore(candidate.Pose, candidate.Simulation.ClearedRows,
                required, required, poseMask, SearchBitboard.Empty, lines | poseMask);
            var plan = new PieceFlowPlan([new PieceTurn(0, CellKind.T, action)], 0);
            var goal = new TSpinGoal(core,
                new AutoConstructionEnvelope(0, SearchBitboard.Width,
                    Math.Min(core.FillBottom, candidate.Pose.Cells.Min(cell => cell.Y)),
                    Math.Max(core.FillTopExclusive, candidate.Pose.Cells.Max(cell => cell.Y) + 1)),
                plan, 0, lowerBandAxisColumn: null);
            var construction = new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal, goal,
                [new OrderedPlacementStep(0, action, candidate.Pose, null)], request.InitialBoard,
                candidate.Routes.Select(route => new OrderedTSpinRoute(route.FinalRotationEdge, route.SpinRuleResult)),
                candidate.Simulation);
            yield return evaluator.Evaluate(construction, request.KnownEventAxisColumn)
                .WithProvenance(CandidateProvenance.SameCurrentExact);
        }
    }
}
