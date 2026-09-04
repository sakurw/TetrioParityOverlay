using TetrioParity.Core.Domain;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.PieceFlow;

public interface IPieceFlowAnalyzer
{
    PieceFlowAnalysis Analyze(PieceFlowInput input, int maxTotalPieces);
}

/// <summary>
/// Enumerates exact CURRENT/NEXT/HOLD plans without inventing an unknown piece.
/// Plans are emitted in increasing total-piece order, with no-HOLD before HOLD.
/// </summary>
public sealed class PieceFlowAnalyzer : IPieceFlowAnalyzer
{
    public PieceFlowAnalysis Analyze(PieceFlowInput input, int maxTotalPieces)
    {
        ArgumentNullException.ThrowIfNull(input);
        _ = new TSpinSearchOptions(MaxTotalPieces: maxTotalPieces).Validate();

        if (input.CurrentPiece is null)
        {
            return new PieceFlowAnalysis(
                [],
                PieceFlowAnalysisStatus.Incomplete,
                [PieceFlowCompleteness.UnknownCurrentPiece]);
        }

        var initialState = new PieceFlowState(
            input.CurrentPiece.Value,
            NextIndex: 0,
            input.HeldPiece,
            input.HoldKnowledge,
            input.HoldAvailable,
            LockedPieceCount: 0);
        var frontier = new List<SearchNode> { new(initialState, []) };
        var plans = new List<PieceFlowPlan>();
        var incompleteReasons = new HashSet<PieceFlowCompleteness>();
        var expansionCache = new Dictionary<PieceFlowState, StateExpansion>();

        while (frontier.Count != 0)
        {
            var nextFrontier = new List<SearchNode>();
            foreach (var node in frontier)
            {
                if (!expansionCache.TryGetValue(node.State, out var expansion))
                {
                    expansion = Expand(node.State, input.NextQueue);
                    expansionCache.Add(node.State, expansion);
                }

                if (expansion.HoldUnknown)
                {
                    incompleteReasons.Add(PieceFlowCompleteness.UnknownHold);
                }

                // Once an exact action already places the target T, an unavailable
                // NEXT used only by an alternative empty-HOLD action cannot weaken
                // that terminal plan. Deeper continuation still reports a missing
                // suffix below when the requested layer actually needs it.
                if (expansion.QueueSuffixMissing &&
                    !expansion.Actions.Any(static action => action.Piece == CellKind.T))
                {
                    incompleteReasons.Add(PieceFlowCompleteness.UnknownQueueSuffix);
                }

                foreach (var action in expansion.Actions)
                {
                    var turnIndex = node.State.LockedPieceCount;
                    var turns = new PieceTurn[node.Turns.Length + 1];
                    node.Turns.CopyTo(turns, 0);
                    turns[^1] = new PieceTurn(turnIndex, action.Piece, action.HoldAction);

                    if (action.Piece == CellKind.T)
                    {
                        plans.Add(new PieceFlowPlan(turns, turnIndex));
                    }

                    var lockedCount = turnIndex + 1;
                    if (lockedCount >= maxTotalPieces)
                    {
                        continue;
                    }

                    if (action.NextIndexAfterHold >= input.NextQueue.Count)
                    {
                        incompleteReasons.Add(PieceFlowCompleteness.UnknownQueueSuffix);
                        continue;
                    }

                    var nextState = new PieceFlowState(
                        input.NextQueue[action.NextIndexAfterHold],
                        action.NextIndexAfterHold + 1,
                        action.HeldPieceAfter,
                        action.HoldKnowledgeAfter,
                        HoldAvailable: true,
                        LockedPieceCount: lockedCount);
                    nextFrontier.Add(new SearchNode(nextState, turns));
                }
            }

            frontier = nextFrontier;
        }

        if (incompleteReasons.Count != 0)
        {
            return new PieceFlowAnalysis(plans, PieceFlowAnalysisStatus.Incomplete, incompleteReasons);
        }

        return new PieceFlowAnalysis(
            plans,
            plans.Count == 0
                ? PieceFlowAnalysisStatus.NoReachableTargetT
                : PieceFlowAnalysisStatus.Complete);
    }

    private static StateExpansion Expand(PieceFlowState state, IReadOnlyList<CellKind> nextQueue)
    {
        var actions = new List<PlacementAction>(capacity: 2)
        {
            new(
                state.Current,
                PieceFlowHoldAction.None,
                state.NextIndex,
                state.HeldPiece,
                state.HoldKnowledge),
        };
        var holdUnknown = false;
        var queueSuffixMissing = false;

        if (!state.HoldAvailable)
        {
            return new StateExpansion(actions.ToArray(), holdUnknown, queueSuffixMissing);
        }

        switch (state.HoldKnowledge)
        {
            case HoldKnowledge.KnownPiece:
                actions.Add(new PlacementAction(
                    state.HeldPiece!.Value,
                    PieceFlowHoldAction.SwapKnownPiece,
                    state.NextIndex,
                    state.Current,
                    HoldKnowledge.KnownPiece));
                break;

            case HoldKnowledge.KnownEmpty:
                if (state.NextIndex < nextQueue.Count)
                {
                    actions.Add(new PlacementAction(
                        nextQueue[state.NextIndex],
                        PieceFlowHoldAction.StoreCurrentAndTakeNext,
                        state.NextIndex + 1,
                        state.Current,
                        HoldKnowledge.KnownPiece));
                }
                else
                {
                    queueSuffixMissing = true;
                }

                break;

            case HoldKnowledge.Unknown:
                holdUnknown = true;
                break;
        }

        return new StateExpansion(actions.ToArray(), holdUnknown, queueSuffixMissing);
    }

    private sealed record SearchNode(PieceFlowState State, PieceTurn[] Turns);

    private readonly record struct PlacementAction(
        CellKind Piece,
        PieceFlowHoldAction HoldAction,
        int NextIndexAfterHold,
        CellKind? HeldPieceAfter,
        HoldKnowledge HoldKnowledgeAfter);

    private readonly record struct StateExpansion(
        IReadOnlyList<PlacementAction> Actions,
        bool HoldUnknown,
        bool QueueSuffixMissing);
}
