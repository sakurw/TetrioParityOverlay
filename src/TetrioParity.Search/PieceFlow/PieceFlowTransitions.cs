using TetrioParity.Core.Domain;

namespace TetrioParity.Search.PieceFlow;

/// <summary>Shared exact known CURRENT/NEXT/HOLD transitions; unknown pieces are never fabricated.</summary>
internal static class PieceFlowTransitions
{
    internal static StateExpansion Expand(PieceFlowState state, IReadOnlyList<CellKind> nextQueue)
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

    internal static bool TryAdvanceAfterLock(PieceFlowState state, PlacementAction action,
        IReadOnlyList<CellKind> nextQueue, out PieceFlowState nextState)
    {
        if (action.NextIndexAfterHold >= nextQueue.Count)
        {
            nextState = default;
            return false;
        }
        nextState = new PieceFlowState(nextQueue[action.NextIndexAfterHold], action.NextIndexAfterHold + 1,
            action.HeldPieceAfter, action.HoldKnowledgeAfter, HoldAvailable: true,
            LockedPieceCount: state.LockedPieceCount + 1);
        return true;
    }

    internal readonly record struct PlacementAction(CellKind Piece, PieceFlowHoldAction HoldAction,
        int NextIndexAfterHold, CellKind? HeldPieceAfter, HoldKnowledge HoldKnowledgeAfter);

    internal readonly record struct StateExpansion(IReadOnlyList<PlacementAction> Actions,
        bool HoldUnknown, bool QueueSuffixMissing);
}
