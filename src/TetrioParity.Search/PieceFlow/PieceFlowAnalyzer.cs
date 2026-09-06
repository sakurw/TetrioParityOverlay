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
        var guardedTerminalPlans = new List<PieceFlowPlan>();
        var incompleteReasons = new HashSet<PieceFlowCompleteness>();
        var expansionCache = new Dictionary<PieceFlowState, PieceFlowTransitions.StateExpansion>();

        while (frontier.Count != 0)
        {
            var nextFrontier = new List<SearchNode>();
            foreach (var node in frontier)
            {
                if (!expansionCache.TryGetValue(node.State, out var expansion))
                {
                    expansion = PieceFlowTransitions.Expand(node.State, input.NextQueue);
                    expansionCache.Add(node.State, expansion);
                }

                if (expansion.HoldUnknown)
                {
                    incompleteReasons.Add(PieceFlowCompleteness.UnknownHold);
                }

                // A known terminal remains a valid candidate, but an unknown
                // alternative HOLD action prevents a full-scope coverage proof.
                if (expansion.QueueSuffixMissing)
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

                    if (!PieceFlowTransitions.TryAdvanceAfterLock(node.State, action, input.NextQueue, out var nextState))
                    {
                        incompleteReasons.Add(PieceFlowCompleteness.UnknownQueueSuffix);
                        if (TerminalPrerequisiteRules.CanAppendAfterLock(node.State, action, input.NextQueue))
                        {
                            var terminalTurns = new PieceTurn[turns.Length + 1];
                            turns.CopyTo(terminalTurns, 0);
                            terminalTurns[^1] = new PieceTurn(lockedCount, CellKind.T, PieceFlowHoldAction.SwapKnownPiece);
                            guardedTerminalPlans.Add(new(terminalTurns, lockedCount,
                                PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT));
                        }
                        continue;
                    }

                    nextFrontier.Add(new SearchNode(nextState, turns));
                }
            }

            frontier = nextFrontier;
        }

        // A guarded terminal belongs to the NEXT depth, but creates no unknown
        // PieceFlowState or further frontier. Stable ordering preserves existing
        // ordinary plans and emits all candidates in increasing lock count.
        if (guardedTerminalPlans.Count != 0)
            plans = plans.Concat(guardedTerminalPlans).OrderBy(plan => plan.TotalPieceCount).ToList();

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

    private sealed record SearchNode(PieceFlowState State, PieceTurn[] Turns);
}
