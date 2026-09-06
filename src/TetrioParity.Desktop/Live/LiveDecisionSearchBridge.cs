using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Planning;
using TetrioParity.Tracking;

namespace TetrioParity.Desktop.Live;

public sealed record LiveDecisionContext(PersistentSearchOptions Options, int MaxTotalPieces,
    long BoardRevision, int SpinCandidateCount, int? AxisColumn, long LastNextAtTicks,
    AuthoritativeSearchLock? LastLockBoundary, long SessionId);

/// <summary>Builds search requests and exact lock evidence from application facts, never controls.</summary>
public static class LiveDecisionSearchBridge
{
    public static DecisionAnalysisRequest CreateRequest(BoardSnapshot committedBoard, BoardTrackerSnapshot tracker, CausalPieceFlowSnapshot? flow, LiveDecisionContext context)
    {
        var executionOptions = context.Options;
        var held = flow is null ? tracker.HeldPiece : flow.Held;
        var holdUnknown = flow?.HoldUnknown ?? tracker.HoldContainsUnknownPiece;
        var holdKnowledge = holdUnknown
            ? DecisionHoldKnowledge.Unknown
            : held is null
                ? DecisionHoldKnowledge.KnownEmpty
                : DecisionHoldKnowledge.KnownPiece;
        return new DecisionAnalysisRequest(
            committedBoard,
            flow is null ? tracker.CurrentPieceKind : flow.Current,
            flow?.Next ?? tracker.NextQueue,
            holdKnowledge,
            ResolveDecisionHeldPiece(holdKnowledge, held),
            flow?.HoldAvailable ?? tracker.HoldAvailable,
            context.MaxTotalPieces,
            Math.Max(0, context.BoardRevision),
            Math.Max(tracker.TimestampTicks, flow?.LastNextAtTicks ?? long.MinValue),
            context.SpinCandidateCount,
            knownEventAxisColumn: context.AxisColumn,
            timeLimit: executionOptions.Slice.TimeQuantum,
            structuralBudget: DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget with
            {
                MaxVisitedStates =
                    executionOptions.Slice.StructuralStateQuantum,
                MaxResults =
                    executionOptions.Slice.StructuralResultQuantum,
            },
            sourceNextTimestampTicks: context.LastNextAtTicks,
            persistentSearchOptions: executionOptions,
            authoritativeLock: context.LastLockBoundary,
            sourceSessionId: context.SessionId);
    }

    public static AuthoritativeSearchLock? CreateLockBoundary(BoardCommitResult commit)
    {
        if (!commit.IsCommitted || commit.Board is null || commit.Outcome is not
            (BoardCommitOutcome.ConfirmedPrediction or BoardCommitOutcome.AcceptedLegalRecovery) ||
            commit.PlacementCount != 1 || commit.GarbageRowsAdded != 0 || commit.ClearedRowsBeforeCollapse.Count != 0)
            return null;
        var transitions = commit.PlacementTransitions.Count > 0 ? commit.PlacementTransitions :
            commit.PlacementTransition is { } only ? new[] { only } : [];
        if (transitions.Count == 0) return null;
        var first = transitions[0];
        if (first.BeforeBoard.Width != SearchBitboard.Width || first.BeforeBoard.Height != SearchBitboard.Height ||
            first.AfterBoard.Width != SearchBitboard.Width || first.AfterBoard.Height != SearchBitboard.Height)
            return null; // An absent hidden band is never padded into reroot evidence.
        var cells = SearchBitboard.Empty;
        foreach (var cell in first.PlacedCells)
        {
            if ((uint)cell.X >= SearchBitboard.Width || (uint)cell.Y >= SearchBitboard.Height) return null;
            cells = cells.WithCell(cell.X, cell.Y);
        }
        if (cells.OccupiedCount != 4) return null;
        var before = SearchBoard.FromBoardSnapshot(first.BeforeBoard);
        var after = SearchBoard.FromBoardSnapshot(first.AfterBoard);
        if (commit.Board.Width != SearchBitboard.Width || commit.Board.Height != SearchBitboard.Height ||
            after != SearchBoard.FromBoardSnapshot(commit.Board) || transitions.Any(transition =>
            transition.Piece != first.Piece || transition.ClearedRows.Count != 0 ||
            transition.BeforeBoard.Width != SearchBitboard.Width || transition.BeforeBoard.Height != SearchBitboard.Height ||
            transition.AfterBoard.Width != SearchBitboard.Width || transition.AfterBoard.Height != SearchBitboard.Height ||
            SearchBoard.FromBoardSnapshot(transition.BeforeBoard) != before ||
            SearchBoard.FromBoardSnapshot(transition.AfterBoard) != after ||
            !transition.PlacedCells.ToHashSet().SetEquals(first.PlacedCells))) return null;
        var pose = first.PoseEvidence;
        if (transitions.Any(transition => transition.PoseEvidence is not { } other || pose is null ||
            other.Rotation != pose.Rotation || other.OriginX != pose.OriginX || other.OriginY != pose.OriginY)) pose = null;
        return new AuthoritativeSearchLock(before, after, first.Piece, cells, HoldAction: null, pose,
            commit.SessionId, commit.ParentBoardRevision, commit.BoardRevision, commit.Generation,
            commit.VisualTimestampTicks);
    }

    private static CellKind? ResolveDecisionHeldPiece(
        DecisionHoldKnowledge holdKnowledge,
        CellKind? heldPiece) =>
        holdKnowledge == DecisionHoldKnowledge.KnownPiece
            ? heldPiece
            : null;

}
