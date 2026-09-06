using TetrioParity.Core.Domain;
using TetrioParity.Desktop.Diagnostics;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Planning;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Live;

public sealed record LiveDecisionContext(PersistentSearchOptions Options, int MaxTotalPieces,
    long BoardRevision, int SpinCandidateCount, int? AxisColumn, long LastNextAtTicks,
    AuthoritativeSearchLock? LastLockBoundary, long SessionId);

/// <summary>Builds search requests and exact lock evidence from application facts, never controls.</summary>
public sealed class LiveDecisionSearchBridge
{
    private readonly LiveAnalysisRuntime _state;
    private readonly Func<LiveSearchConfiguration> _settings;
    private readonly Action _publish;

    internal LiveDecisionSearchBridge(LiveAnalysisRuntime state, Func<LiveSearchConfiguration> settings, Action publish)
    { _state = state; _settings = settings; _publish = publish; }
    internal void ScheduleDecisionAnalysis()
    {
        if (_state.DecisionCoordinator is not { } coordinator ||
            _state.Snapshot is null ||
            _state.BoardTracker is null ||
            _state.BoardCommitGate?.CommittedBoard is not { } committedBoard)
        {
            return;
        }

        var tracker = _state.BoardTracker.Snapshot;
        var flow = _state.PieceFlowHistory?.Snapshot;
        if (flow is not null && (flow.UnresolvedHoldTransactions.Count > 0 || !flow.HoldAvailabilityKnown ||
            flow.HoldUnknown || flow.Current is null || flow.AwaitingNext ||
            flow.EpochPhase is GameEpochPhase.OutsideGame or GameEpochPhase.Recovering))
        {
            var reason = flow.UnresolvedHoldTransactions.Count > 0 ? "HOLD確認待ち / 入力意図を画像・ロックと照合中" :
                flow.Current is null ? "CURRENT確認待ち" : flow.HoldUnknown || !flow.HoldAvailabilityKnown ?
                    "HOLD確認待ち" : flow.AwaitingNext ? "配置後のNEXT・確定ロック待ち" : "新epochの初期画像待ち";
            InvalidateDecisionAnalysis(reason, flow.TimestampTicks, preserveForReroot: !_state.HistoryReseedPending);
            return;
        }
        _state.LastDecisionLockBoundary = ReconcileLockAction(_state.LastDecisionLockBoundary, flow);
        if (_state.BoardCommitGate.PendingCount > 0 ||
            _state.HistoryReseedPending ||
            (flow is not null ? flow.LastLockAtTicks > _state.LastCommittedBoardAtTicks :
                _state.Snapshot.SyncState == SyncState.Recovering ||
                !tracker.HasAuthoritativeBoard || tracker.SyncState == TrackerSyncState.Recovering))
        {
            InvalidateDecisionAnalysis("確定した盤面履歴を待機中", tracker.TimestampTicks,
                preserveForReroot: !_state.HistoryReseedPending);
            return;
        }

        var request = CreateDecisionAnalysisRequest(committedBoard, tracker);
        var pending = coordinator.Submit(request);
        _state.Snapshot = _state.Snapshot with { CurrentDecisionAnalysis = pending };
        _publish();
        DiagnosticLog.Info(
            $"DECISION queued context={pending.ContextId} revision={tracker.Revision} " +
            $"current={request.CurrentPiece?.ToString() ?? "unknown"} " +
            $"hold={request.HoldKnowledge} next={string.Concat(request.NextQueue)} " +
            $"max={_settings().MaxTotalPieces} flowHypotheses={flow?.HypothesisCount.ToString() ?? "legacy"}");
    }

    internal DecisionAnalysisRequest CreateDecisionAnalysisRequest(BoardSnapshot committedBoard, BoardTrackerSnapshot tracker) =>
        LiveDecisionSearchBridge.CreateRequest(committedBoard, tracker, _state.PieceFlowHistory?.Snapshot,
            new(_settings().Options, _settings().MaxTotalPieces, _state.BoardCommitGate?.CommittedVisualRevision ?? 0,
                _state.Snapshot?.CurrentSpinRecognition?.Candidates.Count ?? 0, _state.Snapshot?.AxisColumn,
                _state.LastAcceptedNextForDecisionTicks, _state.LastDecisionLockBoundary, _state.LiveVisionSessionId));

    internal void InvalidateDecisionAnalysis(string reason, long timestampTicks, bool preserveForReroot = false)
    {
        if (_state.DecisionCoordinator is not { } coordinator || _state.Snapshot is null)
        {
            return;
        }

        var revision = Math.Max(0, _state.BoardCommitGate?.CommittedVisualRevision ?? 0);
        var unavailable = coordinator.Invalidate(
            _settings().MaxTotalPieces,
            revision,
            timestampTicks,
            reason,
            preserveForReroot);
        _state.Snapshot = _state.Snapshot with { CurrentDecisionAnalysis = unavailable };
        _publish();
    }
    public static DecisionAnalysisRequest CreateRequest(BoardSnapshot committedBoard, BoardTrackerSnapshot tracker, CausalPieceFlowSnapshot? flow, LiveDecisionContext context)
    {
        var executionOptions = context.Options;
        var knownFlow = flow is not null && !flow.HoldUnknown && flow.HoldAvailabilityKnown &&
            flow.UnresolvedHoldTransactions.Count == 0 && !flow.AwaitingNext &&
            flow.EpochPhase == GameEpochPhase.Playing;
        var held = flow?.Held;
        var holdUnknown = flow?.HoldUnknown ?? true;
        var holdKnowledge = holdUnknown
            ? DecisionHoldKnowledge.Unknown
            : held is null
                ? DecisionHoldKnowledge.KnownEmpty
                : DecisionHoldKnowledge.KnownPiece;
        return new DecisionAnalysisRequest(
            committedBoard,
            knownFlow ? flow!.Current : null,
            flow?.Next ?? Array.Empty<CellKind>(),
            holdKnowledge,
            ResolveDecisionHeldPiece(holdKnowledge, held),
            flow is { HoldAvailabilityKnown: true, HoldAvailable: true },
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

    public static AuthoritativeSearchLock? CreateLockBoundary(BoardCommitResult commit, CausalPieceFlowSnapshot? flow = null)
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
        return new AuthoritativeSearchLock(before, after, first.Piece, cells,
            ResolveLockAction(flow, commit.SessionId, commit.BoardRevision, commit.VisualTimestampTicks), pose,
            commit.SessionId, commit.ParentBoardRevision, commit.BoardRevision, commit.Generation,
            commit.VisualTimestampTicks);
    }

    internal static AuthoritativeSearchLock? ReconcileLockAction(AuthoritativeSearchLock? boundary, CausalPieceFlowSnapshot? flow) =>
        boundary is null ? null : boundary with
        {
            HoldAction = ResolveLockAction(flow, boundary.SessionId, boundary.BoardRevision, boundary.TimestampTicks),
        };

    private static PieceFlowHoldAction? ResolveLockAction(CausalPieceFlowSnapshot? flow, long session, long revision, long timestamp) =>
        flow is not null && !flow.HoldUnknown && flow.HoldAvailabilityKnown && flow.SessionId == session &&
        flow.LastAuthoritativeLockRevision == revision && flow.LastAuthoritativeLockAtTicks == timestamp ?
            flow.LastLockHoldAction switch
            {
                ConfirmedHoldAction.None => PieceFlowHoldAction.None,
                ConfirmedHoldAction.StoreCurrentAndTakeNext => PieceFlowHoldAction.StoreCurrentAndTakeNext,
                ConfirmedHoldAction.SwapKnownPiece => PieceFlowHoldAction.SwapKnownPiece,
                _ => null,
            } : null;

    private static CellKind? ResolveDecisionHeldPiece(
        DecisionHoldKnowledge holdKnowledge,
        CellKind? heldPiece) =>
        holdKnowledge == DecisionHoldKnowledge.KnownPiece
            ? heldPiece
            : null;

}
