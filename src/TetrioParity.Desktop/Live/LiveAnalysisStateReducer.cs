using System.Diagnostics;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop.Diagnostics;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Planning;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Live;
internal sealed class LiveAnalysisStateReducer(LiveAnalysisRuntime _state, LiveDecisionSearchBridge _search, Action _publish)
{
    internal static bool HasDecisionFlowChanged(CausalPieceFlowSnapshot? before, CausalPieceFlowSnapshot? after) =>
        before is null || after is null || before.Current != after.Current || before.Held != after.Held ||
        before.HoldUnknown != after.HoldUnknown || before.HoldAvailable != after.HoldAvailable ||
        before.HoldAvailabilityKnown != after.HoldAvailabilityKnown || before.AwaitingNext != after.AwaitingNext ||
        before.LastLockAtTicks != after.LastLockAtTicks || before.GameEpoch != after.GameEpoch ||
        before.TurnId != after.TurnId || before.EpochPhase != after.EpochPhase ||
        before.LastLockHoldAction != after.LastLockHoldAction ||
        before.LastAuthoritativeLockRevision != after.LastAuthoritativeLockRevision ||
        before.UnresolvedHoldTransactions.Count != after.UnresolvedHoldTransactions.Count ||
        !before.Next.SequenceEqual(after.Next);

    internal void RefreshNextDisplay(TrackingUpdate update)
    {
        var confidence = CombinedLiveConfidence();
        _state.Snapshot = _state.Snapshot is null
            ? new AnalysisSnapshot(
                null,
                _state.LiveNextQueue,
                confidence,
                SyncState.Unsynced,
                update.Snapshot.LastInput,
                update.Snapshot.TimestampTicks)
            : _state.Snapshot with
            {
                NextQueue = _state.LiveNextQueue,
                Confidence = confidence,
                TimestampTicks = Math.Max(_state.Snapshot.TimestampTicks, update.Snapshot.TimestampTicks),
            };
        _search.ScheduleDecisionAnalysis();
        _publish();
    }

    internal void PublishKnownCurrentHint()
    {
        if (_state.PieceFlowHistory?.Snapshot is { } flow)
            _state.VisionSessionState?.PublishKnownCurrent(flow.Current, flow.TimestampTicks, _state.LiveVisionSessionId);
    }

    internal void RefreshPredictionFromFlow()
    {
        if (_state.PieceFlowHistory?.Snapshot is { } flow)
            _state.BoardTracker?.ApplyConfirmedPieceFlow(flow);
    }

    internal void PublishCommittedBoard(BoardCommitResult commit)
    {
        if (!commit.IsCommitted ||
            commit.Board is null ||
            _state.BoardTracker is null ||
            _state.ParityAnalyzer is null ||
            _state.BoardCommitGate is null)
        {
            return;
        }

        var trackerTimestamp = Math.Max(
            _state.BoardCommitGate.CommittedAtTicks,
            _state.BoardTracker.Snapshot.TimestampTicks);
        // A NoChange raw frame may refresh the gate's observation clock, but
        // must never acknowledge a new lock against the previous board.
        _state.LastCommittedBoardAtTicks = commit.VisualTimestampTicks;
        var history = _state.PieceFlowHistory;
        if (history is not null)
        {
            if (history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
                history.Snapshot.Freshness.InitialVisualAtTicks == long.MinValue &&
                commit.Outcome == BoardCommitOutcome.InitialSeed)
            {
                var initialCurrent = history.Snapshot.Current is null
                    ? commit.VisualCurrentPiece
                    : null;
                history.ConfirmInitialVisualState(commit.VisualTimestampTicks, _state.LiveVisionSessionId,
                    _state.LiveLayoutRevision, initialCurrent);
            }
            else if (commit.Outcome != BoardCommitOutcome.InitialSeed &&
                     commit.PlacementCount > 0 && commit.GarbageRowsAdded == 0)
            {
                var kinds = commit.PlacementTransitions.Select(transition => transition.Piece).Distinct().ToArray();
                var locked = commit.PlacementCount == 1 ?
                    commit.LockedPiece ?? (kinds.Length == 1 ? kinds[0] : (CellKind?)null) : null;
                history.ObserveLock(new PieceFlowLockObservation(commit.VisualTimestampTicks,
                    commit.SessionId == 0 ? _state.LiveVisionSessionId : commit.SessionId,
                    _state.LiveLayoutRevision, commit.BoardRevision, locked, commit.PlacementCount));
            }
            PublishKnownCurrentHint();
        }
        var isHistoryReseed = _state.HistoryReseedPending &&
                              commit.Outcome == BoardCommitOutcome.InitialSeed;
        // BeginBoardRecovery already invalidated unsafe flow at the boundary.
        // Fresh NEXT/input evidence acquired while waiting must not be erased
        // again by a latched reset request when the board finally commits.
        var currentFlow = _state.BoardTracker.Snapshot;
        var flowAlreadyReestablished = _state.PieceFlowHistory?.Snapshot is { } canonicalFlow &&
            (canonicalFlow.Current is not null ||
             canonicalFlow.LastAuthoritativeLockAtTicks != long.MinValue ||
             canonicalFlow.Next.Count > 0) &&
            canonicalFlow.UnresolvedHoldTransactions.Count == 0;
        var resetPieceFlow = isHistoryReseed && _state.HistoryReseedResetsPieceFlow &&
            !flowAlreadyReestablished &&
            !(currentFlow.CurrentPieceIsDeterministic &&
              currentFlow.HasMatchingNextLineage(_state.LiveNextQueue));
        _state.HistoryReseedPending = false;
        _state.HistoryReseedResetsPieceFlow = true;
        var boardUpdate = _state.BoardTracker.SeedBoard(
            commit.Board,
            trackerTimestamp,
            isHistoryReseed
                ? new BoardResyncOptions(
                    PreserveActivePiece: !resetPieceFlow,
                    ResetPieceFlow: resetPieceFlow)
                : null);
        if (resetPieceFlow && _state.LiveNextQueue.Count > 0)
        {
            boardUpdate = _state.BoardTracker.ApplyNext(new NextObservation(
                _state.LiveNextQueue,
                CombinedLiveConfidence(),
                trackerTimestamp,
                "history-resync",
                SessionId: _state.LiveVisionSessionId));
        }
        var parityEvaluation = _state.ParityAnalyzer.Evaluate(commit.Board);
        var placementAnalysis = _state.CommittedTerrainTransitionAnalyzer.AnalyzeDetailed(
            commit,
            _state.Snapshot?.BoardAxisColumn ?? _state.Snapshot?.Parity?.AxisColumn);
        var analyzedTerrainTransition = placementAnalysis.TerrainTransition;
        var committedTerrainTransition = analyzedTerrainTransition;
        var currentSpinRecognition = placementAnalysis.SpinRecognition;
        var retainedLastTSpin = false;
        if (committedTerrainTransition is null &&
            ShouldRetainLastTSpin(commit))
        {
            committedTerrainTransition =
                _state.Snapshot?.CommittedTerrainTransition;
            currentSpinRecognition =
                _state.Snapshot?.CurrentSpinRecognition ?? currentSpinRecognition;
            retainedLastTSpin = committedTerrainTransition is not null;
        }

        if (commit.LockedPiece == CellKind.T ||
            commit.PlacementTransitions.Any(static transition =>
                transition.Piece == CellKind.T) ||
            analyzedTerrainTransition is not null)
        {
            DiagnosticLog.Info(DescribeTSpinCommit(
                commit,
                analyzedTerrainTransition,
                placementAnalysis.SpinRecognition,
                retainedLastTSpin));
        }

        _state.Board = commit.Board;
        _state.Snapshot = WithLiveAnalysisContext(new AnalysisSnapshot(
            parityEvaluation.Parity,
            _state.LiveNextQueue,
            CombinedLiveConfidence(),
            SyncState.Tracking,
            boardUpdate.Snapshot.LastInput,
            trackerTimestamp)
        {
            CommittedTerrainTransition = committedTerrainTransition,
            CurrentSpinRecognition = currentSpinRecognition,
        }, parityEvaluation);
        _state.LastDecisionLockBoundary = LiveDecisionSearchBridge.CreateLockBoundary(commit, history?.Snapshot);
        _search.ScheduleDecisionAnalysis();
        var boundaryLabel = commit.Generation > 0
            ? $"G{commit.Generation}"
            : $"V{_state.BoardCommitGate.CommittedVisualRevision}";
        _state.Description = parityEvaluation.ReferenceRow is { } referenceRow
            ? $"確定盤面 {boundaryLabel} / 基準段 {referenceRow + 1}"
            : $"確定盤面 {boundaryLabel} / 基準段なし";
        _state.Status = parityEvaluation.Parity is not null
            ? "盤面確定"
            : "盤面確定 / 基準段なし";
        _publish();
    }

    internal BoardCommitResult PublishCommittedChain(BoardCommitResult first)
    {
        var current = first;
        while (true)
        {
            PublishCommittedBoard(current);
            if (_state.BoardCommitGate?.TryCommitBuffered() is not { IsCommitted: true } next)
            {
                return current;
            }

            current = next;
        }
    }

    internal void MarkLockPending(PendingBoardCommit pending, InputSignal signal)
    {
        var retainedTerrainTransition = pending.LockedPiece == CellKind.T
            ? null
            : _state.Snapshot?.CommittedTerrainTransition;
        var retainedSpinRecognition = pending.LockedPiece == CellKind.T
            ? null
            : _state.Snapshot?.CurrentSpinRecognition;
        _state.Snapshot = WithLiveAnalysisContext(new AnalysisSnapshot(
            null,
            _state.LiveNextQueue,
            CombinedLiveConfidence(),
            SyncState.Recovering,
            signal,
            signal.TimestampTicks)
        {
            CommittedTerrainTransition = retainedTerrainTransition,
            CurrentSpinRecognition = retainedSpinRecognition,
        });
        _search.InvalidateDecisionAnalysis("配置後の盤面確定待ち", signal.TimestampTicks, preserveForReroot: true);
        if (pending.LockedPiece == CellKind.T)
        {
            DiagnosticLog.Info(
                $"TSPIN pending=G{pending.Generation} " +
                $"rotation={pending.SpinEvidence?.LastSuccessfulActionWasRotation.ToString() ?? "missing"} " +
                $"kick={pending.SpinEvidence?.KickIndex?.ToString() ?? "missing"}");
        }
        _state.Description = $"固定世代 G{pending.Generation} / 画像確定待ち";
        _state.BoardPipeline = $"G{pending.Generation} 確定待ち";
        _publish();
    }

    internal static bool ShouldRetainLastTSpin(BoardCommitResult commit) =>
        commit.Outcome != BoardCommitOutcome.InitialSeed &&
        commit.Outcome != BoardCommitOutcome.HistoryLost &&
        commit.LockedPiece != CellKind.T &&
        !commit.PlacementTransitions.Any(static transition =>
            transition.Piece == CellKind.T);

    internal static string DescribeTSpinCommit(
        BoardCommitResult commit,
        TerrainTransitionTelemetry? analyzed,
        TSpinRecognitionTelemetry recognition,
        bool retainedLast) =>
        SpinRecognitionDiagnosticPresentation.CreateCommitLog(
            commit,
            analyzed,
            recognition,
            retainedLast);

    internal static (string Stage, string Reasons) DescribeLegacyTSpinDiagnostic(
        BoardCommitResult commit,
        TerrainTransitionTelemetry? analyzed)
    {
        if (analyzed is not null)
        {
            return ("TerrainTransitionEvaluated", "None");
        }

        if (commit.PlacementTransitions.Count == 0)
        {
            return ("LockBoundaryObserved", "NoPlacementProvenance");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.Piece != CellKind.T))
        {
            return ("PlacementReconstructed", "MixedCandidateKinds");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.SpinEvidence?.LastSuccessfulActionWasRotation != true))
        {
            return ("PoseResolved", "MissingRotationEvidence");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.SpinEvidence?.FinalRotationQuarterTurns is null))
        {
            return ("RotationEvidenceReconciled", "PoseEvidenceMismatch");
        }

        return ("SpinRuleEvaluated", "MixedCandidateSpinStatus");
    }

    internal double CombinedLiveConfidence() =>
        _state.LiveBoardConfidence > 0 && _state.LiveNextConfidence > 0
            ? Math.Min(_state.LiveBoardConfidence, _state.LiveNextConfidence)
            : Math.Max(_state.LiveBoardConfidence, _state.LiveNextConfidence);

    internal AnalysisSnapshot WithLiveAnalysisContext(
        AnalysisSnapshot snapshot,
        ParityEvaluation? knownEvaluation = null)
    {
        var committedBoard = _state.BoardCommitGate?.CommittedBoard;
        var evaluation = committedBoard is not null && _state.ParityAnalyzer is not null
            ? knownEvaluation ?? _state.ParityAnalyzer.Evaluate(committedBoard)
            : null;

        return snapshot with
        {
            BoardAxisColumn = evaluation?.AxisColumn,
            BoardReferenceRow = evaluation?.ReferenceRow,
        };
    }

}
