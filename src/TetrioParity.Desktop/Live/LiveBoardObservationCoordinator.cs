using System.Diagnostics;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop.Diagnostics;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Planning;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;

namespace TetrioParity.Desktop.Live;
internal sealed class LiveBoardObservationCoordinator(LiveAnalysisRuntime _state, LiveAnalysisStateReducer _reducer, LiveRecoveryCoordinator _recovery, LiveDecisionSearchBridge _search, LiveGameEpochCoordinator _epochs, Action _publish, Action<string> _log)
{
    private (HoldVisualState State, CellKind? Piece, long Session, long Layout)? _loggedHold;
    private (long SourceTimestampTicks, NextObservation Observation)? _sameFrameNext;
    private (long SourceTimestampTicks, HoldObservation Observation)? _sameFrameHold;
    internal void ApplyLiveObservation(RealtimeAnalysisUpdate update)
    {
        if (_state.BoardTracker is null || _state.BoardCommitGate is null || _state.ParityAnalyzer is null) return;
        var restartBootstrapPendingBeforeObservation =
            _state.VisionSessionState?.IsRestartBootstrapPending(_state.LiveVisionSessionId) ?? false;
        if (update.Next is { } incomingNext)
            _sameFrameNext = (update.SourceTimestampTicks, incomingNext);
        if (update.Hold is { } incomingHold && !restartBootstrapPendingBeforeObservation)
            _sameFrameHold = (update.SourceTimestampTicks, incomingHold);
        var cachedNextForBoard = update.Board is not null &&
            _sameFrameNext is { } cachedNext && cachedNext.SourceTimestampTicks == update.SourceTimestampTicks
                ? cachedNext.Observation
                : null;
        var cachedHoldForBoard = update.Board is not null &&
            _sameFrameHold is { } cachedHold && cachedHold.SourceTimestampTicks == update.SourceTimestampTicks
                ? cachedHold.Observation
                : null;
        if (update.Board is not null)
        {
            if (_sameFrameNext?.SourceTimestampTicks == update.SourceTimestampTicks) _sameFrameNext = null;
            if (_sameFrameHold?.SourceTimestampTicks == update.SourceTimestampTicks) _sameFrameHold = null;
        }
        if (!_epochs.PrepareObservation(update, out var startedNewGame)) return;
        var replaySameFrameBootstrap = startedNewGame ||
            update.Board?.Evidence == BoardEvidenceKind.InitialConsensus;
        var next = update.Next ?? (replaySameFrameBootstrap ? cachedNextForBoard : null);
        var restartBootstrapPending =
            _state.VisionSessionState?.IsRestartBootstrapPending(_state.LiveVisionSessionId) ?? false;
        // NEXT/HOLD are published before BOARD for a capture.  When BOARD proves
        // a fresh GameStart, the pre-BOARD HOLD can still be the previous game's
        // residual image. Retry has the same risk because ResetForRetry creates a
        // new vision session before the old HOLD pixels necessarily disappear.
        // Keep the known-empty seed until restart bootstrap is complete; NEXT is
        // safe to replay independently.
        var hold = startedNewGame || restartBootstrapPending
            ? null
            : update.Hold ?? (replaySameFrameBootstrap ? cachedHoldForBoard : null);

        if (next is not null && ApplyLiveNextObservation(next))
        {
            if (_state.Status == "新ゲーム初期化中" &&
                !(_state.VisionSessionState?.IsRestartBootstrapPending(
                    _state.LiveVisionSessionId) ?? false))
            {
                _state.Status = "追跡中";
                _state.Description = "Retry / 空盤面・NEXT確定";
            }

            var queue = string.Concat(next.Pieces.Select(piece => piece.ToString()));
            _log($"NEXT    {queue}  confidence={next.Confidence:P1}");
        }

        if (hold is not null)
        {
            var beforeHold = _state.PieceFlowHistory?.Snapshot;
            if (_state.PieceFlowHistory?.ObserveHold(hold) == true)
            {
                _reducer.PublishKnownCurrentHint();
                _reducer.RefreshPredictionFromFlow();
                if (LiveAnalysisStateReducer.HasDecisionFlowChanged(beforeHold, _state.PieceFlowHistory.Snapshot))
                {
                    _search.ScheduleDecisionAnalysis();
                    _publish();
                }
            }
            var key = (hold.State, hold.Piece, hold.SessionId, hold.LayoutRevision);
            if (_loggedHold != key)
            {
                _loggedHold = key;
                DiagnosticLog.Info($"HOLD visual={hold.State}/{hold.Piece?.ToString() ?? "unknown"} " +
                    $"confidence={hold.Confidence:F3} session={hold.SessionId} layout={hold.LayoutRevision} " +
                    $"capture={hold.TimestampTicks}..{hold.CaptureCompletedAtTicks}");
            }
        }
        if (update.Board is not { } board)
        {
            return;
        }

        DiagnosticLog.Info(BoardObservationDiagnostic.Describe(board));
        if (board.Evidence == BoardEvidenceKind.HistoryLost)
        {
            _recovery.EnterHistoryRecovery(board);
            return;
        }

        _state.LiveBoardConfidence = board.Confidence;
        var allowRecovery = !_state.BoardTracker.Snapshot.HasAuthoritativeBoard;
        var commit = _state.BoardCommitGate.Observe(board, allowRecovery);
        ApplyVisualCurrentObservation(board, commit);
        if (commit.Outcome == BoardCommitOutcome.HistoryLost)
        {
            _recovery.EnterHistoryRecovery(board);
            var reseed = _state.BoardCommitGate.Observe(
                LiveRecoveryCoordinator.CreateHistoryReseedObservation(board),
                allowRecovery: false);
            _reducer.PublishCommittedBoard(reseed);
            _state.BoardPipeline = "履歴欠落 / 最新盤面再取得";
            _log(
                $"HISTORY commit-gate lineage gap at V{board.BoardRevision}; " +
                "latest legal board re-seeded");
            return;
        }

        if (commit.IsCommitted)
        {
            var latestCommit = _reducer.PublishCommittedChain(commit);
            _state.BoardPipeline = latestCommit.Outcome == BoardCommitOutcome.InitialSeed
                ? $"初期確定 {board.Confidence:P0}"
                : latestCommit.Generation > 0
                    ? $"確定 G{latestCommit.Generation} {board.Confidence:P0}"
                    : $"画像確定 V{_state.BoardCommitGate.CommittedVisualRevision} {board.Confidence:P0}";
        }
        else
        {
            _state.BoardPipeline = commit.Outcome switch
            {
                BoardCommitOutcome.AwaitingPostLockPixels => "描画確定待ち",
                BoardCommitOutcome.RejectedOutOfOrder => "旧フレーム破棄",
                BoardCommitOutcome.BufferedForOrdering => "履歴接続待ち",
                BoardCommitOutcome.NoChange => "確定済み",
                _ => "合法配置待ち",
            };
        }

        _log(
            $"BOARD   {board.SourceId.Split(':')[^1]}  {commit.Outcome}  " +
            $"S{board.SessionId} Q{board.QueueEpoch} " +
            $"V{board.ParentBoardRevision}->{board.BoardRevision}x{board.PlacementCount} " +
            $"P{_state.BoardCommitGate.PendingCount}/B{_state.BoardCommitGate.BufferedObservationCount}  " +
            $"latency={update.CaptureToPublishLatency.TotalMilliseconds:F1}ms");
        _publish();
    }

    private void ApplyVisualCurrentObservation(BoardObservation board, BoardCommitResult commit)
    {
        if (board.VisualCurrentPiece is not { } current ||
            board.Evidence is BoardEvidenceKind.InitialConsensus or BoardEvidenceKind.HistoryLost ||
            board.PlacementCount != 0 ||
            board.ParentBoardRevision <= 0 ||
            board.ParentBoardRevision != board.BoardRevision ||
            board.BoardRevision != _state.BoardCommitGate?.CommittedVisualRevision ||
            commit.Outcome is not (BoardCommitOutcome.NoChange or BoardCommitOutcome.AwaitingPostLockPixels) ||
            board.SessionId != 0 && board.SessionId != _state.LiveVisionSessionId ||
            _state.PieceFlowHistory is not { } history)
        {
            return;
        }

        var before = history.Snapshot;
        var session = board.SessionId == 0 ? _state.LiveVisionSessionId : board.SessionId;
        if (!history.ObserveVisualCurrent(board.TimestampTicks, session, _state.LiveLayoutRevision, current))
            return;
        var after = history.Snapshot;
        if (!LiveAnalysisStateReducer.HasDecisionFlowChanged(before, after)) return;

        _reducer.PublishKnownCurrentHint();
        _reducer.RefreshPredictionFromFlow();
        _search.ScheduleDecisionAnalysis();
    }

    internal bool ApplyLiveNextObservation(NextObservation observation)
    {
        if (_state.BoardTracker is null) return false;
        var beforeFlow = _state.PieceFlowHistory?.Snapshot;
        if (_state.PieceFlowHistory is { } history)
        {
            if (!history.ObserveNext(observation)) return false;
            _reducer.PublishKnownCurrentHint();
            if (observation.TimestampTicks < history.Snapshot.LastNextAtTicks)
            {
                // Late evidence may refine the replay, but cannot roll the
                // visible NEXT strip back to an older capture.
                _reducer.RefreshPredictionFromFlow();
                _search.ScheduleDecisionAnalysis();
                _publish();
                return false;
            }
        }
        var update = _state.BoardTracker.ApplyNext(observation);
        _reducer.RefreshPredictionFromFlow();
        if (update.Kind == TrackingEventKind.Ignored && _state.PieceFlowHistory is null)
        {
            // The tracker rejected an older frame/session. Do not let that same
            // frame roll back the UI queue or the recovery lineage comparison.
            DiagnosticLog.Info($"NEXT ignored timestamp={observation.TimestampTicks} reason={update.Detail}");
            return false;
        }
        _state.LiveNextConfidence = observation.Confidence;
        _state.LastAcceptedNextForDecisionTicks = observation.TimestampTicks;
        var afterFlow = _state.PieceFlowHistory?.Snapshot;
        var unchangedRefresh = beforeFlow is not null && afterFlow is not null &&
            _state.LiveNextQueue.SequenceEqual(observation.Pieces) &&
            !LiveAnalysisStateReducer.HasDecisionFlowChanged(beforeFlow, afterFlow);
        if (unchangedRefresh) return false; // Refresh knowledge without repainting/logging/re-submitting at 20 Hz.
        _state.LiveNextQueue = observation.Pieces.ToArray();
        _state.NextConfidence = $"{observation.Confidence:P1}";
        _reducer.RefreshNextDisplay(update);
        return true;
    }

    internal void ApplyLiveInput(LiveInputObservation observation)
    {
        var signal = observation.Signal;
        var isRetry = observation.IsRetry;
        var inputAccepted = observation.Accepted;
        var retrySessionId = observation.RetrySessionId;
        if (_state.BoardTracker is null || _state.BoardCommitGate is null) return;
        if (isRetry)
        {
            _sameFrameHold = null;
            _loggedHold = null;
            _recovery.ResetLiveAnalysis(signal, retrySessionId);
        }
        else if (inputAccepted)
        {
            var acceptedByFlow = _state.PieceFlowHistory?.ObserveInput(signal) ?? true;
            if ((!acceptedByFlow || signal.IsRepeat) && signal.Transition == KeyTransition.Down &&
                signal.Action is GameAction.Hold or GameAction.HardDrop)
            {
                _state.InputPipeline = $"{signal.Action} 重複/旧入力";
                _log($"INPUT {signal.Action} duplicate/stale press={signal.PhysicalPressId} repeat={signal.IsRepeat}");
                _publish();
                return;
            }
            _reducer.PublishKnownCurrentHint();
            var trackingUpdate = _state.BoardTracker.ApplyInput(signal);
            _reducer.RefreshPredictionFromFlow();
            if (signal.Action == GameAction.Hold &&
                signal.Transition == KeyTransition.Down)
            {
                _search.ScheduleDecisionAnalysis();
                _publish();
            }
            if (signal.Action == GameAction.HardDrop &&
                signal.Transition == KeyTransition.Down &&
                _state.BoardCommitGate.BeginLock(signal, trackingUpdate) is { } pending)
            {
                var bufferedCommit = _state.BoardCommitGate.TryCommitBuffered();
                if (bufferedCommit is { IsCommitted: true })
                {
                    var latestCommit = _reducer.PublishCommittedChain(bufferedCommit);
                    _state.BoardPipeline = $"確定 G{latestCommit.Generation}";
                }
                else
                {
                    _reducer.MarkLockPending(pending, signal);
                }
            }
            else if (signal.Action == GameAction.HardDrop && signal.Transition == KeyTransition.Down)
            {
                // A delayed input may acknowledge an already
                // committed visual lock. Replay changed flow,
                // not the board, and refresh that decision too.
                _search.ScheduleDecisionAnalysis();
                _publish();
            }
        }
        else if (signal.Transition == KeyTransition.Down)
        {
            // A bootstrap rejection is not proof that the game ignored IRS.
            // Retain only the intent; the canonical reconciler needs images/locks.
            if (signal.Action == GameAction.Hold && _state.PieceFlowHistory?.ObserveInput(signal) == true)
            {
                _reducer.PublishKnownCurrentHint();
                _reducer.RefreshPredictionFromFlow();
                _search.ScheduleDecisionAnalysis();
            }
            _log($"INPUT   {signal.Action} prediction deferred during bootstrap press={signal.PhysicalPressId}; game acceptance unresolved");
        }

        _state.InputPipeline = inputAccepted || isRetry
            ? $"{signal.Action} {signal.Transition}"
            : $"{signal.Action} 初期画像・受理確認待ち";
        if (signal.Transition == KeyTransition.Down &&
            (inputAccepted || isRetry))
        {
            _log($"INPUT   {signal.Action} down press={signal.PhysicalPressId} repeat={signal.IsRepeat}");
        }
        _publish();
    }

}
