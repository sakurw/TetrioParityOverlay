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
internal sealed class LiveRecoveryCoordinator(LiveAnalysisRuntime _state, LiveAnalysisStateReducer _reducer, LiveDecisionSearchBridge _search, Action _publish, Action<string> _log)
{
    internal void Initialize(TetrioVisionSessionState vision, LatestDecisionAnalysisCoordinator decisions)
    {
        _state.BoardTracker = new DeterministicBoardTracker();
        _state.PieceFlowHistory = new CausalPieceFlowHistory();
        _state.LastCommittedBoardAtTicks = long.MinValue;
        _state.LastAcceptedNextForDecisionTicks = long.MinValue;
        _state.LastDecisionLockBoundary = null;
        _state.ParityAnalyzer = new CheckerboardParityAnalyzer();
        _state.HistoryReseedPending = true;
        _state.HistoryReseedResetsPieceFlow = true;
        _state.BoardCommitGate = new AuthoritativeBoardCommitGate();
        _state.VisionSessionState = vision;
        _state.LiveVisionSessionId = vision.GetSessionId();
        _state.LiveLayoutRevision = vision.GetLayout() is null ? 0 : vision.GetSceneContinuity().LayoutRevision;
        _state.PieceFlowHistory.BeginEpoch(GameEpochReason.InitialConnection, long.MinValue,
            _state.LiveVisionSessionId, _state.LiveLayoutRevision);
        _state.LastGameEpochBoundaryAtTicks = long.MinValue;
        _state.LiveResetAtTicks = long.MinValue;
        _state.LiveBoardConfidence = 0;
        _state.LiveNextConfidence = 0;
        _state.LiveNextQueue = [];
        _state.Board = new BoardSnapshot();
        _state.DecisionCoordinator = decisions;
        var now = Stopwatch.GetTimestamp();
        _state.Snapshot = new AnalysisSnapshot(null, [], 0, SyncState.Unsynced, null, now);
        _search.InvalidateDecisionAnalysis("CURRENTと確定盤面を待機中", now);
    }

    internal void FinishSession()
    {
        _state.DecisionCoordinator = null;
        _state.BoardTracker = null;
        _state.PieceFlowHistory = null;
        _state.LastCommittedBoardAtTicks = long.MinValue;
        _state.LastAcceptedNextForDecisionTicks = long.MinValue;
        _state.LastDecisionLockBoundary = null;
        _state.ParityAnalyzer = null;
        _state.HistoryReseedPending = false;
        _state.HistoryReseedResetsPieceFlow = true;
        _state.BoardCommitGate = null;
        _state.VisionSessionState = null;
        _state.LiveVisionSessionId = 0;
        _state.LiveLayoutRevision = 0;
        _state.LastGameEpochBoundaryAtTicks = long.MinValue;
        _state.LiveResetAtTicks = long.MinValue;
        _state.LiveBoardConfidence = 0;
        _state.LiveNextConfidence = 0;
        _state.LiveNextQueue = [];
        _state.Snapshot = CreateSuspendedSnapshot(_state.Snapshot, Stopwatch.GetTimestamp());
        _publish();
    }

    internal void ChangeCalibration(ManualBoardRegion? region, string reason)
    {
        if (_state.VisionSessionState is not { } vision) return;
        var now = Stopwatch.GetTimestamp();
        _state.LiveVisionSessionId = vision.SetManualBoardRegion(region, now);
        _state.LiveResetAtTicks = now;
        _state.LiveLayoutRevision = vision.GetLayout() is null ? 0 : vision.GetSceneContinuity().LayoutRevision;
        _state.PieceFlowHistory ??= new CausalPieceFlowHistory();
        _state.PieceFlowHistory.BeginEpoch(GameEpochReason.LayoutOrPlayerChanged, now,
            _state.LiveVisionSessionId, _state.LiveLayoutRevision);
        _state.LastGameEpochBoundaryAtTicks = now;
        _state.BoardTracker = new DeterministicBoardTracker();
        _state.BoardCommitGate = new AuthoritativeBoardCommitGate();
        _state.LastCommittedBoardAtTicks = long.MinValue;
        _state.LastAcceptedNextForDecisionTicks = long.MinValue;
        _state.LastDecisionLockBoundary = null;
        _state.HistoryReseedPending = true;
        _state.HistoryReseedResetsPieceFlow = true;
        _state.LiveBoardConfidence = 0; _state.LiveNextConfidence = 0; _state.LiveNextQueue = [];
        _state.Board = new BoardSnapshot();
        _state.Snapshot = new AnalysisSnapshot(null, [], 0, SyncState.Unsynced, null, now);
        _search.InvalidateDecisionAnalysis(reason, now);
        _state.BoardPipeline = "範囲変更 / 再取得";
        _log(region is null ? "CALIBRATION automatic-leftmost" :
            $"CALIBRATION manual board={region.Board.X},{region.Board.Y},{region.Board.Width}x{region.Board.Height} frame={region.FrameWidth}x{region.FrameHeight}");
        _publish();
    }

    internal void InputBindingsChanged(long timestamp)
    {
        _state.PieceFlowHistory?.BeginEpoch(GameEpochReason.HistoryLost, timestamp,
            _state.LiveVisionSessionId, _state.LiveLayoutRevision);
        _state.LastGameEpochBoundaryAtTicks = timestamp;
        _reducer.PublishKnownCurrentHint();
        _search.InvalidateDecisionAnalysis("入力設定変更 / CURRENT・HOLD確認待ち", timestamp);
        _publish();
    }

    internal void BeginScene(GameEpochReason reason, long timestamp, bool resetVision, long layoutRevision = 0)
    {
        if (_state.PieceFlowHistory is null) return;
        if (resetVision && _state.VisionSessionState is { } vision)
        {
            _state.LiveVisionSessionId = vision.Reset(timestamp);
            layoutRevision = vision.GetLayout() is null ? 0 : vision.GetSceneContinuity().LayoutRevision;
        }
        _state.LiveResetAtTicks = timestamp;
        _state.LiveLayoutRevision = layoutRevision;
        _state.LastGameEpochBoundaryAtTicks = timestamp;
        // A fresh game always starts with an empty HOLD slot.  Keeping this as
        // an explicit known-empty fact prevents the previous game's HOLD from
        // leaking across the epoch and lets CURRENT/NEXT bootstrap immediately.
        _state.PieceFlowHistory.BeginEpoch(reason, timestamp, _state.LiveVisionSessionId, layoutRevision,
            knownEmptyHold: reason == GameEpochReason.GameStart);
        _state.BoardTracker = new DeterministicBoardTracker();
        _state.BoardCommitGate = new AuthoritativeBoardCommitGate();
        _state.LastCommittedBoardAtTicks = long.MinValue;
        _state.LastAcceptedNextForDecisionTicks = long.MinValue;
        _state.LastDecisionLockBoundary = null;
        _state.HistoryReseedPending = true;
        _state.HistoryReseedResetsPieceFlow = true;
        _state.LiveNextQueue = [];
        _state.LiveNextConfidence = 0;
        _state.LiveBoardConfidence = 0;
        _state.Board = new BoardSnapshot();
        _state.Snapshot = new AnalysisSnapshot(null, [], 0, SyncState.Unsynced, null, timestamp);
        _reducer.PublishKnownCurrentHint();
        _search.InvalidateDecisionAnalysis(reason == GameEpochReason.OutsideGame ?
            "ゲーム画面を確認待ち" : "新しいゲーム履歴を確認待ち", timestamp);
        _state.BoardPipeline = reason == GameEpochReason.OutsideGame ? "画面確認待ち" : "新epoch / 初期画像待ち";
        _state.Status = _state.BoardPipeline;
        _state.Description = reason.ToString();
        _log($"EPOCH {_state.PieceFlowHistory.Snapshot.GameEpoch} reason={reason} session={_state.LiveVisionSessionId} layout={layoutRevision}");
        _publish();
    }

    internal void EnterHistoryRecovery(BoardObservation observation)
    {
        if (_state.BoardCommitGate is null ||
            _state.BoardTracker is null ||
            _state.ParityAnalyzer is null)
        {
            return;
        }

        var hiddenRowsWereLost = observation.SourceId.EndsWith(
            ":history-lost-hidden-rows",
            StringComparison.Ordinal);
        var identityChanged = observation.SourceId.EndsWith(
            ":layout-changed-history-lost",
            StringComparison.Ordinal);
        var retryBootstrapFailed = observation.SourceId.EndsWith(
            ":retry-readiness-history-lost",
            StringComparison.Ordinal);
        var trackerBeforeRecovery = _state.BoardTracker.Snapshot;
        var flowBeforeRecovery = _state.PieceFlowHistory?.Snapshot;
        var queueLineageMatches = flowBeforeRecovery?.Next.SequenceEqual(_state.LiveNextQueue) ?? false;
        var hasProvenBoardOnlyGap =
            trackerBeforeRecovery.RecoveryProvenance ==
            TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift;
        var hasIndependentPieceFlow =
            flowBeforeRecovery is { Current: not null, AwaitingNext: false } &&
            flowBeforeRecovery.Next.Count > 0;
        var preservePieceFlow =
            !hiddenRowsWereLost &&
            !identityChanged &&
            !retryBootstrapFailed &&
            queueLineageMatches &&
            (hasProvenBoardOnlyGap || hasIndependentPieceFlow);

        if (observation.TimestampTicks > _state.LastGameEpochBoundaryAtTicks)
        {
            _state.PieceFlowHistory?.BeginEpoch(identityChanged ? GameEpochReason.LayoutOrPlayerChanged : GameEpochReason.HistoryLost,
                observation.TimestampTicks, _state.LiveVisionSessionId, _state.LiveLayoutRevision,
                policy: preservePieceFlow ? PieceFlowEpochPolicy.PreserveConfirmedFacts : PieceFlowEpochPolicy.ResetAll);
            _state.LastGameEpochBoundaryAtTicks = observation.TimestampTicks;
            _reducer.PublishKnownCurrentHint();
            _reducer.RefreshPredictionFromFlow();
        }

        // A generic HistoryLost observation deliberately carries the previous
        // accepted board while the raw recovery candidate is still unproven.
        // Comparing those old cells to the deterministic board would therefore
        // be a self-comparison, not continuity evidence. Preserve piece flow
        // whenever CURRENT/NEXT are independently known from the input/NEXT
        // state machine. Moving active-piece pixels are not a piece-flow source.

        var recoveryWasAlreadyPending = _state.HistoryReseedPending;
        _state.BoardCommitGate.Reset();
        _state.HistoryReseedPending = true;
        _state.HistoryReseedResetsPieceFlow =
            (recoveryWasAlreadyPending && _state.HistoryReseedResetsPieceFlow) ||
            !preservePieceFlow;
        _state.LiveBoardConfidence = 0;
        _state.Board = observation.Board;
        _ = _state.BoardTracker.BeginBoardRecovery(
            observation.TimestampTicks,
            resetPieceFlow: !preservePieceFlow);
        _state.Snapshot = _reducer.WithLiveAnalysisContext(new AnalysisSnapshot(
            null,
            _state.LiveNextQueue,
            _reducer.CombinedLiveConfidence(),
            SyncState.Recovering,
            _state.BoardTracker.Snapshot.LastInput,
            observation.TimestampTicks));
        _search.InvalidateDecisionAnalysis(
            observation.SourceId.EndsWith(":history-lost-hidden-rows", StringComparison.Ordinal)
                ? "非表示行の履歴を証明できません。Retryが必要です"
                : "盤面履歴を再取得中",
            observation.TimestampTicks);
        if (hiddenRowsWereLost)
        {
            _state.BoardPipeline = "上端へ押し出し / Retry必要";
            _state.Description =
                "可視20段外の盤面を証明できません（Retryで再開）";
            _state.Status = "Retry待ち";
            _log(
                $"HISTORY hidden rows lost at V{observation.BoardRevision}; Retry required");
        }
        else
        {
            _state.BoardPipeline = "履歴欠落 / 盤面再取得中";
            _state.Description = "配置履歴を再取得中（判定保留）";
            _state.Status = "再同期中";
            _log(
                $"HISTORY lost at V{observation.BoardRevision}; visual rebootstrap started");
        }
        _publish();
        if (hiddenRowsWereLost)
        {
            // RenderAnalysis maps every Recovering snapshot to the ordinary
            // automatic-recovery label. Hidden rows are intentionally latched,
            // so restore the actionable terminal status after that generic render.
            _state.Status = "Retry待ち";
        }
    }

    internal void ResetLiveAnalysis(InputSignal signal, long resetSessionId)
    {
        _state.LiveResetAtTicks = signal.TimestampTicks;
        if (_state.VisionSessionState is not null)
        {
            _state.LiveVisionSessionId = resetSessionId > 0
                ? resetSessionId
                : _state.VisionSessionState.ResetForRetry(signal.TimestampTicks);
        }

        _state.BoardTracker?.ResetForRetry(signal);
        _state.LiveLayoutRevision = _state.VisionSessionState?.GetLayout() is null ? 0 :
            _state.VisionSessionState.GetSceneContinuity().LayoutRevision;
        _state.PieceFlowHistory?.BeginEpoch(GameEpochReason.Retry, signal.TimestampTicks,
            _state.LiveVisionSessionId, _state.LiveLayoutRevision,
            knownEmptyHold: true);
        _state.LastGameEpochBoundaryAtTicks = signal.TimestampTicks;
        _reducer.PublishKnownCurrentHint();
        _state.LastCommittedBoardAtTicks = signal.TimestampTicks;
        _state.BoardCommitGate?.Reset();
        _state.HistoryReseedPending = false;
        _state.HistoryReseedResetsPieceFlow = true;
        _state.LiveBoardConfidence = 1;
        _state.LiveNextConfidence = 0;
        _state.LiveNextQueue = Array.Empty<CellKind>();
        _state.Board = new BoardSnapshot();

        if (_state.BoardCommitGate is not null &&
            _state.BoardTracker is not null &&
            _state.ParityAnalyzer is not null)
        {
            var seed = _state.BoardCommitGate.Observe(
                new BoardObservation(
                    _state.Board,
                    1.0,
                    signal.TimestampTicks,
                    "retry-known-empty",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    QueueEpoch: 0,
                    ParentBoardRevision: 0,
                    BoardRevision: 1,
                    SessionId: _state.LiveVisionSessionId,
                    PlacementCount: 0),
                allowRecovery: false);
            _reducer.PublishCommittedBoard(seed);
        }
        else
        {
            _state.Snapshot = new AnalysisSnapshot(
                null,
                _state.LiveNextQueue,
                0,
                SyncState.Unsynced,
                signal,
                signal.TimestampTicks);
        }

        _state.BoardPipeline = "Retry / 空盤面確定";
        _state.Description = "Retry / 描画完了待ち";
        _state.Status = "新ゲーム初期化中";
        _log($"RESET   S{_state.LiveVisionSessionId} empty V1 committed");
        _publish();
    }

    internal static BoardObservation CreateHistoryReseedObservation(
        BoardObservation observation) =>
        observation with
        {
            ClearedRowsBeforeCollapse = Array.Empty<int>(),
            Evidence = BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision = 0,
            PlacementCount = 0,
            GarbageRowsAdded = 0,
            PlacementCandidates = Array.Empty<BoardPlacementCandidate>(),
        };

    internal static AnalysisSnapshot CreateSuspendedSnapshot(
        AnalysisSnapshot? previous,
        long timestampTicks) =>
        new(
            null,
            Array.Empty<CellKind>(),
            0,
            SyncState.Suspended,
            previous?.LastInput,
            Math.Max(previous?.TimestampTicks ?? long.MinValue, timestampTicks))
        {
            CommittedTerrainTransition = null,
            CurrentSpinRecognition = null,
            CurrentDecisionAnalysis = null,
        };

}
