using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Live;

/// <summary>Application epoch boundaries from existing scene/layout evidence, never pixels.</summary>
internal sealed class LiveGameEpochCoordinator(LiveAnalysisRuntime state, LiveRecoveryCoordinator recovery)
{
    private (long SourceTimestampTicks, long LayoutRevision)? _pendingLayoutBoundary;

    internal bool PrepareObservation(RealtimeAnalysisUpdate update) =>
        PrepareObservation(update, out _);

    internal bool PrepareObservation(RealtimeAnalysisUpdate update, out bool startedNewGame)
    {
        startedNewGame = false;
        if (update.SourceTimestampTicks < state.LiveResetAtTicks) return false;
        if (state.PieceFlowHistory is null) return true; // Board-only fixtures/consumers still publish parity, never predicted flow.
        var flow = state.PieceFlowHistory.Snapshot;
        if (flow.EpochPhase == GameEpochPhase.OutsideGame)
        {
            if (update.Next is not null)
            {
                _pendingLayoutBoundary = null;
                recovery.BeginScene(GameEpochReason.GameStart, update.SourceTimestampTicks, resetVision: true);
            }
            // The first reappearance starts a new capture context. Only its
            // following frames may initialize flow and the settled board.
            return false;
        }
        // Layout discovery belongs to NEXT. HOLD only consumes the current
        // session/layout identity and must never switch us back to a stale
        // player's layout when an old HOLD publication arrives late.
        var layout = update.Next?.LayoutRevision ?? 0;
        var pendingLayoutBoundary = _pendingLayoutBoundary is { } pendingBoundary &&
            pendingBoundary.LayoutRevision == state.LiveLayoutRevision &&
            update.SourceTimestampTicks >= pendingBoundary.SourceTimestampTicks;
        var startsFreshGame = IsFreshGameStart(update, pendingLayoutBoundary);
        if (layout != 0 && state.LiveLayoutRevision == 0)
        {
            state.LiveLayoutRevision = layout;
        }
        else if (layout != 0 && state.LiveLayoutRevision != layout)
        {
            if (startsFreshGame)
            {
                var epochAt = FreshGameBoundaryAt(update);
                recovery.BeginScene(GameEpochReason.GameStart, epochAt,
                    resetVision: false, layoutRevision: layout);
                _pendingLayoutBoundary = null;
                startedNewGame = true;
                return true;
            }

            _pendingLayoutBoundary = (update.SourceTimestampTicks, layout);
            recovery.BeginScene(GameEpochReason.LayoutOrPlayerChanged, update.SourceTimestampTicks,
                resetVision: false, layoutRevision: layout);
            return false;
        }

        if (pendingLayoutBoundary && update.Board is null)
        {
            // NEXT can discover a new player/layout one or more captures before
            // temporal BOARD bootstrap emits InitialConsensus. Until BOARD
            // classifies that boundary, suppress pre-BOARD NEXT/HOLD from the
            // replacement epoch. The board coordinator caches same-frame NEXT
            // and replays it if BOARD proves GameStart; HOLD intentionally waits
            // for a post-start capture so old-game residual pixels cannot leak.
            return false;
        }

        if (startsFreshGame)
        {
            // InitialConsensus is emitted only by a fresh vision bootstrap (a
            // history rebootstrap is StableConsensus). The consensus capture is
            // already new-game evidence, so start the epoch immediately before
            // it and let this same update seed CURRENT/HOLD/NEXT without carrying
            // any facts from the previous game.
            var epochAt = FreshGameBoundaryAt(update);
            recovery.BeginScene(GameEpochReason.GameStart, epochAt,
                resetVision: false, layoutRevision: state.LiveLayoutRevision);
            _pendingLayoutBoundary = null;
            startedNewGame = true;
        }
        else if (pendingLayoutBoundary && update.Board is not null)
        {
            // The first BOARD observation after a layout boundary classifies it.
            // If it is not a fresh InitialConsensus, do not let that boundary be
            // reused by an unrelated future bootstrap.
            _pendingLayoutBoundary = null;
        }
        return true;
    }

    internal void ObserveScene(VisionSceneContinuity scene)
    {
        if (state.PieceFlowHistory is null || scene.SessionId != state.LiveVisionSessionId ||
            scene.SourceTimestampTicks < state.LiveResetAtTicks) return;

        // FrameProcessed is raised after NEXT/HOLD/BOARD for the capture.  When
        // gameplay becomes visible again while OutsideGame, those observations
        // have already been discarded by PrepareObservation.  Scene presence is
        // therefore the earliest safe boundary even when NEXT is still animating
        // and no NextObservation was published. Reset the vision session here so
        // the following capture must bootstrap CURRENT/HOLD/NEXT from this game.
        if (state.PieceFlowHistory.Snapshot.EpochPhase == GameEpochPhase.OutsideGame)
        {
            if (scene.HasGameplayLayout)
            {
                _pendingLayoutBoundary = null;
                recovery.BeginScene(GameEpochReason.GameStart, scene.SourceTimestampTicks,
                    resetVision: true);
            }
            return;
        }

        if (state.LiveLayoutRevision > 0 && scene.LayoutRevision != state.LiveLayoutRevision) return;
        if (scene.ConsecutiveMissingFrames >= 24 &&
            state.PieceFlowHistory.Snapshot.EpochPhase != GameEpochPhase.OutsideGame)
        {
            _pendingLayoutBoundary = null;
            recovery.BeginScene(GameEpochReason.OutsideGame, scene.SourceTimestampTicks,
                resetVision: false, layoutRevision: scene.LayoutRevision);
        }
    }

    private bool IsFreshGameStart(RealtimeAnalysisUpdate update, bool pendingLayoutBoundary)
    {
        var board = update.Board;
        return board is
        {
            Evidence: BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision: 0,
            BoardRevision: 1,
            PlacementCount: 0,
            SessionId: > 0,
        } &&
            board.SessionId == state.LiveVisionSessionId &&
            (state.BoardCommitGate?.CommittedBoard is not null || pendingLayoutBoundary) &&
            (update.SourceTimestampTicks > state.LastGameEpochBoundaryAtTicks || pendingLayoutBoundary);
    }

    private static long FreshGameBoundaryAt(RealtimeAnalysisUpdate update)
    {
        var firstEvidenceAt = update.SourceTimestampTicks;
        if (update.Board is { } board) firstEvidenceAt = Math.Min(firstEvidenceAt, board.TimestampTicks);
        if (update.Next is { } next) firstEvidenceAt = Math.Min(firstEvidenceAt, next.TimestampTicks);
        if (update.Hold is { } hold) firstEvidenceAt = Math.Min(firstEvidenceAt, hold.TimestampTicks);
        return firstEvidenceAt > long.MinValue ? firstEvidenceAt - 1 : long.MinValue;
    }
}
