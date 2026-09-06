using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Live;

/// <summary>Application epoch boundaries from existing scene/layout evidence, never pixels.</summary>
internal sealed class LiveGameEpochCoordinator(LiveAnalysisRuntime state, LiveRecoveryCoordinator recovery)
{
    internal bool PrepareObservation(RealtimeAnalysisUpdate update)
    {
        if (update.SourceTimestampTicks < state.LiveResetAtTicks) return false;
        if (state.PieceFlowHistory is null) return true; // Board-only fixtures/consumers still publish parity, never predicted flow.
        var flow = state.PieceFlowHistory.Snapshot;
        if (flow.EpochPhase == GameEpochPhase.OutsideGame)
        {
            if (update.Next is not null)
                recovery.BeginScene(GameEpochReason.GameStart, update.SourceTimestampTicks, resetVision: true);
            // The first reappearance starts a new capture context. Only its
            // following frames may initialize flow and the settled board.
            return false;
        }
        var layout = update.Next?.LayoutRevision ?? update.Hold?.LayoutRevision ?? 0;
        if (layout == 0) return true; // Legacy/board-only transport has no layout claim.
        if (state.LiveLayoutRevision == 0)
        {
            state.LiveLayoutRevision = layout;
            return true;
        }
        if (state.LiveLayoutRevision == layout) return true;
        recovery.BeginScene(GameEpochReason.LayoutOrPlayerChanged, update.SourceTimestampTicks,
            resetVision: false, layoutRevision: layout);
        return false;
    }

    internal void ObserveScene(VisionSceneContinuity scene)
    {
        if (state.PieceFlowHistory is null || scene.SessionId != state.LiveVisionSessionId ||
            scene.SourceTimestampTicks < state.LiveResetAtTicks ||
            state.LiveLayoutRevision > 0 && scene.LayoutRevision != state.LiveLayoutRevision) return;
        if (scene.ConsecutiveMissingFrames >= 24 &&
            state.PieceFlowHistory.Snapshot.EpochPhase != GameEpochPhase.OutsideGame)
            recovery.BeginScene(GameEpochReason.OutsideGame, scene.SourceTimestampTicks,
                resetVision: false, layoutRevision: scene.LayoutRevision);
    }
}
