using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Tracking;

/// <summary>Compatibility name for the single event-time reconciler, with no parallel state.</summary>
public sealed class CausalPieceFlowHistory
{
    private readonly PieceFlowReconciler _reconciler = new();
    public CausalPieceFlowSnapshot Snapshot => _reconciler.Snapshot;
    public PieceFlowDiagnostics Diagnostics => _reconciler.Diagnostics;
    public void Reset(long timestampTicks, bool knownEmptyHold, long sessionId = 0) =>
        _reconciler.Reset(timestampTicks, knownEmptyHold, sessionId);
    public bool ObserveInput(InputSignal signal) => _reconciler.ObserveInput(signal);
    public bool ObserveNext(NextObservation observation) => _reconciler.ObserveNext(observation);
    public bool ObserveHold(HoldObservation observation) => _reconciler.ObserveHold(observation);
    public bool ObserveLock(PieceFlowLockObservation observation) => _reconciler.ObserveLock(observation);
    public bool ObserveVisualCurrent(long timestampTicks, long sessionId, long layoutRevision,
        CellKind visualCurrentPiece) =>
        _reconciler.ObserveVisualCurrent(timestampTicks, sessionId, layoutRevision, visualCurrentPiece);
    public long BeginEpoch(GameEpochReason reason, long timestampTicks, long sessionId = 0,
        long layoutRevision = 0, bool knownEmptyHold = false,
        PieceFlowEpochPolicy policy = PieceFlowEpochPolicy.ResetAll) =>
        _reconciler.BeginEpoch(reason, timestampTicks, sessionId, layoutRevision, knownEmptyHold, policy);
    public bool ConfirmInitialVisualState(long timestampTicks, long sessionId = 0, long layoutRevision = 0,
        CellKind? visualCurrentPiece = null) =>
        _reconciler.ConfirmInitialVisualState(timestampTicks, sessionId, layoutRevision, visualCurrentPiece);
}
