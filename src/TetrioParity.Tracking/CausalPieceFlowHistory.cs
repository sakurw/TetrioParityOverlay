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
}
