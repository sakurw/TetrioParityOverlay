using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using SpinEvidence = TetrioParity.Core.ParityTracking.SpinEvidence;

namespace TetrioParity.Tracking;

public enum RotationState
{
    Spawn = 0,
    Right = 1,
    Reverse = 2,
    Left = 3,
}

public enum TrackerSyncState
{
    AwaitingBoardSeed,
    AwaitingNextObservation,
    AwaitingNextShift,
    Tracking,
    Recovering,
}

/// <summary>
/// Identifies the narrow recovery state in which CURRENT and NEXT remain
/// proven while only the locked board awaits a visual resync.
/// </summary>
public enum TrackerRecoveryProvenance
{
    None,
    BoardResyncAfterUnattributedCurrentShift,
    BoardResyncAfterProvenLockShift,
}

public enum TrackingEventKind
{
    None,
    QueueObserved,
    Synchronized,
    Moved,
    Rotated,
    Held,
    Locked,
    LinesCleared,
    BoardResynced,
    Retried,
    Ignored,
    Desynchronized,
}

public readonly record struct GridPoint(int X, int Y)
{
    public static implicit operator GridPoint((int X, int Y) value) => new(value.X, value.Y);
}

public sealed record ActivePieceSnapshot(
    CellKind Kind,
    RotationState Rotation,
    int OriginX,
    int OriginY,
    IReadOnlyList<GridPoint> Cells);

public sealed record LockResult(
    CellKind Piece,
    IReadOnlyList<GridPoint> LockedCells,
    IReadOnlyList<int> ClearedRows,
    SpinEvidence? SpinEvidence = null);

public sealed record BoardTrackerSnapshot(
    BoardSnapshot Board,
    ActivePieceSnapshot? ActivePiece,
    CellKind? HeldPiece,
    bool HoldContainsUnknownPiece,
    bool HoldAvailable,
    IReadOnlyList<CellKind> NextQueue,
    TrackerSyncState SyncState,
    bool HasAuthoritativeBoard,
    bool AwaitingQueueRefresh,
    InputSignal? LastInput,
    LockResult? LastLock,
    long Revision,
    long TimestampTicks)
{
    /// <summary>
    /// Gets CURRENT from deterministic NEXT/HOLD/input lineage. NEXT[0] is
    /// promoted only at an accepted piece-changing boundary; it is never treated
    /// as CURRENT merely because it is visible.
    /// </summary>
    public CellKind? CurrentPieceKind { get; init; }

    /// <summary>
    /// True when CURRENT came from NEXT/HOLD/input lineage rather than optional
    /// visual compatibility evidence.
    /// </summary>
    public bool CurrentPieceIsDeterministic { get; init; }

    /// <summary>
    /// Explains whether a Recovering snapshot has a strict piece-flow proof
    /// that may safely survive a board-only history reseed.
    /// </summary>
    public TrackerRecoveryProvenance RecoveryProvenance { get; init; }

    /// <summary>Includes the consumed suffix while a drop/HOLD awaits its NEXT image.</summary>
    public bool HasMatchingNextLineage(IReadOnlyList<CellKind> observedQueue)
    {
        if (NextQueue.Count == 0 || observedQueue.Count < NextQueue.Count) return false;
        if (!AwaitingQueueRefresh) return NextQueue.SequenceEqual(observedQueue);
        var consumed = observedQueue.Count - NextQueue.Count;
        for (var index = 0; index < NextQueue.Count; index++)
        {
            if (NextQueue[index] != observedQueue[index + consumed]) return false;
        }
        return true;
    }
}

public sealed record TrackingUpdate(
    TrackingEventKind Kind,
    BoardTrackerSnapshot Snapshot,
    string Detail);

public sealed record BoardResyncOptions(
    bool PreserveActivePiece = true,
    bool ResetPieceFlow = false);
