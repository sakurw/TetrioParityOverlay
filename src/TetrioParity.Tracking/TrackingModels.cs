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
    long TimestampTicks);

public sealed record TrackingUpdate(
    TrackingEventKind Kind,
    BoardTrackerSnapshot Snapshot,
    string Detail);

public sealed record BoardResyncOptions(
    bool PreserveActivePiece = true,
    bool ResetPieceFlow = false);
