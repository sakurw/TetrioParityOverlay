using TetrioParity.Core.Domain;

namespace TetrioParity.Tracking.PieceFlow;

public enum GameEpochPhase { OutsideGame, AwaitingInitialVisualState, Playing, Recovering }
public enum GameEpochReason { InitialConnection, GameStart, Retry, LayoutOrPlayerChanged, HistoryLost, OutsideGame }
public enum PieceFlowEpochPolicy { ResetAll, PreserveConfirmedFacts }
public enum PieceFlowHoldKnowledge { Unknown, Empty, Piece }
public enum PieceFlowCertainty { Unknown, Ambiguous, Confirmed, InformationLost }
public enum ConfirmedHoldAction { None, StoreCurrentAndTakeNext, SwapKnownPiece }
public enum HoldTransactionStatus { StillPending, Accepted, Rejected, Ambiguous }
public enum HoldTransitionKind { Ignored, StoreCurrentAndTakeNext, SwapKnownPiece }

[Flags]
public enum HoldTransactionEvidence
{
    None = 0, HoldImage = 1, NextImage = 2, AuthoritativeLock = 4,
    InitialVisualState = 8, EpochBoundary = 16, HypothesisCollapse = 32,
}

/// <summary>Source capture times, not callback receipt times.</summary>
public sealed record PieceFlowFreshness(
    long NextAtTicks = long.MinValue, long HoldAtTicks = long.MinValue,
    long LockAtTicks = long.MinValue, long InitialVisualAtTicks = long.MinValue);

/// <summary>An authoritative board commit; an input prediction must never create this record.</summary>
public sealed record PieceFlowLockObservation(
    long TimestampTicks, long SessionId, long LayoutRevision, long BoardRevision,
    CellKind? LockedPiece = null, int PlacementCount = 1);

public sealed record HoldTransactionBefore(
    CellKind? Current, CellKind? Held, PieceFlowHoldKnowledge HoldKnowledge,
    bool HoldAvailable, long TurnId)
{
    private IReadOnlyList<CellKind> _next = Array.Empty<CellKind>();
    public IReadOnlyList<CellKind> Next
    {
        get => _next;
        init => _next = Array.AsReadOnly(value.ToArray());
    }
}

public sealed record HoldTransitionExpectation(
    HoldTransitionKind Kind, CellKind? Current, CellKind? Held,
    PieceFlowHoldKnowledge HoldKnowledge)
{
    private IReadOnlyList<CellKind> _next = Array.Empty<CellKind>();
    public IReadOnlyList<CellKind> Next
    {
        get => _next;
        init => _next = Array.AsReadOnly(value.ToArray());
    }
}

/// <summary>Immutable diagnostic view. A closed Ambiguous transaction is not an active-turn intent.</summary>
public sealed record PendingHoldTransaction(
    long IntentId, long PhysicalPressId, long InputTimestampTicks, long GameEpoch,
    long TurnId, HoldTransactionBefore Before, bool IsPreSpawn,
    HoldTransactionStatus Status, HoldTransactionEvidence Evidence,
    long UpdatedAtTicks, bool IsClosed = false)
{
    private IReadOnlyList<HoldTransitionExpectation> _expected = Array.Empty<HoldTransitionExpectation>();
    public IReadOnlyList<HoldTransitionExpectation> ExpectedTransitions
    {
        get => _expected;
        init => _expected = Array.AsReadOnly(value.ToArray());
    }
}
