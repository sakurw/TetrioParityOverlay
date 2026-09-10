using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Tracking
{
    public sealed record CausalPieceFlowSnapshot(
        CellKind? Current, CellKind? Held, bool HoldUnknown, bool HoldAvailable,
        IReadOnlyList<CellKind> Next, bool AwaitingNext, long LastNextAtTicks,
        long LastLockAtTicks, int HypothesisCount, int BufferedEvents, long TimestampTicks)
    {
        public long GameEpoch { get; init; }
        public long SessionId { get; init; }
        public long LayoutRevision { get; init; }
        public long TurnId { get; init; }
        public GameEpochPhase EpochPhase { get; init; } = GameEpochPhase.AwaitingInitialVisualState;
        public PieceFlowHoldKnowledge HoldKnowledge { get; init; }
        public bool HoldAvailabilityKnown { get; init; }
        public bool HasPendingLockIntent { get; init; }
        public ConfirmedHoldAction? LastLockHoldAction { get; init; }
        public long LastAuthoritativeLockRevision { get; init; }
        public long LastAuthoritativeLockAtTicks { get; init; } = long.MinValue;
        public PieceFlowFreshness Freshness { get; init; } = new();
        public PieceFlowCertainty Certainty { get; init; }

        private IReadOnlyList<PendingHoldTransaction> _recent = Array.Empty<PendingHoldTransaction>();
        private IReadOnlyList<PendingHoldTransaction> _unresolved = Array.Empty<PendingHoldTransaction>();
        public IReadOnlyList<PendingHoldTransaction> RecentHoldTransactions
        {
            get => _recent;
            init => _recent = Array.AsReadOnly(value.ToArray());
        }
        public IReadOnlyList<PendingHoldTransaction> UnresolvedHoldTransactions
        {
            get => _unresolved;
            init => _unresolved = Array.AsReadOnly(value.ToArray());
        }
    }
}

namespace TetrioParity.Tracking.PieceFlow
{
    internal enum PieceFlowEntryKind { Hold, Next, VisualCurrent, Lock, InitialVisualState, Input }
    internal enum HoldSlotState { Unknown, Empty, Occupied }

    internal sealed record Entry(long Timestamp, long Sequence, PieceFlowEntryKind Kind)
    {
        internal InputSignal? Input { get; init; }
        internal NextObservation? Next { get; init; }
        internal HoldObservation? Hold { get; init; }
        internal PieceFlowLockObservation? Lock { get; init; }
        internal CellKind? VisualCurrentPiece { get; init; }
        internal long CaptureCompletedAtTicks => Next?.CaptureCompletedAtTicks ?? Hold?.CaptureCompletedAtTicks ?? Timestamp;
    }

    internal sealed record HoldChoice(long IntentId, HoldTransitionKind Kind, long InputAt,
        long TurnId, HoldTransactionEvidence Evidence = HoldTransactionEvidence.None,
        long ProvenAt = long.MinValue, bool Closed = false);

    internal sealed record AdvanceToken(long Id, long InputAt, long ObservedAt,
        CellKind? LockedPiece, CellKind? PromotedPiece, long TurnId,
        ConfirmedHoldAction? HoldAction, bool IsLock, bool Confirmed, bool Authoritative = false,
        bool QueueAcknowledged = false);

    internal sealed record Hypothesis
    {
        internal CellKind? Current { get; init; }
        internal CellKind? Held { get; init; }
        internal HoldSlotState HoldSlot { get; init; }
        internal bool HoldAvailable { get; init; }
        internal bool HoldAvailabilityKnown { get; init; }
        internal CellKind[] Queue { get; init; } = [];
        internal long TurnId { get; init; }
        internal bool TurnStartKnown { get; init; }
        internal ConfirmedHoldAction? TurnHoldAction { get; init; }
        internal ConfirmedHoldAction? LastLockHoldAction { get; init; }
        internal ConfirmedHoldAction? LastAuthoritativeLockHoldAction { get; init; }
        internal long LastLockAt { get; init; } = long.MinValue;
        internal AdvanceToken[] Advances { get; init; } = [];
        internal HoldChoice[] HoldChoices { get; init; } = [];
        internal bool HoldUnknown => HoldSlot == HoldSlotState.Unknown ||
            (HoldSlot == HoldSlotState.Occupied && Held is null);
    }

    internal sealed record PhysicalKeyState(bool HoldDown = false, long HoldPressId = 0,
        bool DropDown = false, long DropPressId = 0);

    internal sealed record ReplayState(Hypothesis[] Hypotheses, CellKind[]? ObservedNext, long NextAt)
    {
        internal long GameEpoch { get; init; }
        internal GameEpochReason EpochReason { get; init; } = GameEpochReason.InitialConnection;
        internal long EpochStartedAt { get; init; } = long.MinValue;
        internal long SessionId { get; init; }
        internal long LayoutRevision { get; init; }
        internal GameEpochPhase Phase { get; init; } = GameEpochPhase.AwaitingInitialVisualState;
        internal HoldObservation? LastHold { get; init; }
        internal long NextCompletedAt { get; init; } = long.MinValue;
        internal long InitialVisualAt { get; init; } = long.MinValue;
        internal long LastAuthoritativeLockRevision { get; init; }
        internal long LastAuthoritativeLockAt { get; init; } = long.MinValue;
        internal PendingHoldTransaction[] Transactions { get; init; } = [];
        internal PhysicalKeyState Keys { get; init; } = new();
        internal bool InformationLost { get; init; }
        internal long RepeatSuppressions { get; init; }
        internal long HypothesisCollapses { get; init; }
    }
}
