using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking
{
    public sealed record CausalPieceFlowSnapshot(
        CellKind? Current, CellKind? Held, bool HoldUnknown, bool HoldAvailable,
        IReadOnlyList<CellKind> Next, bool AwaitingNext, long LastNextAtTicks,
        long LastLockAtTicks, int HypothesisCount, int BufferedEvents, long TimestampTicks);
}

namespace TetrioParity.Tracking.PieceFlow
{
    internal sealed record Entry(long Timestamp, long Sequence, GameAction? Action, CellKind[]? Next);
    internal sealed record Hypothesis(CellKind? Current, CellKind? Held, bool HoldUnknown,
        bool HoldAvailable, CellKind[] Queue, int PendingPromotions, long LastLockAt);
    internal sealed record ReplayState(Hypothesis[] Hypotheses, CellKind[]? ObservedNext, long NextAt);
}
