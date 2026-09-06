namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Publishes only unanimous facts and the common queue prefix.</summary>
internal static class PieceFlowSnapshotProjector
{
    internal static CausalPieceFlowSnapshot Project(ReplayState state, int bufferedEvents, long timestamp)
    {
        var hypotheses = state.Hypotheses;
        var first = hypotheses[0];
        var current = hypotheses.All(item => item.Current == first.Current) ? first.Current : null;
        var holdKnown = hypotheses.All(item => !item.HoldUnknown && item.Held == first.Held);
        var count = hypotheses.Min(item => item.Queue.Length);
        for (var index = 0; index < count; index++)
            if (hypotheses.Any(item => item.Queue[index] != first.Queue[index])) { count = index; break; }
        return new(current, holdKnown ? first.Held : null, !holdKnown,
            hypotheses.All(item => item.HoldAvailable), Array.AsReadOnly(first.Queue.Take(count).ToArray()),
            hypotheses.Any(item => item.PendingPromotions > 0), state.NextAt,
            hypotheses.Max(item => item.LastLockAt), hypotheses.Length, bufferedEvents, timestamp);
    }
}
