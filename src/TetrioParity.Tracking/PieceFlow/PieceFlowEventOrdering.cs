namespace TetrioParity.Tracking.PieceFlow;

/// <summary>The single source-time ordering and capture-freshness policy.</summary>
internal static class PieceFlowEventOrdering
{
    internal static int Compare(Entry left, Entry right)
    {
        var time = left.Timestamp.CompareTo(right.Timestamp);
        if (time != 0) return time;
        // Equal-time captures cannot witness that input. HOLD and NEXT from
        // one capture precede its lock publication, and all precede inputs.
        var kind = left.Kind.CompareTo(right.Kind);
        return kind != 0 ? kind : left.Sequence.CompareTo(right.Sequence);
    }

    internal static bool IsAfterInput(long captureStartedAt, long inputAt) =>
        captureStartedAt > inputAt;

    internal static bool IsBeforeInput(long captureStartedAt, long completedAt, long inputAt) =>
        (completedAt == 0 ? captureStartedAt : completedAt) < inputAt;
}
