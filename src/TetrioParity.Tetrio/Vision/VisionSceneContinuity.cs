namespace TetrioParity.Tetrio.Vision;

/// <summary>Presence evidence from the existing board/NEXT locator; no new image target.</summary>
public sealed record VisionSceneContinuity(long SessionId, long LayoutRevision, long SourceTimestampTicks,
    bool HasGameplayLayout, int ConsecutiveMissingFrames);

internal sealed class VisionSceneContinuityTracker
{
    private VisionSceneContinuity _latest = new(0, 0, long.MinValue, false, 0);
    internal VisionSceneContinuity Snapshot(long session, long layout) =>
        _latest.SessionId == session && _latest.LayoutRevision == layout ? _latest :
            new(session, layout, long.MinValue, false, 0);

    internal void Observe(long timestamp, long session, long layout, bool visible)
    {
        var previous = Snapshot(session, layout);
        if (timestamp <= previous.SourceTimestampTicks) return;
        _latest = new(session, layout, timestamp, visible,
            visible ? 0 : Math.Min(1024, previous.ConsecutiveMissingFrames + 1));
    }
}
