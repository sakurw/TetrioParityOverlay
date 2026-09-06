using TetrioParity.Engine.Models;

namespace TetrioParity.Engine.Realtime;

public sealed record RealtimeAnalysisUpdate(
    AnalysisSnapshot Snapshot,
    BoardObservation? Board,
    NextObservation? Next,
    long SourceTimestampTicks,
    TimeSpan CaptureToPublishLatency,
    HoldObservation? Hold = null);
