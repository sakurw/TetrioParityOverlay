namespace TetrioParity.Engine.Realtime;

/// <summary>End of an analyzed capture, including frames that published no observations.</summary>
public sealed record RealtimeFrameProcessed(long SourceTimestampTicks, long CaptureCompletedAtTicks);
