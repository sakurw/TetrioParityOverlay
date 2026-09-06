namespace TetrioParity.Engine.Realtime;

/// <summary>Measured computation time in Stopwatch ticks; no artificial timing waits.</summary>
public sealed record RealtimeRecognitionDiagnostics(long Frames = 0,
    long NextCalls = 0, long NextTicks = 0, long HoldCalls = 0, long HoldTicks = 0,
    long BoardCalls = 0, long BoardTicks = 0, long RejectedContext = 0);
