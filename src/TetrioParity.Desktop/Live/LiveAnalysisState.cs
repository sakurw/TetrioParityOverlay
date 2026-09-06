using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Desktop.Live;

public enum LiveSessionPhase { Stopped, Running, Stopping, Faulted }

/// <summary>Immutable lifecycle notification; no UI controls or dispatchers cross this boundary.</summary>
public sealed record LiveAnalysisState(LiveSessionPhase Phase, string Component, string? Error = null);

public sealed record LiveSessionCompletion(Exception? Failure, string Component);

public sealed record LiveObservationContext(
    object? Host, object? InputSource, LatestDecisionAnalysisCoordinator? Decisions,
    TetrioVisionSessionState? Vision, long SessionId, long ResetAtTicks, bool Ready);

public sealed record LiveInputObservation(InputSignal Signal, bool IsRetry, bool Accepted, long RetrySessionId);
