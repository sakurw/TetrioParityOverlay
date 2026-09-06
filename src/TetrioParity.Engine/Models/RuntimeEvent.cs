namespace TetrioParity.Engine.Models;

public abstract record RuntimeEvent(long TimestampTicks);

public sealed record BoardObserved(BoardObservation Observation)
    : RuntimeEvent(Observation.TimestampTicks);

public sealed record NextObserved(NextObservation Observation)
    : RuntimeEvent(Observation.TimestampTicks);

/// <summary>Transport event only; AnalysisReducer does not own HOLD state.</summary>
public sealed record HoldObserved(HoldObservation Observation)
    : RuntimeEvent(Observation.TimestampTicks);

public sealed record InputObserved(InputSignal Signal)
    : RuntimeEvent(Signal.TimestampTicks);

public sealed record RuntimeSuspended(long AtTicks)
    : RuntimeEvent(AtTicks);
