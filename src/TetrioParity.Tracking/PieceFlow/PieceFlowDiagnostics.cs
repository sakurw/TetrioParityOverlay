namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Bounded scalar counters; recording does not decide any piece-flow fact.</summary>
public sealed record PieceFlowDiagnostics(
    long InputEvents = 0,
    long NextObservations = 0,
    long ReplayPasses = 0,
    long ReplayedEvents = 0,
    long StaleRejections = 0,
    long ForeignRejections = 0,
    long DuplicateRejections = 0,
    int PeakHypotheses = 1,
    long HoldObservations = 0,
    long AuthoritativeLocks = 0,
    long EpochBoundaries = 0,
    long RepeatSuppressions = 0,
    long HypothesisCollapses = 0);
