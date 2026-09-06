namespace TetrioParity.Search.Evaluation;

/// <summary>Measured pose counts, not route multiplicities or a coverage certificate.</summary>
public sealed record TSpinStageCounters(long ReachableLocks = 0, long RotationEndedLocks = 0,
    long SpinValid = 0, long ClearValid = 0, long ParityEvaluated = 0);

/// <summary>Same pipeline restricted to poses geometrically completing this many rows.</summary>
public sealed record TSpinClearStageCounters(int ClearCount, TSpinStageCounters Stages);
