using TetrioParity.Core.Domain;

namespace TetrioParity.Engine.Models;

public enum BoardEvidenceKind
{
    Unspecified,
    InitialConsensus,
    LegalPlacement,
    StableConsensus,
    HistoryLost,
    GarbageRise,
}

public sealed record BoardObservation(
    BoardSnapshot Board,
    double Confidence,
    long TimestampTicks,
    string SourceId,
    IReadOnlyList<int>? ClearedRowsBeforeCollapse = null,
    BoardEvidenceKind Evidence = BoardEvidenceKind.Unspecified,
    long QueueEpoch = 0,
    long ParentBoardRevision = 0,
    long BoardRevision = 0,
    long SessionId = 0,
    int PlacementCount = 1,
    int GarbageRowsAdded = 0);

public sealed record NextObservation(
    IReadOnlyList<CellKind> Pieces,
    double Confidence,
    long TimestampTicks,
    string ProfileId,
    long QueueEpoch = 0,
    long SessionId = 0);

public enum SyncState
{
    Mock,
    Tracking,
    Recovering,
    Unsynced,
    Suspended,
}

public sealed record AnalysisSnapshot(
    ParityAnalysis? Parity,
    IReadOnlyList<CellKind> NextQueue,
    double Confidence,
    SyncState SyncState,
    InputSignal? LastInput,
    long TimestampTicks)
{
    /// <summary>
    /// Axis derived from the latest authoritative board. It remains available
    /// while a board commit is pending or a confirmed board has no detected reference row.
    /// </summary>
    public int? BoardAxisColumn { get; init; }

    /// <summary>
    /// Reference row derived directly from the latest authoritative board.
    /// It is null when the selected axis is at an edge or no adjacent occupied
    /// pair exists on the same row.
    /// </summary>
    public int? BoardReferenceRow { get; init; }

    public int? AxisColumn => BoardAxisColumn ?? Parity?.AxisColumn;

    public int? AxisColumnNumber => AxisColumn is { } column ? column + 1 : null;

    public int? ReferenceRow => BoardReferenceRow ?? Parity?.ReferenceRow;

    public int? ReferenceRowNumber => ReferenceRow is { } row ? row + 1 : null;
}
