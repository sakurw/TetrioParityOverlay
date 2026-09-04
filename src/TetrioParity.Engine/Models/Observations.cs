using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;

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

/// <summary>
/// Describes the visual proof used to identify the currently controllable
/// tetromino without treating NEXT[0] as CURRENT.
/// </summary>
public enum CurrentPieceEvidenceSource
{
    RenderedActiveGhostPair,
}

/// <summary>
/// Candidate-independent CURRENT evidence captured with a board observation.
/// Session, queue epoch, and timestamp context are inherited from the owning
/// <see cref="BoardObservation"/> and must be reconciled before use.
/// </summary>
public sealed record CurrentPieceEvidence(
    CellKind Piece,
    CurrentPieceEvidenceSource Source,
    double Confidence);

/// <summary>
/// Immutable visual hypothesis for the one tetromino placement represented by
/// a legal board transition. Several candidates may describe the same observed
/// post-board; callers must retain the complete set until consensus is resolved.
/// </summary>
public sealed class BoardPlacementCandidate
{
    public BoardPlacementCandidate(
        BoardSnapshot beforeBoard,
        BoardSnapshot afterBoard,
        CellKind piece,
        IReadOnlyList<GridPoint> placedCells,
        IReadOnlyList<int> clearedRowsBeforeCollapse,
        PlacementPoseEvidence? poseEvidence = null)
    {
        BeforeBoard = beforeBoard ?? throw new ArgumentNullException(nameof(beforeBoard));
        AfterBoard = afterBoard ?? throw new ArgumentNullException(nameof(afterBoard));
        ArgumentNullException.ThrowIfNull(placedCells);
        ArgumentNullException.ThrowIfNull(clearedRowsBeforeCollapse);
        Piece = piece;
        PlacedCells = Array.AsReadOnly(placedCells.ToArray());
        ClearedRowsBeforeCollapse = Array.AsReadOnly(
            clearedRowsBeforeCollapse.ToArray());
        PoseEvidence = poseEvidence;
    }

    public BoardSnapshot BeforeBoard { get; }

    public BoardSnapshot AfterBoard { get; }

    public CellKind Piece { get; }

    public IReadOnlyList<GridPoint> PlacedCells { get; }

    public IReadOnlyList<int> ClearedRowsBeforeCollapse { get; }

    /// <summary>
    /// Gets the final placement pose derived from the four locked cells. This
    /// remains null when the visual footprint is not valid geometry for the
    /// advertised piece; the candidate can still participate in board sync.
    /// </summary>
    public PlacementPoseEvidence? PoseEvidence { get; }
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
    int GarbageRowsAdded = 0)
{
    private IReadOnlyList<BoardPlacementCandidate> _placementCandidates =
        Array.Empty<BoardPlacementCandidate>();

    /// <summary>
    /// Gets every visually valid placement hypothesis for this exact board
    /// transition. The collection is empty unless one non-garbage placement was
    /// isolated by the board tracker.
    /// </summary>
    public IReadOnlyList<BoardPlacementCandidate> PlacementCandidates
    {
        get => _placementCandidates;
        init => _placementCandidates = value is null || value.Count == 0
            ? Array.Empty<BoardPlacementCandidate>()
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>
    /// Gets CURRENT only when the rendered frame contains a complete active
    /// tetromino and its exact hard-drop ghost against this structural board.
    /// Missing evidence means unknown; callers must not fall back to NEXT[0].
    /// </summary>
    public CurrentPieceEvidence? CurrentPieceEvidence { get; init; }
}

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
    /// Gets terrain-transition telemetry produced only from the latest
    /// authoritative board commit. Raw observations never populate this value.
    /// </summary>
    public TerrainTransitionTelemetry? CommittedTerrainTransition { get; init; }

    /// <summary>
    /// Candidate-specific recognition for the current committed T boundary.
    /// This remains available even when spin classification or fixed-well
    /// parity is inconclusive.
    /// </summary>
    public TSpinRecognitionTelemetry? CurrentSpinRecognition { get; init; }

    /// <summary>
    /// Gets the latest-context T-spin construction search. A searching or
    /// unavailable value intentionally suppresses presentation of retained
    /// historical T-spin telemetry for the current decision boundary.
    /// </summary>
    public DecisionAnalysisTelemetry? CurrentDecisionAnalysis { get; init; }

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
