using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;

namespace TetrioParity.Core.ParityTracking;

/// <summary>Identifies a zero-based cell in a locked board.</summary>
/// <param name="X">The column, increasing from left to right.</param>
/// <param name="Y">The row, increasing from the floor upward.</param>
public readonly record struct GridPoint(int X, int Y)
{
    /// <summary>Converts a coordinate tuple to a grid point.</summary>
    public static implicit operator GridPoint((int X, int Y) value) =>
        new(value.X, value.Y);
}

/// <summary>
/// Defines the axis and reference row used for one checkerboard recount.
/// Both coordinates are zero based.
/// </summary>
public readonly record struct ParityFrame(int AxisColumn, int ReferenceRow);

/// <summary>Origin of a maneuver claim before candidate-specific reconciliation.</summary>
public enum SpinEvidenceProvenance : byte
{
    Input,
    ReplayMetadata,
    VisualTrajectory,
}

/// <summary>
/// Optional gameplay evidence kept as metadata. None of these values selects a
/// parity formula; the transition engine uses the actual locked cells and rows.
/// </summary>
public sealed record SpinEvidence
{
    /// <summary>Gets the adapter that supplied this maneuver evidence.</summary>
    public SpinEvidenceProvenance Provenance { get; init; } =
        SpinEvidenceProvenance.Input;

    /// <summary>Gets whether the last successful action was a rotation.</summary>
    public bool LastSuccessfulActionWasRotation { get; init; }

    /// <summary>Gets the final rotation as clockwise quarter turns from spawn.</summary>
    public int? FinalRotationQuarterTurns { get; init; }

    /// <summary>Gets the final piece origin when supplied by the tracker.</summary>
    public GridPoint? FinalOrigin { get; init; }

    /// <summary>Gets the orientation immediately before the final successful rotation.</summary>
    public int? FromRotationQuarterTurns { get; init; }

    /// <summary>
    /// Gets the piece origin immediately after the final successful rotation.
    /// This can differ from <see cref="FinalOrigin"/> when a predicted hard drop
    /// descends after the rotation.
    /// </summary>
    public GridPoint? RotationEndOrigin { get; init; }

    /// <summary>
    /// Gets the zero-based overall rotation-test index, including the direct
    /// test at index zero, when supplied by the tracker.
    /// </summary>
    public int? KickIndex { get; init; }

    /// <summary>Gets the successful rotation translation in bottom-up coordinates.</summary>
    public KickOffset? RotationKickOffset { get; init; }

    /// <summary>
    /// Gets the kick ordinal used by TETR.IO's source tables, excluding the
    /// direct test. A direct rotation therefore has no such ordinal.
    /// </summary>
    public int? DirectExcludedKickIndex { get; init; }

    /// <summary>Gets the movement profile that qualified the kick evidence.</summary>
    public string? MovementRuleProfileId { get; init; }

    /// <summary>Gets the normalized, profile-qualified final rotation edge.</summary>
    public RotationKickEvidence? FinalRotationKick { get; init; }

    /// <summary>Gets an optional tracker classification of a mini spin.</summary>
    public bool? IsMini { get; init; }
}

/// <summary>
/// Why a structured maneuver claim was retained for diagnostics but was not
/// trusted as the final action of this visual placement candidate.
/// </summary>
public enum SpinEvidenceRejectionReason : byte
{
    Incomplete,
    PoseOrKickMismatch,
    UnsupportedMovementProfile,
    ContextMismatch,
}

/// <summary>
/// Stable lock-boundary identity used to prevent evidence from one visual
/// observation or generation being reused by another.
/// </summary>
public readonly record struct SpinEvidenceContext(
    long SessionId,
    long ParentBoardRevision,
    long BoardRevision,
    long Generation,
    long TimestampTicks);

/// <summary>
/// Candidate-scoped evidence rejected during the visual commit boundary.
/// The evidence remains diagnostic-only and can never qualify a spin.
/// </summary>
public sealed record RejectedSpinEvidence(
    SpinEvidence Evidence,
    SpinEvidenceRejectionReason Reason,
    SpinEvidenceContext? ClaimedContext = null,
    SpinEvidenceContext? ExpectedContext = null);

/// <summary>Display-only label derived from the actual number of full rows.</summary>
public enum SpinClearDisplayKind
{
    /// <summary>Zero, four, or another unsupported number of cleared rows.</summary>
    Other,

    /// <summary>Exactly one row was cleared.</summary>
    Single,

    /// <summary>Exactly two rows were cleared.</summary>
    Double,

    /// <summary>Exactly three rows were cleared.</summary>
    Triple,
}

/// <summary>Describes whether an affine result is safe to consume.</summary>
public enum TransitionScopeStatus
{
    /// <summary>The raw affine prediction and direct recount agree exactly.</summary>
    ExactAffine,

    /// <summary>Only direct recount is valid; no reusable affine map is exposed.</summary>
    DirectRecountOnly,

    /// <summary>More than one equally valid interpretation remains.</summary>
    Ambiguous,

    /// <summary>The event is valid gameplay but outside the fixed-well model.</summary>
    OutOfScope,

    /// <summary>The supplied geometry or before/after evidence is inconsistent.</summary>
    Invalid,
}

/// <summary>Names all eight projected affine maps q'=sign*q+offset mod 4.</summary>
public enum ProjectedTransitionClass
{
    /// <summary>q'=q.</summary>
    R0,
    /// <summary>q'=q+1.</summary>
    R1,
    /// <summary>q'=q+2.</summary>
    R2,
    /// <summary>q'=q+3.</summary>
    R3,
    /// <summary>q'=-q.</summary>
    F0,
    /// <summary>q'=-q+1.</summary>
    F1,
    /// <summary>q'=-q+2.</summary>
    F2,
    /// <summary>q'=-q+3.</summary>
    F3,
}

/// <summary>Classifies a validated projected transform as R0-R3 or F0-F3.</summary>
public static class ProjectedTransitionClassifier
{
    /// <summary>Returns the R/F class implied solely by sign and offset.</summary>
    public static ProjectedTransitionClass Classify(ProjectedTransform transform)
    {
        if (transform.Sign is not (1 or -1) || (uint)transform.Offset > 3u)
        {
            throw new ArgumentOutOfRangeException(
                nameof(transform),
                transform,
                "Projected transforms require Sign=+1/-1 and Offset=0..3.");
        }

        var value = transform.Offset + (transform.Sign < 0 ? 4 : 0);
        return (ProjectedTransitionClass)value;
    }
}

/// <summary>Immutable evidence for one locked placement transition.</summary>
public sealed record LockedPlacementTransition
{
    private IReadOnlyList<RejectedSpinEvidence> _rejectedSpinEvidence =
        Array.Empty<RejectedSpinEvidence>();

    /// <summary>Creates a placement from authoritative before/after boards.</summary>
    public LockedPlacementTransition(
        BoardSnapshot beforeBoard,
        BoardSnapshot afterBoard,
        CellKind piece,
        IReadOnlyList<GridPoint> placedCells,
        IReadOnlyList<int> clearedRows,
        SpinEvidence? spinEvidence = null,
        PlacementPoseEvidence? poseEvidence = null)
    {
        BeforeBoard = beforeBoard ?? throw new ArgumentNullException(nameof(beforeBoard));
        AfterBoard = afterBoard ?? throw new ArgumentNullException(nameof(afterBoard));
        Piece = piece;
        PlacedCells = Freeze(placedCells, nameof(placedCells));
        ClearedRows = Freeze(clearedRows, nameof(clearedRows));
        SpinEvidence = spinEvidence;
        PoseEvidence = poseEvidence;
    }

    /// <summary>Gets the locked field immediately before the placement.</summary>
    public BoardSnapshot BeforeBoard { get; }

    /// <summary>Gets the supplied locked field after placement and collapse.</summary>
    public BoardSnapshot AfterBoard { get; }

    /// <summary>Gets the placed tetromino kind.</summary>
    public CellKind Piece { get; }

    /// <summary>Gets the four final locked-cell coordinates.</summary>
    public IReadOnlyList<GridPoint> PlacedCells { get; }

    /// <summary>Gets the clear rows supplied by the tracker.</summary>
    public IReadOnlyList<int> ClearedRows { get; }

    /// <summary>Gets optional spin metadata, which never selects the formula.</summary>
    public SpinEvidence? SpinEvidence { get; }

    /// <summary>
    /// Gets the optional final pose reconstructed independently from the four
    /// locked cells. Missing pose evidence does not invalidate board lineage.
    /// </summary>
    public PlacementPoseEvidence? PoseEvidence { get; }

    /// <summary>
    /// Gets structured maneuver claims rejected for this candidate. Keeping
    /// them separate prevents a claim for one pose/context from becoming
    /// authoritative for another while preserving the exact failure reason.
    /// </summary>
    public IReadOnlyList<RejectedSpinEvidence> RejectedSpinEvidence
    {
        get => _rejectedSpinEvidence;
        init => _rejectedSpinEvidence = value is null || value.Count == 0
            ? Array.Empty<RejectedSpinEvidence>()
            : new ReadOnlyCollection<RejectedSpinEvidence>(value.ToArray());
    }

    private static IReadOnlyList<T> Freeze<T>(IReadOnlyList<T> values, string name)
    {
        ArgumentNullException.ThrowIfNull(values, name);
        return new ReadOnlyCollection<T>(values.ToArray());
    }
}

/// <summary>Immutable request for the common terrain transition pipeline.</summary>
public sealed record TerrainTransitionRequest
{
    /// <summary>Creates a request and snapshots the candidate frame list.</summary>
    public TerrainTransitionRequest(
        LockedPlacementTransition placement,
        IReadOnlyList<ParityFrame> targetFrames,
        int? expectedAxisColumn = null)
    {
        Placement = placement ?? throw new ArgumentNullException(nameof(placement));
        ArgumentNullException.ThrowIfNull(targetFrames);
        TargetFrames = new ReadOnlyCollection<ParityFrame>(targetFrames.ToArray());
        ExpectedAxisColumn = expectedAxisColumn;
    }

    /// <summary>Gets the authoritative placement evidence.</summary>
    public LockedPlacementTransition Placement { get; }

    /// <summary>Gets every next-terrain frame candidate; order is preserved.</summary>
    public IReadOnlyList<ParityFrame> TargetFrames { get; }

    /// <summary>
    /// Gets an independently known fixed-well axis. This resolves the otherwise
    /// underdetermined floor-level case, but never overrides contradictory rows.
    /// </summary>
    public int? ExpectedAxisColumn { get; }
}

/// <summary>Result for one requested next-terrain frame.</summary>
public sealed record TargetTerrainTransition
{
    /// <summary>Creates a candidate result. Non-exact affine fields may be null.</summary>
    public TargetTerrainTransition(
        ParityFrame targetFrame,
        ParityAnalysis? targetParity,
        PtTransform? rebaseTransform,
        PtTransform? totalTransform,
        ProjectedTransform? projection,
        ProjectedTransitionClass? transitionClass,
        TransitionScopeStatus scopeStatus,
        string? diagnostic)
    {
        TargetFrame = targetFrame;
        TargetParity = targetParity;
        RebaseTransform = rebaseTransform;
        TotalTransform = totalTransform;
        Projection = projection;
        TransitionClass = transitionClass;
        ScopeStatus = scopeStatus;
        Diagnostic = diagnostic;
    }

    /// <summary>Gets the candidate frame exactly as supplied.</summary>
    public ParityFrame TargetFrame { get; }
    /// <summary>Gets the direct recount in the target frame when valid.</summary>
    public ParityAnalysis? TargetParity { get; }
    /// <summary>Gets the source-event-frame to target-frame map when exact.</summary>
    public PtTransform? RebaseTransform { get; }
    /// <summary>Gets Compose(rebase,event) when exact.</summary>
    public PtTransform? TotalTransform { get; }
    /// <summary>Gets the projection of <see cref="TotalTransform"/> when exact.</summary>
    public ProjectedTransform? Projection { get; }
    /// <summary>Gets the R0-R3/F0-F3 class when exact.</summary>
    public ProjectedTransitionClass? TransitionClass { get; }
    /// <summary>Gets this candidate's fail-closed status.</summary>
    public TransitionScopeStatus ScopeStatus { get; }
    /// <summary>Gets an actionable reason when this candidate is not exact.</summary>
    public string? Diagnostic { get; }
}

/// <summary>Complete output of the unified locked-T transition engine.</summary>
public sealed record TerrainTransitionResult
{
    /// <summary>Creates an immutable result. Affine fields are null when unsafe.</summary>
    public TerrainTransitionResult(
        int actualClearCount,
        SpinClearDisplayKind displayKind,
        ParityFrame? eventFrame,
        ParityAnalysis? sourceParity,
        ParityAnalysis? canonicalPostParity,
        PtVector? placedPieceContribution,
        PtTransform? eventTransform,
        ProjectedTransform? eventProjection,
        ProjectedTransitionClass? eventClass,
        IReadOnlyList<TargetTerrainTransition> targets,
        IReadOnlyList<int> actualClearedRows,
        TransitionScopeStatus scopeStatus,
        string? diagnostic,
        SpinEvidence? spinEvidence = null)
    {
        ActualClearCount = actualClearCount;
        DisplayKind = displayKind;
        EventFrame = eventFrame;
        SourceParity = sourceParity;
        CanonicalPostParity = canonicalPostParity;
        PlacedPieceContribution = placedPieceContribution;
        EventTransform = eventTransform;
        EventProjection = eventProjection;
        EventClass = eventClass;
        ArgumentNullException.ThrowIfNull(targets);
        Targets = new ReadOnlyCollection<TargetTerrainTransition>(targets.ToArray());
        ArgumentNullException.ThrowIfNull(actualClearedRows);
        ActualClearedRows = new ReadOnlyCollection<int>(actualClearedRows.ToArray());
        ScopeStatus = scopeStatus;
        Diagnostic = diagnostic;
        SpinEvidence = spinEvidence;
    }

    /// <summary>Gets the detected number of full rows.</summary>
    public int ActualClearCount { get; }
    /// <summary>Gets a display label derived only from <see cref="ActualClearCount"/>.</summary>
    public SpinClearDisplayKind DisplayKind { get; }
    /// <summary>Gets the canonical fixed-well event frame when uniquely known.</summary>
    public ParityFrame? EventFrame { get; }
    /// <summary>Gets the direct raw source recount when a frame is known.</summary>
    public ParityAnalysis? SourceParity { get; }
    /// <summary>Gets the direct post-collapse recount in the event frame.</summary>
    public ParityAnalysis? CanonicalPostParity { get; }
    /// <summary>Gets the raw placed-cell contribution when calculated.</summary>
    public PtVector? PlacedPieceContribution { get; }
    /// <summary>Gets the verified event transform, never a placeholder identity.</summary>
    public PtTransform? EventTransform { get; }
    /// <summary>Gets the event transform's four-state projection when verified.</summary>
    public ProjectedTransform? EventProjection { get; }
    /// <summary>Gets the verified event R/F class.</summary>
    public ProjectedTransitionClass? EventClass { get; }
    /// <summary>Gets all requested candidates; the engine never selects one.</summary>
    public IReadOnlyList<TargetTerrainTransition> Targets { get; }
    /// <summary>Gets the rows actually detected before collapse.</summary>
    public IReadOnlyList<int> ActualClearedRows { get; }
    /// <summary>
    /// Gets the aggregate fail-closed status for the event and every requested
    /// target candidate.
    /// </summary>
    public TransitionScopeStatus ScopeStatus { get; }
    /// <summary>Gets an actionable diagnostic when available.</summary>
    public string? Diagnostic { get; }
    /// <summary>Gets passthrough spin metadata.</summary>
    public SpinEvidence? SpinEvidence { get; }
}

/// <summary>Describes agreement across all exact target-frame candidates.</summary>
public enum TransitionConsensusStatus
{
    /// <summary>All candidates have one exact raw target state.</summary>
    Confirmed,
    /// <summary>Raw states vary, but all candidates belong to one PTT group.</summary>
    GroupConfirmed,
    /// <summary>Several valid outcomes remain and must be presented as conditions.</summary>
    Conditional,
    /// <summary>No safe conclusion is available.</summary>
    Unknown,
}

/// <summary>Frame-independent quality of a directly recounted post-spin terrain.</summary>
public enum TransitionTerrainQuality
{
    Unknown,
    BothSidesDisturbed,
    OneSideDisturbed,
    Balanced,
}

/// <summary>
/// Agreement strength for quality when candidates cannot share raw coordinates.
/// </summary>
public enum TransitionQualityConsensusStatus
{
    Unknown,
    QualityConfirmed,
    Conditional,
}

/// <summary>Fail-closed consensus across target-frame candidates.</summary>
public sealed record TransitionConsensus(
    TransitionConsensusStatus Status,
    PtVector? ConfirmedRawState,
    ProjectedParity? ConfirmedProjectedState,
    PttGroup? ConfirmedGroup,
    string? Diagnostic,
    TransitionQualityConsensusStatus QualityStatus =
        TransitionQualityConsensusStatus.Unknown,
    TransitionTerrainQuality ConfirmedQuality =
        TransitionTerrainQuality.Unknown);
