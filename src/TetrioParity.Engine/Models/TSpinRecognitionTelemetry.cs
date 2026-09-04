using System.Collections.ObjectModel;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;

namespace TetrioParity.Engine.Models;

/// <summary>How strongly one retained placement is known to be a T-spin.</summary>
public enum SpinRecognitionStatus
{
    ConfirmedFull,
    ConfirmedMini,
    RotationEndReachable,
    GeometryOnly,
    Ambiguous,
    NotSpin,
    UnsupportedRule,
}

/// <summary>The strongest evidence source that supports one recognition.</summary>
public enum SpinEvidenceSource
{
    InputReconciled,
    ReplayMetadata,
    VisualTrajectory,
    GeometryAndReachability,
    GeometryOnly,
    Missing,
}

/// <summary>Aggregate interpretation across all retained visual candidates.</summary>
public enum SpinRecognitionConsensus
{
    ConfirmedFull,
    ConfirmedMini,
    SpinConfirmedClassificationConditional,
    RotationEndReachable,
    GeometryOnly,
    Conditional,
    Ambiguous,
    NotSpin,
    UnsupportedRule,
}

/// <summary>The last recognition stage completed for the committed boundary.</summary>
public enum SpinRecognitionStage
{
    LockBoundaryObserved,
    PlacementReconstructed,
    PoseResolved,
    ReachabilityChecked,
    RotationEvidenceReconciled,
    SpinRuleEvaluated,
    TerrainTransitionEvaluated,
}

/// <summary>Stable reason codes used by diagnostics and the detail UI.</summary>
public enum SpinRecognitionFailureReason
{
    None,
    NoPlacementProvenance,
    MultiPlacementBatch,
    GarbageCombinedWithLock,
    MissingRotationEvidence,
    PoseEvidenceMismatch,
    EvidenceContextMismatch,
    UnsupportedMovementProfile,
    UnsupportedSpinRuleProfile,
    StaticPlacementUnreachable,
    MixedCandidateKinds,
    MixedCandidateSpinStatus,
    HiddenRowsUnproven,
    HistoryLost,
    ParityFixedWellOutOfScope,
    ParityFrameAmbiguous,
    EventRecountMismatch,
}

/// <summary>Candidate-specific spin and terrain interpretation.</summary>
public sealed record CandidateSpinRecognition(
    LockedPlacementTransition Placement,
    SpinRecognitionStatus Status,
    SpinEvidenceSource EvidenceSource,
    PlacementPoseEvidence? Pose,
    bool IsReachable,
    TSpinRuleResult? RuleResult,
    TerrainTransitionResult? ParityTransition,
    string? Diagnostic);

/// <summary>
/// Non-null diagnostics for every committed T boundary, including cases where
/// spin or parity certainty cannot be established.
/// </summary>
public sealed class TSpinRecognitionTelemetry
{
    public TSpinRecognitionTelemetry(
        long? contextId,
        IReadOnlyList<CandidateSpinRecognition> candidates,
        SpinRecognitionConsensus consensus,
        SpinRecognitionStage lastCompletedStage,
        IReadOnlyList<SpinRecognitionFailureReason> reasons,
        string? diagnostic,
        string? movementRuleProfileId = null,
        string? spinRuleProfileId = null)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        ArgumentNullException.ThrowIfNull(reasons);
        ContextId = contextId;
        Candidates = new ReadOnlyCollection<CandidateSpinRecognition>(
            candidates.ToArray());
        Consensus = consensus;
        LastCompletedStage = lastCompletedStage;
        Reasons = new ReadOnlyCollection<SpinRecognitionFailureReason>(
            reasons.Distinct().ToArray());
        Diagnostic = diagnostic;
        MovementRuleProfileId = movementRuleProfileId;
        SpinRuleProfileId = spinRuleProfileId;
    }

    public long? ContextId { get; }

    public IReadOnlyList<CandidateSpinRecognition> Candidates { get; }

    public SpinRecognitionConsensus Consensus { get; }

    public SpinRecognitionStage LastCompletedStage { get; }

    public IReadOnlyList<SpinRecognitionFailureReason> Reasons { get; }

    public string? Diagnostic { get; }

    public string? MovementRuleProfileId { get; }

    public string? SpinRuleProfileId { get; }
}

/// <summary>One pass result that keeps spin and parity conclusions separate.</summary>
public sealed record CommittedPlacementAnalysis(
    TSpinRecognitionTelemetry SpinRecognition,
    TerrainTransitionTelemetry? TerrainTransition);
