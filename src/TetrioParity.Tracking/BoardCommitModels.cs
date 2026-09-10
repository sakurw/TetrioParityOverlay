using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;
using GameplayTetrominoGeometry = TetrioParity.Core.Gameplay.TetrominoGeometry;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using LockedPlacementTransition = TetrioParity.Core.ParityTracking.LockedPlacementTransition;
using RejectedSpinEvidence = TetrioParity.Core.ParityTracking.RejectedSpinEvidence;
using SpinEvidence = TetrioParity.Core.ParityTracking.SpinEvidence;
using SpinEvidenceContext = TetrioParity.Core.ParityTracking.SpinEvidenceContext;
using SpinEvidenceRejectionReason = TetrioParity.Core.ParityTracking.SpinEvidenceRejectionReason;

namespace TetrioParity.Tracking;

public enum BoardCommitOutcome
{
    InitialSeed,
    ConfirmedPrediction,
    AcceptedLegalRecovery,
    NoChange,
    RejectedOutOfOrder,
    AwaitingPostLockPixels,
    BufferedForOrdering,
    HistoryLost,
    RejectedUncorroborated,
}

public sealed record PendingBoardCommit(
    long Generation,
    long InputTimestampTicks,
    BoardSnapshot BoardBeforeLock,
    BoardSnapshot? ExpectedBoardAfterLock,
    CellKind? LockedPiece,
    IReadOnlyList<int> ClearedRowsBeforeCollapse,
    LockedPlacementTransition? PredictedPlacementTransition = null,
    SpinEvidence? SpinEvidence = null);

public sealed record BoardCommitResult(
    BoardCommitOutcome Outcome,
    bool IsCommitted,
    BoardSnapshot? Board,
    IReadOnlyList<int> ClearedRowsBeforeCollapse,
    long Generation,
    string Detail,
    LockedPlacementTransition? PlacementTransition = null,
    CellKind? LockedPiece = null)
{
    private IReadOnlyList<LockedPlacementTransition> _placementTransitions =
        Array.Empty<LockedPlacementTransition>();

    /// <summary>
    /// Gets every placement interpretation that survived the committed visual
    /// lineage checks. No candidate is selected merely because it was first.
    /// </summary>
    public IReadOnlyList<LockedPlacementTransition> PlacementTransitions
    {
        get => _placementTransitions;
        init => _placementTransitions = value is null || value.Count == 0
            ? Array.Empty<LockedPlacementTransition>()
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>Visual lineage metadata used for structured diagnostics.</summary>
    public long SessionId { get; init; }

    public long ParentBoardRevision { get; init; }

    public long BoardRevision { get; init; }

    public long VisualTimestampTicks { get; init; }

    /// <summary>Exact active-piece evidence committed from the same visual frame.</summary>
    public CellKind? VisualCurrentPiece { get; init; }

    public int PlacementCount { get; init; }

    public int GarbageRowsAdded { get; init; }
}

/// <summary>A structured external maneuver claim with its freshness context.</summary>
public sealed record CandidateSpinEvidenceEnvelope(
    SpinEvidence Evidence,
    SpinEvidenceContext Context);

/// <summary>
/// Supplies candidate-scoped maneuver evidence for visual-only locks, such as
/// replay metadata or a future active-piece trajectory recognizer.
/// </summary>
public interface ICandidateSpinEvidenceProvider
{
    CandidateSpinEvidenceEnvelope? Resolve(
        BoardObservation observation,
        BoardPlacementCandidate candidate,
        PlacementPoseEvidence visualPose,
        SpinEvidenceContext expectedContext);
}
