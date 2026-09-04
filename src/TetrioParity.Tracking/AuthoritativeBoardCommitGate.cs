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

/// <summary>
/// Keeps input-derived boards as hypotheses and advances the authoritative board
/// only after post-lock visual evidence confirms the next visual transition.
/// Hard Drop generations, NEXT queue epochs, and visual transitions deliberately
/// use separate identifiers because HOLD and missed NEXT frames break 1:1 mapping.
/// </summary>
public sealed class AuthoritativeBoardCommitGate
{
    private static readonly IFinalRotationEdgeResolver FinalRotationEdges =
        new FinalRotationEdgeResolver();

    private readonly MovementRuleProfile _movementRules;
    private readonly IReadOnlyList<ICandidateSpinEvidenceProvider> _spinEvidenceProviders;
    private readonly Queue<PendingBoardCommit> _pending = new();
    private readonly List<BoardObservation> _bufferedLegalObservations = [];
    private readonly Queue<UnmatchedVisualLock> _unmatchedVisualLocks = new();
    private BoardSnapshot? _committedBoard;
    private long _committedAtTicks = long.MinValue;
    private long _committedVisualRevision;
    private long _nextGeneration;
    private int _missingParentObservationCount;
    private bool _requiresHistoryRecovery;

    public AuthoritativeBoardCommitGate(
        MovementRuleProfile? movementRules = null,
        IEnumerable<ICandidateSpinEvidenceProvider>? spinEvidenceProviders = null)
    {
        _movementRules = movementRules ?? MovementRuleProfile.TetrioSrsPlus;
        _spinEvidenceProviders = Array.AsReadOnly(
            spinEvidenceProviders?.ToArray() ??
            Array.Empty<ICandidateSpinEvidenceProvider>());
    }

    public BoardSnapshot? CommittedBoard => _committedBoard;

    public long CommittedAtTicks => _committedAtTicks;

    public long CommittedVisualRevision => _committedVisualRevision;

    public int PendingCount => _pending.Count;

    public int BufferedObservationCount => _bufferedLegalObservations.Count;

    public bool RequiresHistoryRecovery => _requiresHistoryRecovery;

    public PendingBoardCommit? BeginLock(InputSignal signal, TrackingUpdate? prediction = null)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.Action != GameAction.HardDrop ||
            signal.Transition != KeyTransition.Down ||
            _requiresHistoryRecovery ||
            _committedBoard is null)
        {
            return null;
        }

        while (_unmatchedVisualLocks.Count > 0 &&
               _unmatchedVisualLocks.Peek().TimestampTicks + InputVisualSkewToleranceTicks <
               signal.TimestampTicks)
        {
            _unmatchedVisualLocks.Dequeue();
        }

        if (_unmatchedVisualLocks.Count > 0)
        {
            _unmatchedVisualLocks.Dequeue();
            return null;
        }

        var predictedLock = prediction is { Kind: TrackingEventKind.Locked or TrackingEventKind.LinesCleared }
            ? prediction.Snapshot.LastLock
            : null;
        var expectedBoard = predictedLock is null ? null : prediction!.Snapshot.Board;
        var boardBeforeLock = _pending.LastOrDefault()?.ExpectedBoardAfterLock ?? _committedBoard;
        var predictedPlacement = CreatePredictedPlacementTransition(
            boardBeforeLock,
            expectedBoard,
            predictedLock);
        var pending = new PendingBoardCommit(
            ++_nextGeneration,
            signal.TimestampTicks,
            boardBeforeLock,
            expectedBoard,
            predictedLock?.Piece,
            FreezeRows(predictedLock?.ClearedRows),
            predictedPlacement,
            predictedLock?.SpinEvidence);
        _pending.Enqueue(pending);
        return pending;
    }

    public BoardCommitResult? TryCommitBuffered()
    {
        if (_requiresHistoryRecovery)
        {
            return HistoryLostResult();
        }

        if (_bufferedLegalObservations.Count == 0)
        {
            return null;
        }

        while (_bufferedLegalObservations.Count > 0)
        {
            var observation = _bufferedLegalObservations[0];
            if (GetLineageStatus(observation) == VisualLineageStatus.Gap)
            {
                return null;
            }

            if (_pending.Count == 0)
            {
                _bufferedLegalObservations.RemoveAt(0);
                if (GetLineageStatus(observation) == VisualLineageStatus.Next &&
                    observation.Evidence == BoardEvidenceKind.LegalPlacement)
                {
                    return CommitVisualWithoutIntent(observation);
                }

                continue;
            }

            _bufferedLegalObservations.RemoveAt(0);
            if (!HasVisualLineage(observation) &&
                observation.TimestampTicks < _pending.Peek().InputTimestampTicks)
            {
                continue;
            }

            return ObservePending(observation);
        }

        return null;
    }

    public BoardCommitResult Observe(BoardObservation observation, bool allowRecovery)
    {
        ArgumentNullException.ThrowIfNull(observation);
        ValidateBoard(observation.Board);

        if (_requiresHistoryRecovery)
        {
            return HistoryLostResult();
        }

        if (_committedBoard is null)
        {
            return Commit(
                observation,
                observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
                BoardCommitOutcome.InitialSeed,
                generation: 0,
                "Initial two-frame board consensus committed.");
        }

        if (observation.TimestampTicks < _committedAtTicks)
        {
            return Reject(
                BoardCommitOutcome.RejectedOutOfOrder,
                "Capture predates the last committed board.");
        }

        if (_pending.Count > 0)
        {
            return ObservePending(observation);
        }

        if (HasSameOccupancy(observation.Board, _committedBoard))
        {
            _committedAtTicks = Math.Max(_committedAtTicks, observation.TimestampTicks);
            return Reject(BoardCommitOutcome.NoChange, "Observation matches the committed board.");
        }

        var lineage = GetLineageStatus(observation);
        if (lineage == VisualLineageStatus.Stale)
        {
            return Reject(
                BoardCommitOutcome.RejectedOutOfOrder,
                $"Visual transition V{observation.BoardRevision} was already committed.");
        }

        if (lineage == VisualLineageStatus.Invalid)
        {
            return Reject(
                BoardCommitOutcome.RejectedUncorroborated,
                "Visual transition lineage is invalid.");
        }

        if (lineage == VisualLineageStatus.Next &&
            observation.Evidence == BoardEvidenceKind.GarbageRise)
        {
            return CommitGarbageRise(observation);
        }

        if (lineage == VisualLineageStatus.Next &&
            observation.Evidence == BoardEvidenceKind.LegalPlacement)
        {
            return CommitVisualWithoutIntent(observation);
        }

        if (allowRecovery &&
            lineage != VisualLineageStatus.Gap &&
            observation.Evidence == BoardEvidenceKind.LegalPlacement)
        {
            _ = TryCreateVisualPlacementTransitions(
                observation,
                observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
                out var placementTransitions);
            return Commit(
                observation,
                observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
                BoardCommitOutcome.AcceptedLegalRecovery,
                generation: 0,
                "A unique legal placement restored authoritative tracking.",
                placementTransitions);
        }

        if (observation.Evidence == BoardEvidenceKind.LegalPlacement)
        {
            if (lineage == VisualLineageStatus.Gap)
            {
                return BufferGapOrRequireHistoryRecovery(observation, generation: 0);
            }

            BufferLegalObservation(observation);
            return Reject(
                BoardCommitOutcome.BufferedForOrdering,
                "Legal visual evidence arrived before its Hard Drop callback and was buffered.");
        }

        return Reject(
            BoardCommitOutcome.RejectedUncorroborated,
            "Board changed without a matching lock generation or legal recovery request.");
    }

    public void Reset()
    {
        _pending.Clear();
        _bufferedLegalObservations.Clear();
        _unmatchedVisualLocks.Clear();
        _committedBoard = null;
        _committedAtTicks = long.MinValue;
        _committedVisualRevision = 0;
        _nextGeneration = 0;
        _missingParentObservationCount = 0;
        _requiresHistoryRecovery = false;
    }

    private BoardCommitResult ObservePending(BoardObservation observation)
    {
        var pending = _pending.Peek();
        if (!HasVisualLineage(observation) &&
            observation.TimestampTicks < pending.InputTimestampTicks)
        {
            return Reject(
                BoardCommitOutcome.RejectedOutOfOrder,
                $"Capture predates lock generation {pending.Generation}.",
                pending.Generation);
        }

        if (_committedBoard is not null && HasSameOccupancy(observation.Board, _committedBoard))
        {
            return Reject(
                BoardCommitOutcome.AwaitingPostLockPixels,
                $"Generation {pending.Generation} still shows the pre-lock field.",
                pending.Generation);
        }

        var lineage = GetLineageStatus(observation);
        if (lineage == VisualLineageStatus.Stale)
        {
            return Reject(
                BoardCommitOutcome.RejectedOutOfOrder,
                $"Visual transition V{observation.BoardRevision} was already committed.",
                pending.Generation);
        }

        if (lineage == VisualLineageStatus.Gap)
        {
            if (observation.Evidence == BoardEvidenceKind.LegalPlacement)
            {
                return BufferGapOrRequireHistoryRecovery(observation, pending.Generation);
            }

            return Reject(
                BoardCommitOutcome.RejectedUncorroborated,
                $"Visual parent V{observation.ParentBoardRevision} is ahead of committed V{_committedVisualRevision}.",
                pending.Generation);
        }

        if (lineage == VisualLineageStatus.Invalid)
        {
            return Reject(
                BoardCommitOutcome.RejectedUncorroborated,
                "Visual transition lineage is invalid.",
                pending.Generation);
        }

        if (lineage == VisualLineageStatus.Next &&
            observation.Evidence == BoardEvidenceKind.GarbageRise)
        {
            return CommitGarbageRise(observation);
        }

        if (observation.PlacementCount == 1 &&
            pending.ExpectedBoardAfterLock is not null &&
            HasSameOccupancy(observation.Board, pending.ExpectedBoardAfterLock))
        {
            var observedClears = observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>();
            var visualTransitionIsAuthoritative =
                observation.Evidence == BoardEvidenceKind.LegalPlacement &&
                lineage == VisualLineageStatus.Next;
            if (!visualTransitionIsAuthoritative &&
                observedClears.Count > 0 &&
                pending.ClearedRowsBeforeCollapse.Count > 0 &&
                !observedClears.Order().SequenceEqual(pending.ClearedRowsBeforeCollapse.Order()))
            {
                return Reject(
                    BoardCommitOutcome.RejectedUncorroborated,
                    $"Generation {pending.Generation} has conflicting line-clear evidence.",
                    pending.Generation);
            }

            _pending.Dequeue();
            var clears = visualTransitionIsAuthoritative || observedClears.Count > 0
                ? observedClears
                : pending.ClearedRowsBeforeCollapse;
            var confirmedTransitions = CreateConfirmedPlacementTransitions(
                pending,
                observation,
                clears,
                visualTransitionIsAuthoritative);
            return Commit(
                observation,
                clears,
                BoardCommitOutcome.ConfirmedPrediction,
                pending.Generation,
                $"Generation {pending.Generation} matched the predicted post-lock occupancy.",
                confirmedTransitions,
                pending.LockedPiece);
        }

        if (observation.Evidence != BoardEvidenceKind.LegalPlacement)
        {
            return Reject(
                BoardCommitOutcome.RejectedUncorroborated,
                $"Generation {pending.Generation} has no unique legal placement evidence.",
                pending.Generation);
        }

        // The visual lineage proves that this is exactly one successor of the
        // committed board, so it consumes the oldest outstanding lock intent.
        _ = TryCreateVisualPlacementTransitions(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            out var recoveryTransitions,
            pending.SpinEvidence,
            pending.Generation);
        var consumedGeneration = ConsumePendingForVisualSpan(observation);
        return Commit(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            BoardCommitOutcome.AcceptedLegalRecovery,
            consumedGeneration,
            $"Generation {consumedGeneration} used visual transition " +
            $"V{observation.ParentBoardRevision}->V{observation.BoardRevision} instead of the input hypothesis.",
            recoveryTransitions,
            observation.PlacementCount == 1 ? pending.LockedPiece : null);
    }

    private BoardCommitResult Commit(
        BoardObservation observation,
        IReadOnlyList<int> clearedRows,
        BoardCommitOutcome outcome,
        long generation,
        string detail,
        IReadOnlyList<LockedPlacementTransition>? placementTransitions = null,
        CellKind? lockedPiece = null)
    {
        var frozenTransitions = FreezeTransitions(placementTransitions);
        lockedPiece ??= frozenTransitions
            .Select(static transition => transition.Piece)
            .Distinct()
            .Take(2)
            .ToArray() is [var onlyPiece]
                ? onlyPiece
                : null;
        _committedBoard = observation.Board;
        _committedAtTicks = Math.Max(_committedAtTicks, observation.TimestampTicks);
        _missingParentObservationCount = 0;
        if (observation.BoardRevision > 0)
        {
            _committedVisualRevision = observation.BoardRevision;
        }

        _bufferedLegalObservations.RemoveAll(buffered =>
            observation.BoardRevision > 0 && buffered.BoardRevision > 0
                ? buffered.BoardRevision <= observation.BoardRevision
                : buffered.TimestampTicks <= observation.TimestampTicks);

        return new BoardCommitResult(
            outcome,
            IsCommitted: true,
            _committedBoard,
            FreezeRows(clearedRows),
            generation,
            detail,
            frozenTransitions.Count == 1 ? frozenTransitions[0] : null,
            lockedPiece)
        {
            PlacementTransitions = frozenTransitions,
            SessionId = observation.SessionId,
            ParentBoardRevision = observation.ParentBoardRevision,
            BoardRevision = observation.BoardRevision,
            VisualTimestampTicks = observation.TimestampTicks,
            PlacementCount = observation.PlacementCount,
            GarbageRowsAdded = observation.GarbageRowsAdded,
        };
    }

    private IReadOnlyList<LockedPlacementTransition> CreateConfirmedPlacementTransitions(
        PendingBoardCommit pending,
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        bool visualTransitionIsAuthoritative)
    {
        if (!TryCreateVisualPlacementTransitions(
                observation,
                committedClears,
                out var visualTransitions,
                pending.SpinEvidence,
                pending.Generation))
        {
            return Array.Empty<LockedPlacementTransition>();
        }

        var transitions = visualTransitions.ToList();
        if (transitions.Count > 0)
        {
            // Visual provenance defines the candidate set. Input prediction may
            // qualify one of those candidates, but must not inject an extra pose
            // that the committed visual transition did not reconstruct.
            return FreezeTransitions(transitions);
        }

        var predicted = pending.PredictedPlacementTransition;
        var observedClears = observation.ClearedRowsBeforeCollapse;
        if (!visualTransitionIsAuthoritative ||
            observation.PlacementCount != 1 ||
            observation.GarbageRowsAdded != 0 ||
            predicted is null ||
            predicted.Piece != CellKind.T ||
            observedClears is null ||
            _committedBoard is null ||
            !HasSameOccupancy(_committedBoard, pending.BoardBeforeLock) ||
            !RowsEqual(observedClears, pending.ClearedRowsBeforeCollapse) ||
            !RowsEqual(committedClears, observedClears))
        {
            return FreezeTransitions(transitions);
        }

        var evidenceResolution = ResolveInputEvidence(
            pending.BoardBeforeLock,
            CellKind.T,
            predicted.PoseEvidence,
            pending.SpinEvidence);
        var predictedTransition = new LockedPlacementTransition(
            pending.BoardBeforeLock,
            observation.Board,
            CellKind.T,
            predicted.PlacedCells,
            observedClears,
            evidenceResolution.TrustedEvidence,
            predicted.PoseEvidence)
        {
            RejectedSpinEvidence = evidenceResolution.RejectedEvidence,
        };
        AddIfDistinct(transitions, predictedTransition);
        return FreezeTransitions(transitions);
    }

    private LockedPlacementTransition? CreatePredictedPlacementTransition(
        BoardSnapshot boardBeforeLock,
        BoardSnapshot? expectedBoard,
        LockResult? predictedLock)
    {
        if (expectedBoard is null ||
            predictedLock is null ||
            predictedLock.Piece != CellKind.T ||
            predictedLock.LockedCells.Count != 4 ||
            predictedLock.LockedCells.Distinct().Count() != 4 ||
            predictedLock.LockedCells.Any(cell =>
                cell.X < 0 || cell.X >= boardBeforeLock.Width ||
                cell.Y < 0 || cell.Y >= boardBeforeLock.Height))
        {
            return null;
        }

        var cells = predictedLock.LockedCells
            .Select(cell => new CoreGridPoint(cell.X, cell.Y))
            .ToArray();
        var poseEvidence = ResolvePose(
            predictedLock.Piece,
            cells,
            EvidenceConfidence.GeometryDerived);
        var evidenceResolution = ResolveInputEvidence(
            boardBeforeLock,
            predictedLock.Piece,
            poseEvidence,
            predictedLock.SpinEvidence);
        return new LockedPlacementTransition(
            boardBeforeLock,
            expectedBoard,
            predictedLock.Piece,
            cells,
            predictedLock.ClearedRows,
            evidenceResolution.TrustedEvidence,
            poseEvidence)
        {
            RejectedSpinEvidence = evidenceResolution.RejectedEvidence,
        };
    }

    private bool TryCreateVisualPlacementTransitions(
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        out IReadOnlyList<LockedPlacementTransition> transitions,
        SpinEvidence? spinEvidence = null,
        long generation = 0)
    {
        transitions = Array.Empty<LockedPlacementTransition>();
        if (observation.PlacementCandidates.Count == 0)
        {
            return true;
        }

        if (_committedBoard is null ||
            observation.Evidence != BoardEvidenceKind.LegalPlacement ||
            observation.PlacementCount != 1 ||
            observation.GarbageRowsAdded != 0 ||
            GetLineageStatus(observation) != VisualLineageStatus.Next ||
            observation.ClearedRowsBeforeCollapse is not { } observedClears ||
            !RowsEqual(observedClears, committedClears))
        {
            return false;
        }

        var collected = new List<LockedPlacementTransition>(
            observation.PlacementCandidates.Count);
        foreach (var candidate in observation.PlacementCandidates)
        {
            if (!IsCandidateConsistentWithCommitBoundary(
                    candidate,
                    _committedBoard,
                    observation.Board,
                    observedClears))
            {
                return false;
            }

            // The four committed cells are authoritative. Re-derive here so a
            // stale TemporalBoardTracker orientation/origin can never qualify
            // input evidence for the wrong visual candidate.
            var poseEvidence = ResolvePose(
                candidate.Piece,
                candidate.PlacedCells,
                EvidenceConfidence.VisualExact);
            var evidenceResolution = ResolveCandidateSpinEvidence(
                observation,
                candidate,
                _committedBoard,
                candidate.Piece,
                poseEvidence,
                spinEvidence,
                generation);
            AddIfDistinct(
                collected,
                new LockedPlacementTransition(
                    _committedBoard,
                    observation.Board,
                    candidate.Piece,
                    candidate.PlacedCells,
                    candidate.ClearedRowsBeforeCollapse,
                    evidenceResolution.TrustedEvidence,
                    poseEvidence)
                {
                    RejectedSpinEvidence = evidenceResolution.RejectedEvidence,
                });
        }

        transitions = FreezeTransitions(collected);
        return true;
    }

    private CandidateEvidenceResolution ResolveCandidateSpinEvidence(
        BoardObservation observation,
        BoardPlacementCandidate candidate,
        BoardSnapshot beforeBoard,
        CellKind piece,
        PlacementPoseEvidence? pose,
        SpinEvidence? inputEvidence,
        long generation)
    {
        if (piece != CellKind.T || pose is null)
        {
            return CandidateEvidenceResolution.Empty;
        }

        var rejected = new List<RejectedSpinEvidence>();
        var reconciledInput = ReconcileSpinEvidence(
            beforeBoard,
            piece,
            pose,
            inputEvidence);
        if (reconciledInput.Evidence is not null)
        {
            return new CandidateEvidenceResolution(
                reconciledInput.Evidence,
                rejected);
        }

        AddRejectedEvidence(rejected, inputEvidence, reconciledInput.Status);

        var expectedContext = new SpinEvidenceContext(
            observation.SessionId,
            observation.ParentBoardRevision,
            observation.BoardRevision,
            generation,
            observation.TimestampTicks);
        foreach (var provider in _spinEvidenceProviders)
        {
            var envelope = provider.Resolve(
                observation,
                candidate,
                pose,
                expectedContext);
            if (envelope is null)
            {
                continue;
            }

            if (envelope.Context != expectedContext)
            {
                rejected.Add(new RejectedSpinEvidence(
                    envelope.Evidence,
                    SpinEvidenceRejectionReason.ContextMismatch,
                    envelope.Context,
                    expectedContext));
                continue;
            }

            var supplied = envelope.Evidence;
            var reconciled = ReconcileSpinEvidence(
                beforeBoard,
                piece,
                pose,
                supplied);
            if (reconciled.Evidence is not null)
            {
                return new CandidateEvidenceResolution(
                    reconciled.Evidence,
                    rejected);
            }

            AddRejectedEvidence(
                rejected,
                supplied,
                reconciled.Status,
                envelope.Context,
                expectedContext);
        }

        return new CandidateEvidenceResolution(null, rejected);
    }

    private CandidateEvidenceResolution ResolveInputEvidence(
        BoardSnapshot beforeBoard,
        CellKind piece,
        PlacementPoseEvidence? pose,
        SpinEvidence? inputEvidence)
    {
        var reconciliation = ReconcileSpinEvidence(
            beforeBoard,
            piece,
            pose,
            inputEvidence);
        if (reconciliation.Evidence is not null)
        {
            return new CandidateEvidenceResolution(
                reconciliation.Evidence,
                Array.Empty<RejectedSpinEvidence>());
        }

        var rejected = new List<RejectedSpinEvidence>();
        AddRejectedEvidence(rejected, inputEvidence, reconciliation.Status);
        return new CandidateEvidenceResolution(null, rejected);
    }

    private static bool IsCandidateConsistentWithCommitBoundary(
        BoardPlacementCandidate candidate,
        BoardSnapshot committedBefore,
        BoardSnapshot observedAfter,
        IReadOnlyList<int> observedClears)
    {
        // This authority boundary validates the visual lineage, occupancy and
        // line-clear claim without narrowing alternative piece interpretations.
        // The unified transition engine performs exact T geometry validation.
        if (!IsTetromino(candidate.Piece) ||
            candidate.BeforeBoard.Width != committedBefore.Width ||
            candidate.BeforeBoard.Height != committedBefore.Height ||
            candidate.AfterBoard.Width != observedAfter.Width ||
            candidate.AfterBoard.Height != observedAfter.Height ||
            !HasSameOccupancy(candidate.BeforeBoard, committedBefore) ||
            !HasSameOccupancy(candidate.AfterBoard, observedAfter) ||
            !RowsEqual(candidate.ClearedRowsBeforeCollapse, observedClears) ||
            candidate.PlacedCells.Count != 4 ||
            candidate.PlacedCells.Distinct().Count() != 4)
        {
            return false;
        }

        foreach (var cell in candidate.PlacedCells)
        {
            if (cell.X < 0 || cell.X >= committedBefore.Width ||
                cell.Y < 0 || cell.Y >= committedBefore.Height ||
                committedBefore.IsOccupied(cell.X, cell.Y))
            {
                return false;
            }
        }

        return SimulatesObservedTransition(candidate, committedBefore, observedAfter);
    }

    private static bool SimulatesObservedTransition(
        BoardPlacementCandidate candidate,
        BoardSnapshot before,
        BoardSnapshot observedAfter)
    {
        for (var y = 0; y < before.Height; y++)
        {
            if (IsFullRow(before, y))
            {
                return false;
            }
        }

        var preClear = before;
        foreach (var cell in candidate.PlacedCells)
        {
            preClear = preClear.WithCell(cell.X, cell.Y, candidate.Piece);
        }

        var actualClears = new List<int>();
        for (var y = 0; y < preClear.Height; y++)
        {
            if (IsFullRow(preClear, y))
            {
                actualClears.Add(y);
            }
        }

        if (!RowsEqual(actualClears, candidate.ClearedRowsBeforeCollapse))
        {
            return false;
        }

        var clearSet = actualClears.ToHashSet();
        var collapsed = new BoardSnapshot(preClear.Width, preClear.Height);
        var destinationY = 0;
        for (var sourceY = 0; sourceY < preClear.Height; sourceY++)
        {
            if (clearSet.Contains(sourceY))
            {
                continue;
            }

            for (var x = 0; x < preClear.Width; x++)
            {
                var kind = preClear[x, sourceY];
                if (kind != CellKind.Empty)
                {
                    collapsed = collapsed.WithCell(x, destinationY, kind);
                }
            }

            destinationY++;
        }

        return HasSameOccupancy(collapsed, candidate.AfterBoard) &&
               HasSameOccupancy(collapsed, observedAfter);
    }

    private static bool IsFullRow(BoardSnapshot board, int row)
    {
        for (var x = 0; x < board.Width; x++)
        {
            if (!board.IsOccupied(x, row))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsTetromino(CellKind kind) => kind is
        CellKind.I or CellKind.J or CellKind.L or CellKind.O or
        CellKind.S or CellKind.T or CellKind.Z;

    private static PlacementPoseEvidence? ResolvePose(
        CellKind piece,
        IReadOnlyCollection<CoreGridPoint> placedCells,
        EvidenceConfidence confidence)
    {
        _ = GameplayTetrominoGeometry.TryResolvePose(
            piece,
            placedCells,
            confidence,
            out var pose);
        return pose;
    }

    private CandidateRotationEvidenceReconciliation ReconcileSpinEvidence(
        BoardSnapshot beforeBoard,
        CellKind piece,
        PlacementPoseEvidence? suppliedPose,
        SpinEvidence? inputEvidence)
    {
        if (piece != CellKind.T ||
            suppliedPose is null ||
            suppliedPose.Piece != piece)
        {
            return new CandidateRotationEvidenceReconciliation(
                CandidateRotationEvidenceStatus.Missing,
                null,
                null);
        }

        if (!_movementRules.IsSupportedTetrioRecognitionProfile)
        {
            return new CandidateRotationEvidenceReconciliation(
                CandidateRotationEvidenceStatus.UnsupportedMovementProfile,
                null,
                null);
        }

        var incomingEdges = FinalRotationEdges.FindIncomingEdges(
            beforeBoard,
            suppliedPose,
            _movementRules);
        return CandidateSpinEvidenceReconciler.Reconcile(
            suppliedPose,
            inputEvidence,
            _movementRules,
            incomingEdges);
    }

    private static void AddRejectedEvidence(
        ICollection<RejectedSpinEvidence> rejected,
        SpinEvidence? evidence,
        CandidateRotationEvidenceStatus status,
        SpinEvidenceContext? claimedContext = null,
        SpinEvidenceContext? expectedContext = null)
    {
        if (evidence is null)
        {
            return;
        }

        var reason = status switch
        {
            CandidateRotationEvidenceStatus.Mismatch =>
                SpinEvidenceRejectionReason.PoseOrKickMismatch,
            CandidateRotationEvidenceStatus.UnsupportedMovementProfile =>
                SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            _ => SpinEvidenceRejectionReason.Incomplete,
        };
        rejected.Add(new RejectedSpinEvidence(
            evidence,
            reason,
            claimedContext,
            expectedContext));
    }

    private static void AddIfDistinct(
        ICollection<LockedPlacementTransition> transitions,
        LockedPlacementTransition candidate)
    {
        if (!transitions.Any(existing => AreEquivalent(existing, candidate)))
        {
            transitions.Add(candidate);
        }
    }

    private static bool AreEquivalent(
        LockedPlacementTransition left,
        LockedPlacementTransition right) =>
        left.Piece == right.Piece &&
        RowsEqual(left.ClearedRows, right.ClearedRows) &&
        left.PlacedCells.Count == right.PlacedCells.Count &&
        left.PlacedCells.ToHashSet().SetEquals(right.PlacedCells) &&
        Equals(left.SpinEvidence, right.SpinEvidence) &&
        left.RejectedSpinEvidence.SequenceEqual(right.RejectedSpinEvidence) &&
        HasSameOccupancy(left.BeforeBoard, right.BeforeBoard) &&
        HasSameOccupancy(left.AfterBoard, right.AfterBoard);

    private static bool RowsEqual(
        IReadOnlyList<int> left,
        IReadOnlyList<int> right) =>
        left.Count == right.Count &&
        left.Order().SequenceEqual(right.Order());

    private BoardCommitResult CommitVisualWithoutIntent(BoardObservation observation)
    {
        _ = TryCreateVisualPlacementTransitions(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            out var placementTransitions);
        var result = Commit(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            BoardCommitOutcome.AcceptedLegalRecovery,
            generation: 0,
            $"Visual transition V{observation.ParentBoardRevision}->V{observation.BoardRevision} committed without waiting for input.",
            placementTransitions);
        EnqueueUnmatchedVisualLocks(observation, observation.PlacementCount);
        return result;
    }

    private BoardCommitResult CommitGarbageRise(BoardObservation observation) =>
        Commit(
            observation,
            Array.Empty<int>(),
            BoardCommitOutcome.AcceptedLegalRecovery,
            generation: 0,
            $"Structural garbage rise V{observation.ParentBoardRevision}->" +
            $"V{observation.BoardRevision} committed without consuming a lock intent.");

    private long ConsumePendingForVisualSpan(BoardObservation observation)
    {
        var remaining = observation.PlacementCount;
        var generation = 0L;
        while (remaining > 0 &&
               _pending.Count > 0 &&
               _pending.Peek().InputTimestampTicks <= observation.TimestampTicks)
        {
            generation = _pending.Dequeue().Generation;
            remaining--;
        }

        EnqueueUnmatchedVisualLocks(observation, remaining);
        return generation;
    }

    private void EnqueueUnmatchedVisualLocks(BoardObservation observation, int count)
    {
        var firstRevision = observation.BoardRevision - count + 1;
        for (var index = 0; index < count; index++)
        {
            _unmatchedVisualLocks.Enqueue(
                new UnmatchedVisualLock(observation.TimestampTicks, firstRevision + index));
        }
    }
    private void BufferLegalObservation(BoardObservation observation)
    {
        if (observation.BoardRevision > 0)
        {
            var duplicate = _bufferedLegalObservations.FindIndex(
                buffered => buffered.BoardRevision == observation.BoardRevision);
            if (duplicate >= 0)
            {
                if (observation.TimestampTicks >= _bufferedLegalObservations[duplicate].TimestampTicks)
                {
                    _bufferedLegalObservations[duplicate] = observation;
                }

                return;
            }
        }

        var insertionIndex = _bufferedLegalObservations.FindIndex(
            buffered => CompareObservationOrder(observation, buffered) < 0);
        if (insertionIndex < 0)
        {
            _bufferedLegalObservations.Add(observation);
        }
        else
        {
            _bufferedLegalObservations.Insert(insertionIndex, observation);
        }
    }

    private BoardCommitResult BufferGapOrRequireHistoryRecovery(
        BoardObservation observation,
        long generation)
    {
        BufferLegalObservation(observation);
        _missingParentObservationCount++;
        if (_missingParentObservationCount < MissingParentObservationLimit)
        {
            return Reject(
                BoardCommitOutcome.BufferedForOrdering,
                $"Visual transition V{observation.BoardRevision} is waiting for parent V{observation.ParentBoardRevision} " +
                $"({_missingParentObservationCount}/{MissingParentObservationLimit}).",
                generation);
        }

        _requiresHistoryRecovery = true;
        _pending.Clear();
        _bufferedLegalObservations.Clear();
        _unmatchedVisualLocks.Clear();
        return HistoryLostResult(
            $"Visual parent V{observation.ParentBoardRevision} did not arrive within " +
            $"{MissingParentObservationLimit} later legal observations; explicit history recovery is required.",
            generation);
    }

    private BoardCommitResult HistoryLostResult(
        string detail = "Visual lineage is unavailable; explicit history recovery is required.",
        long generation = 0) =>
        Reject(BoardCommitOutcome.HistoryLost, detail, generation);

    private VisualLineageStatus GetLineageStatus(BoardObservation observation)
    {
        if (!HasVisualLineage(observation) || _committedVisualRevision <= 0)
        {
            return VisualLineageStatus.Unspecified;
        }

        var visualRevisionSpan = observation.Evidence == BoardEvidenceKind.GarbageRise
            ? observation.PlacementCount == 0 ? 1 : 0
            : observation.PlacementCount;
        if (visualRevisionSpan <= 0 ||
            observation.BoardRevision - observation.ParentBoardRevision != visualRevisionSpan)
        {
            return VisualLineageStatus.Invalid;
        }

        if (observation.BoardRevision <= _committedVisualRevision ||
            observation.ParentBoardRevision < _committedVisualRevision)
        {
            return VisualLineageStatus.Stale;
        }

        if (observation.ParentBoardRevision > _committedVisualRevision ||
            observation.BoardRevision != _committedVisualRevision + visualRevisionSpan)
        {
            return VisualLineageStatus.Gap;
        }

        return VisualLineageStatus.Next;
    }

    private static bool HasVisualLineage(BoardObservation observation) =>
        observation.ParentBoardRevision >= 0 && observation.BoardRevision > 0;

    private static int CompareObservationOrder(BoardObservation left, BoardObservation right)
    {
        if (left.BoardRevision > 0 &&
            right.BoardRevision > 0 &&
            left.BoardRevision != right.BoardRevision)
        {
            return left.BoardRevision.CompareTo(right.BoardRevision);
        }

        if (left.QueueEpoch > 0 &&
            right.QueueEpoch > 0 &&
            left.QueueEpoch != right.QueueEpoch)
        {
            return left.QueueEpoch.CompareTo(right.QueueEpoch);
        }

        return left.TimestampTicks.CompareTo(right.TimestampTicks);
    }

    private BoardCommitResult Reject(BoardCommitOutcome outcome, string detail, long generation = 0) =>
        new(
            outcome,
            IsCommitted: false,
            _committedBoard,
            FreezeRows(null),
            generation,
            detail);

    private static IReadOnlyList<int> FreezeRows(IReadOnlyList<int>? rows) =>
        Array.AsReadOnly(rows?.ToArray() ?? Array.Empty<int>());

    private static IReadOnlyList<LockedPlacementTransition> FreezeTransitions(
        IReadOnlyList<LockedPlacementTransition>? transitions) =>
        transitions is null || transitions.Count == 0
            ? Array.Empty<LockedPlacementTransition>()
            : Array.AsReadOnly(transitions.ToArray());

    private static bool HasSameOccupancy(BoardSnapshot left, BoardSnapshot right)
    {
        if (left.Width != right.Width || left.Height != right.Height)
        {
            return false;
        }

        for (var y = 0; y < left.Height; y++)
        {
            for (var x = 0; x < left.Width; x++)
            {
                if (left.IsOccupied(x, y) != right.IsOccupied(x, y))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static void ValidateBoard(BoardSnapshot board)
    {
        if (board.Width != BoardSnapshot.StandardWidth || board.Height != BoardSnapshot.StandardHeight)
        {
            throw new ArgumentException("Commit tracking requires a 10x40 board.", nameof(board));
        }
    }

    private enum VisualLineageStatus
    {
        Unspecified,
        Next,
        Stale,
        Gap,
        Invalid,
    }

    private readonly record struct UnmatchedVisualLock(long TimestampTicks, long BoardRevision);

    private readonly record struct CandidateEvidenceResolution(
        SpinEvidence? TrustedEvidence,
        IReadOnlyList<RejectedSpinEvidence> RejectedEvidence)
    {
        public static CandidateEvidenceResolution Empty { get; } =
            new(null, Array.Empty<RejectedSpinEvidence>());
    }

    private static readonly long InputVisualSkewToleranceTicks =
        (long)(Stopwatch.Frequency * 0.05);

    private const int MissingParentObservationLimit = 4;
}
