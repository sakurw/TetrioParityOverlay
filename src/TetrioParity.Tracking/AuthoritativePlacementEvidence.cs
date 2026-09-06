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

/// <summary>Validates candidate-scoped placement and spin evidence against an explicitly supplied commit boundary.</summary>
internal sealed class AuthoritativePlacementEvidence
{
    private static readonly IFinalRotationEdgeResolver FinalRotationEdges =
        new FinalRotationEdgeResolver();

    private readonly MovementRuleProfile _movementRules;
    private readonly IReadOnlyList<ICandidateSpinEvidenceProvider> _spinEvidenceProviders;

    internal AuthoritativePlacementEvidence(
        MovementRuleProfile? movementRules = null,
        IEnumerable<ICandidateSpinEvidenceProvider>? spinEvidenceProviders = null)
    {
        _movementRules = movementRules ?? MovementRuleProfile.TetrioSrsPlus;
        _spinEvidenceProviders = Array.AsReadOnly(
            spinEvidenceProviders?.ToArray() ??
            Array.Empty<ICandidateSpinEvidenceProvider>());
    }

    internal IReadOnlyList<LockedPlacementTransition> CreateConfirmedPlacementTransitions(BoardSnapshot? committedBoard, bool lineageIsNext,
        PendingBoardCommit pending,
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        bool visualTransitionIsAuthoritative)
    {
        if (!TryCreateVisualPlacementTransitions(committedBoard, lineageIsNext,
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
            committedBoard is null ||
            !HasSameOccupancy(committedBoard, pending.BoardBeforeLock) ||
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

    internal LockedPlacementTransition? CreatePredictedPlacementTransition(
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

    internal bool TryCreateVisualPlacementTransitions(BoardSnapshot? committedBoard, bool lineageIsNext,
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

        if (committedBoard is null ||
            observation.Evidence != BoardEvidenceKind.LegalPlacement ||
            observation.PlacementCount != 1 ||
            observation.GarbageRowsAdded != 0 ||
            !lineageIsNext ||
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
                    committedBoard,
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
                committedBoard,
                candidate.Piece,
                poseEvidence,
                spinEvidence,
                generation);
            AddIfDistinct(
                collected,
                new LockedPlacementTransition(
                    committedBoard,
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

    internal static IReadOnlyList<LockedPlacementTransition> FreezeTransitions(
        IReadOnlyList<LockedPlacementTransition>? transitions) =>
        transitions is null || transitions.Count == 0
            ? Array.Empty<LockedPlacementTransition>()
            : Array.AsReadOnly(transitions.ToArray());

    internal static bool HasSameOccupancy(BoardSnapshot left, BoardSnapshot right)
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

    private readonly record struct CandidateEvidenceResolution(
        SpinEvidence? TrustedEvidence,
        IReadOnlyList<RejectedSpinEvidence> RejectedEvidence)
    {
        public static CandidateEvidenceResolution Empty { get; } =
            new(null, Array.Empty<RejectedSpinEvidence>());
    }

}
