using System.Diagnostics;
using TetrioParity.Core.Domain;
using static TetrioParity.Tracking.BoardVisualLineage;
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

/// <summary>
/// Keeps input-derived boards as hypotheses and advances the authoritative board
/// only after post-lock visual evidence confirms the next visual transition.
/// Hard Drop generations, NEXT queue epochs, and visual transitions deliberately
/// use separate identifiers because HOLD and missed NEXT frames break 1:1 mapping.
/// </summary>
public sealed class AuthoritativeBoardCommitGate
{
    private readonly AuthoritativePlacementEvidence _placementEvidence;
    private readonly Queue<PendingBoardCommit> _pending = new();
    private readonly BoardObservationBuffer _bufferedLegalObservations = new();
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
        _placementEvidence = new AuthoritativePlacementEvidence(movementRules, spinEvidenceProviders);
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
            var observation = _bufferedLegalObservations.Peek();
            if (GetLineageStatus(observation) == VisualLineageStatus.Gap)
            {
                return null;
            }

            if (_pending.Count == 0)
            {
                _bufferedLegalObservations.RemoveFirst();
                if (GetLineageStatus(observation) == VisualLineageStatus.Next &&
                    observation.Evidence == BoardEvidenceKind.LegalPlacement)
                {
                    return CommitVisualWithoutIntent(observation);
                }

                continue;
            }

            _bufferedLegalObservations.RemoveFirst();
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

        _bufferedLegalObservations.DiscardThrough(observation);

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
            VisualCurrentPiece = observation.VisualCurrentPiece,
            PlacementCount = observation.PlacementCount,
            GarbageRowsAdded = observation.GarbageRowsAdded,
        };
    }

    private IReadOnlyList<LockedPlacementTransition> CreateConfirmedPlacementTransitions(
        PendingBoardCommit pending,
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        bool visualTransitionIsAuthoritative) =>
        _placementEvidence.CreateConfirmedPlacementTransitions(
            _committedBoard, GetLineageStatus(observation) == VisualLineageStatus.Next,
            pending, observation, committedClears, visualTransitionIsAuthoritative);

    private LockedPlacementTransition? CreatePredictedPlacementTransition(
        BoardSnapshot before, BoardSnapshot? after, LockResult? predictedLock) =>
        _placementEvidence.CreatePredictedPlacementTransition(before, after, predictedLock);

    private bool TryCreateVisualPlacementTransitions(
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        out IReadOnlyList<LockedPlacementTransition> transitions,
        SpinEvidence? spinEvidence = null,
        long generation = 0) =>
        _placementEvidence.TryCreateVisualPlacementTransitions(
            _committedBoard, GetLineageStatus(observation) == VisualLineageStatus.Next,
            observation, committedClears, out transitions, spinEvidence, generation);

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
    private void BufferLegalObservation(BoardObservation observation) =>
        _bufferedLegalObservations.AddOrdered(observation);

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

    private VisualLineageStatus GetLineageStatus(BoardObservation observation) =>
        BoardVisualLineage.GetLineageStatus(_committedVisualRevision, observation);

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


    private readonly record struct UnmatchedVisualLock(long TimestampTicks, long BoardRevision);

    private static readonly long InputVisualSkewToleranceTicks =
        (long)(Stopwatch.Frequency * 0.05);

    private const int MissingParentObservationLimit = 4;
}
