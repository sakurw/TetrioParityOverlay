using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using LockedPlacementTransition = TetrioParity.Core.ParityTracking.LockedPlacementTransition;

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
    LockedPlacementTransition? PredictedPlacementTransition = null);

public sealed record BoardCommitResult(
    BoardCommitOutcome Outcome,
    bool IsCommitted,
    BoardSnapshot? Board,
    IReadOnlyList<int> ClearedRowsBeforeCollapse,
    long Generation,
    string Detail,
    LockedPlacementTransition? PlacementTransition = null);

/// <summary>
/// Keeps input-derived boards as hypotheses and advances the authoritative board
/// only after post-lock visual evidence confirms the next visual transition.
/// Hard Drop generations, NEXT queue epochs, and visual transitions deliberately
/// use separate identifiers because HOLD and missed NEXT frames break 1:1 mapping.
/// </summary>
public sealed class AuthoritativeBoardCommitGate
{
    private readonly Queue<PendingBoardCommit> _pending = new();
    private readonly List<BoardObservation> _bufferedLegalObservations = [];
    private readonly Queue<UnmatchedVisualLock> _unmatchedVisualLocks = new();
    private BoardSnapshot? _committedBoard;
    private long _committedAtTicks = long.MinValue;
    private long _committedVisualRevision;
    private long _nextGeneration;
    private int _missingParentObservationCount;
    private bool _requiresHistoryRecovery;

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
            predictedPlacement);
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
            return Commit(
                observation,
                observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
                BoardCommitOutcome.AcceptedLegalRecovery,
                generation: 0,
                "A unique legal placement restored authoritative tracking.");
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
            var placementTransition = CreateConfirmedPlacementTransition(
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
                placementTransition);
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
        var consumedGeneration = ConsumePendingForVisualSpan(observation);
        return Commit(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            BoardCommitOutcome.AcceptedLegalRecovery,
            consumedGeneration,
            $"Generation {consumedGeneration} used visual transition " +
            $"V{observation.ParentBoardRevision}->V{observation.BoardRevision} instead of the input hypothesis.");
    }

    private BoardCommitResult Commit(
        BoardObservation observation,
        IReadOnlyList<int> clearedRows,
        BoardCommitOutcome outcome,
        long generation,
        string detail,
        LockedPlacementTransition? placementTransition = null)
    {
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
            placementTransition);
    }

    private LockedPlacementTransition? CreateConfirmedPlacementTransition(
        PendingBoardCommit pending,
        BoardObservation observation,
        IReadOnlyList<int> committedClears,
        bool visualTransitionIsAuthoritative)
    {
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
            return null;
        }

        return new LockedPlacementTransition(
            pending.BoardBeforeLock,
            observation.Board,
            CellKind.T,
            predicted.PlacedCells,
            observedClears,
            predicted.SpinEvidence);
    }

    private static LockedPlacementTransition? CreatePredictedPlacementTransition(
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
        return new LockedPlacementTransition(
            boardBeforeLock,
            expectedBoard,
            predictedLock.Piece,
            cells,
            predictedLock.ClearedRows);
    }

    private static bool RowsEqual(
        IReadOnlyList<int> left,
        IReadOnlyList<int> right) =>
        left.Count == right.Count &&
        left.Order().SequenceEqual(right.Order());

    private BoardCommitResult CommitVisualWithoutIntent(BoardObservation observation)
    {
        var result = Commit(
            observation,
            observation.ClearedRowsBeforeCollapse ?? Array.Empty<int>(),
            BoardCommitOutcome.AcceptedLegalRecovery,
            generation: 0,
            $"Visual transition V{observation.ParentBoardRevision}->V{observation.BoardRevision} committed without waiting for input.");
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

    private static readonly long InputVisualSkewToleranceTicks =
        (long)(Stopwatch.Frequency * 0.05);

    private const int MissingParentObservationLimit = 4;
}
