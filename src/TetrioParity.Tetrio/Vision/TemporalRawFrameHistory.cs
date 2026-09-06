using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalHistoryRecovery;
using static TetrioParity.Tetrio.Vision.TemporalAcceptedBoardPublication;
using static TetrioParity.Tetrio.Vision.TemporalSinglePlacementResolver;
using static TetrioParity.Tetrio.Vision.TemporalGarbageRiseResolver;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the raw frame history stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalRawFrameHistory
{
    internal static void RecordRawHistory(TemporalBoardHistory state,
        ReadOnlySpan<CellKind> rawScreenCells,
        long frameTimestampTicks)
    {
        if (rawScreenCells.Length != CellCount)
        {
            throw new ArgumentException(
                $"Expected {CellCount} cells.",
                nameof(rawScreenCells));
        }

        AddRawHistory(state, rawScreenCells.ToArray(), frameTimestampTicks);
    }
    internal static void AddRawHistory(TemporalBoardHistory state, CellKind[] raw, long frameTimestampTicks)
    {
        if (frameTimestampTicks <= 0)
        {
            return;
        }

        state._rawHistory.Add(new RawFrameSample(
            frameTimestampTicks,
            (CellKind[])raw.Clone()));
        while (state._rawHistory.Count > MaxRawHistoryFrames)
        {
            state._rawHistory.RemoveAt(0);
        }
    }

    internal static bool IsFirstPendingInferenceImmature(TemporalBoardHistory state, long frameTimestampTicks)
    {
        var first = state._pendingLocks[0];
        if (first.InferenceTokenId <= 0)
        {
            return false;
        }

        var inference = state._inferredQueueJournal.FirstOrDefault(
            candidate => candidate.TokenId == first.InferenceTokenId);
        return inference is { IsMatched: false } &&
               frameTimestampTicks > 0 &&
               inference.FrameTimestampTicks == frameTimestampTicks;
    }

    internal static TemporalBoardResult? TryRecoverOldestPendingFromHistory(TemporalBoardHistory state, long recoveryDeadlineTicks)
    {
        if (state._accepted is null || state._pendingLocks.Count == 0)
        {
            return null;
        }

        var pending = state._pendingLocks[0];
        if (pending.BoundaryTimestampTicks <= 0)
        {
            return null;
        }

        foreach (var sample in state._rawHistory)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return null;
            }

            if (sample.TimestampTicks < pending.BoundaryTimestampTicks)
            {
                continue;
            }

            // A sample at or after the next boundary is no longer evidence for
            // the oldest placement alone. In particular, depths separated by
            // five can have the same occupied-cell count after line clears.
            if (state._pendingLocks.Count > 1 &&
                state._pendingLocks[1].BoundaryTimestampTicks > 0 &&
                sample.TimestampTicks >= state._pendingLocks[1].BoundaryTimestampTicks)
            {
                continue;
            }

            if (!TryReconcileLockedPiece(
                    state._accepted,
                    sample.Cells,
                    pending.Kind,
                    TetrominoKind.Unknown,
                    recoveryDeadlineTicks,
                    out var reconciled,
                    out var quality,
                    out var clearedRows,
                    out var garbageRowsAdded,
                    out var hiddenRowsLost,
                    out var placementCandidates))
            {
                if (hiddenRowsLost)
                {
                    return EnterHiddenRowsLost(state, sample.TimestampTicks);
                }

                continue;
            }

            return AcceptReconciled(state,
                reconciled,
                sample.Cells,
                quality,
                clearedRows,
                placementCount: 1,
                sample.TimestampTicks,
                garbageRowsAdded,
                placementCandidates,
                allowCurrentEvidence: false);
        }

        return null;
    }

    internal static TemporalBoardResult? TryRecoverGarbageRiseBeforeOldestPendingFromHistory(TemporalBoardHistory state,
        long recoveryDeadlineTicks)
    {
        if (state._accepted is null || state._pendingLocks.Count == 0)
        {
            return null;
        }

        var firstBoundaryAtTicks = state._pendingLocks[0].BoundaryTimestampTicks;
        if (firstBoundaryAtTicks <= 0)
        {
            return null;
        }

        foreach (var sample in state._rawHistory)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return null;
            }

            if (sample.TimestampTicks <= state._acceptedAtTicks ||
                sample.TimestampTicks >= firstBoundaryAtTicks ||
                !HasDefiniteBoardDivergence(state._accepted, sample.Cells) ||
                CountObservedGarbageRiseRows(sample.Cells) == 0)
            {
                continue;
            }

            if (TryReconcileGarbageRiseOnly(
                    state._accepted,
                    sample.Cells,
                    recoveryDeadlineTicks,
                    out var risen,
                    out var quality,
                    out var garbageRowsAdded,
                    out var hiddenRowsLost,
                    allowSingleSpawnPieceExtras: true))
            {
                return AcceptGarbageRise(state,
                    risen,
                    sample.Cells,
                    quality,
                    garbageRowsAdded,
                    sample.TimestampTicks,
                    allowCurrentEvidence: false);
            }

            if (hiddenRowsLost)
            {
                return EnterHiddenRowsLost(state, sample.TimestampTicks);
            }
        }

        return null;
    }

}
