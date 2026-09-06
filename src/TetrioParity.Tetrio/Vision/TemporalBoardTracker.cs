using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalRawFrameHistory;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalQueueFrameReconciler;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapFrameReconciler;
using static TetrioParity.Tetrio.Vision.TemporalLockedFrameReconciler;

namespace TetrioParity.Tetrio.Vision;

/// <summary>
/// Reconciles screen samples with the previous locked field. A normal NEXT shift
/// identifies the tetromino that has just locked, so every legal final placement
/// can be tested against the new pixels while treating the newly spawned active
/// piece as extra evidence rather than part of the field.
/// </summary>
internal sealed class TemporalBoardTracker
{
    private readonly TemporalBoardHistory state = new();

    internal TemporalBoardTracker(
        bool startsFromKnownEmpty = false,
        bool startsInHistoryRebootstrap = false,
        CellKind[]? historyRebootstrapSeed = null)
    {
        if (startsFromKnownEmpty && startsInHistoryRebootstrap)
        {
            throw new ArgumentException(
                "A tracker cannot start both known-empty and in history recovery.");
        }

        if (historyRebootstrapSeed is not null &&
            (!startsInHistoryRebootstrap || historyRebootstrapSeed.Length != CellCount))
        {
            throw new ArgumentException(
                "A history recovery seed requires exactly 200 cells and history mode.",
                nameof(historyRebootstrapSeed));
        }

        state._queueInferenceArmed = !startsFromKnownEmpty;
        state._holdSlotState = startsFromKnownEmpty
            ? TemporalHoldBoundaryHint.Empty
            : TemporalHoldBoundaryHint.Unknown;
        state._historyRebootstrap = startsInHistoryRebootstrap;
        if (startsFromKnownEmpty)
        {
            state._accepted = new CellKind[CellCount];
            state._observedRevision = 0;
            state._boardRevision = 1;
        }
        else if (historyRebootstrapSeed is not null)
        {
            state._previousRaw = (CellKind[])historyRebootstrapSeed.Clone();
            state._rebootstrapCandidate = NormalizeHistoryCandidate(
                historyRebootstrapSeed,
                out state._rebootstrapCurrentKind,
                out state._rebootstrapCurrentMotionObserved);
            state._rebootstrapHypotheses = BuildBootstrapBoardHypotheses(
                state._rebootstrapCandidate,
                allowCollapsedCurrent: state._rebootstrapCurrentKind ==
                    TetrominoKind.Unknown);
            state._rebootstrapCurrentKindConsistent =
                state._rebootstrapCurrentKind != TetrominoKind.Unknown;
            state._rebootstrapCandidateFrames = 1;
        }
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        VisualBoundaryHint boundaryHint = VisualBoundaryHint.Unknown)
    {
        IReadOnlyList<VisualBoundaryHint> hints = boundaryHint == VisualBoundaryHint.Unknown
            ? Array.Empty<VisualBoundaryHint>()
            : new[] { boundaryHint };
        return Observe(rawScreenCells, queue, queueRevision, hints);
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        IReadOnlyList<VisualBoundaryHint> boundaryHints)
    {
        ArgumentNullException.ThrowIfNull(boundaryHints);
        var events = new VisualBoundaryEvent[boundaryHints.Count];
        for (var index = 0; index < boundaryHints.Count; index++)
        {
            events[index] = new VisualBoundaryEvent(
                Id: 0,
                boundaryHints[index],
                TimestampTicks: 0);
        }

        return Observe(
            rawScreenCells,
            queue,
            queueRevision,
            events,
            frameTimestampTicks: 0);
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        IReadOnlyList<VisualBoundaryEvent> boundaryEvents,
        long frameTimestampTicks,
        TetrominoKind knownCurrentKind = TetrominoKind.Unknown)
    {
        if (rawScreenCells.Length != CellCount)
        {
            throw new ArgumentException($"Expected {CellCount} cells.", nameof(rawScreenCells));
        }

        // A visible-only capture cannot reconstruct cells that were proven to have
        // risen above row 20. The owning vision session creates a new tracker at
        // Retry/reset; until then, never re-seed a silently cropped board.
        if (state._hiddenRowsUnrecoverable)
        {
            return null;
        }

        ArgumentNullException.ThrowIfNull(boundaryEvents);
        var raw = rawScreenCells.ToArray();
        if (state._accepted is not null && HasOnlyUnsupportedRowAdditions(state._accepted, raw))
        {
            StripRowsAboveEmptyRow(raw);
        }
        AddRawHistory(state, raw, frameTimestampTicks);

        ReconcileQueueFrame(state, queue, queueRevision, boundaryEvents, frameTimestampTicks);
        return state._accepted is null
            ? ObserveBootstrap(state, raw, queueRevision, frameTimestampTicks, knownCurrentKind)
            : ObserveLocked(state, raw, queueRevision, frameTimestampTicks);
    }

    internal void RecordRawHistory(ReadOnlySpan<CellKind> rawScreenCells, long frameTimestampTicks) =>
        TemporalRawFrameHistory.RecordRawHistory(state, rawScreenCells, frameTimestampTicks);
}
