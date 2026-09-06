using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalDelayedBoundaryTests
{
    internal static void DelayedHardDropTargetsItsQueueRevisionSegment()
    {
        var tracker = new TemporalBoardTracker();
        var initialQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O);
        _ = tracker.Observe(Empty(), initialQueue, 1, [], 80);
        Assert(tracker.Observe(Empty(), initialQueue, 1, [], 100)?.BoardRevision == 1,
            "Delayed segment test did not seed its initial board.");

        var firstAmbiguousQueue = Queue(
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T);
        Assert(tracker.Observe(Empty(), firstAmbiguousQueue, 2, [], 200) is null,
            "The first ambiguous revision invented a placement.");

        var secondAmbiguousQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.O);
        Assert(tracker.Observe(Empty(), secondAmbiguousQueue, 3, [], 300) is null,
            "The second ambiguous revision invented a placement.");

        var first = Empty();
        AddO(first, 0);
        var firstResult = tracker.Observe(
            first,
            secondAmbiguousQueue,
            3,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 250)],
            frameTimestampTicks: 310);
        Assert(firstResult?.PlacementCount == 1 && firstResult.BoardRevision == 2,
            $"A delayed Hard Drop was applied to the old ambiguity group; first result was {firstResult?.PlacementCount.ToString() ?? "null"} placements at V{firstResult?.BoardRevision.ToString() ?? "null"}.");
        Same(first, firstResult!.Cells,
            "The old revision segment recovered the wrong first board.");

        var final = (CellKind[])first.Clone();
        Set(final, 2, 0, CellKind.T);
        Set(final, 3, 0, CellKind.T);
        Set(final, 4, 0, CellKind.T);
        Set(final, 3, 1, CellKind.T);
        var secondResult = tracker.Observe(
            final,
            secondAmbiguousQueue,
            3,
            [],
            frameTimestampTicks: 320);
        Assert(secondResult?.PlacementCount == 1 && secondResult.BoardRevision == 3,
            $"The delayed Hard Drop did not remain with its revision segment; second result was {secondResult?.PlacementCount.ToString() ?? "null"} placements at V{secondResult?.BoardRevision.ToString() ?? "null"}.");
        Same(final, secondResult!.Cells,
            "The delayed revision segment recovered the wrong final board.");
    }

    internal static void ConcretePrefixPartialCommitPreservesMiddleExplicitRemainder()
    {
        var tracker = new TemporalBoardTracker();
        var initialQueue = Queue(
            TetrominoKind.O,
            TetrominoKind.J,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), initialQueue, 1, [], 80);
        Assert(tracker.Observe(Empty(), initialQueue, 1, [], 100)?.BoardRevision == 1,
            "Concrete-prefix residual test did not seed its initial board.");
        Assert(tracker.Observe(
            Empty(),
            initialQueue,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 150)],
            frameTimestampTicks: 160) is null,
            "The concrete prefix committed before its pixels appeared.");

        var firstAmbiguousQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.I);
        Assert(tracker.Observe(Empty(), firstAmbiguousQueue, 2, [], 200) is null,
            "The first ambiguous segment committed before its pixels appeared.");

        var secondAmbiguousQueue = Queue(
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.I,
            TetrominoKind.T);
        Assert(tracker.Observe(Empty(), secondAmbiguousQueue, 3, [], 300) is null,
            "The second ambiguous segment committed before its pixels appeared.");

        var thirdAmbiguousQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.O);
        Assert(tracker.Observe(Empty(), thirdAmbiguousQueue, 4, [], 400) is null,
            "The third ambiguous segment committed before its pixels appeared.");

        var first = Empty();
        Set(first, 0, 0, CellKind.L);
        Set(first, 1, 0, CellKind.L);
        Set(first, 2, 0, CellKind.L);
        Set(first, 2, 1, CellKind.L);
        AddO(first, 3);
        var firstResult = tracker.Observe(
            first,
            thirdAmbiguousQueue,
            4,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 250)],
            frameTimestampTicks: 410);
        Assert(firstResult?.PlacementCount == 2 && firstResult.BoardRevision == 3,
            $"Concrete prefix plus pre-explicit ambiguity returned {firstResult?.PlacementCount.ToString() ?? "null"} placements at V{firstResult?.BoardRevision.ToString() ?? "null"}.");
        Same(first, firstResult!.Cells,
            "Concrete prefix plus pre-explicit ambiguity recovered the wrong board.");

        var final = (CellKind[])first.Clone();
        Set(final, 5, 0, CellKind.T);
        Set(final, 6, 0, CellKind.T);
        Set(final, 7, 0, CellKind.T);
        Set(final, 6, 1, CellKind.T);
        Set(final, 8, 0, CellKind.I);
        Set(final, 8, 1, CellKind.I);
        Set(final, 8, 2, CellKind.I);
        Set(final, 8, 3, CellKind.I);
        var residualResult = tracker.Observe(
            final,
            thirdAmbiguousQueue,
            4,
            [],
            frameTimestampTicks: 420);
        Assert(residualResult?.PlacementCount == 2 && residualResult.BoardRevision == 5,
            $"The middle-explicit T/I residual was discarded; result was {residualResult?.PlacementCount.ToString() ?? "null"} placements at V{residualResult?.BoardRevision.ToString() ?? "null"}.");
        Same(final, residualResult!.Cells,
            "The middle-explicit residual recovered the wrong final board.");
    }
    internal static void NextFirstDelayedHardDropPreservesAmbiguousRemainder()
    {
        var tracker = new TemporalBoardTracker();
        var previous = Queue(
            TetrominoKind.O,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), previous, 1, [], 80);
        _ = tracker.Observe(Empty(), previous, 1, [], 100);

        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.Z);
        Assert(tracker.Observe(Empty(), ambiguous, 2, [], 200) is null,
            "NEXT-first ambiguity invented a lock before its delayed callback.");

        var final = Empty();
        Set(final, 0, 0, CellKind.L);
        Set(final, 1, 0, CellKind.L);
        Set(final, 2, 0, CellKind.L);
        Set(final, 2, 1, CellKind.L);
        Set(final, 1, 2, CellKind.O);
        Set(final, 2, 2, CellKind.O);
        Set(final, 1, 3, CellKind.O);
        Set(final, 2, 3, CellKind.O);
        var recovered = tracker.Observe(
            final,
            ambiguous,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 190)],
            frameTimestampTicks: 210);
        recovered ??= tracker.Observe(final, ambiguous, 2, [], 220);

        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 3,
            $"A delayed Hard Drop after NEXT returned {recovered?.PlacementCount.ToString() ?? "null"} placements at V{recovered?.BoardRevision.ToString() ?? "null"}.");
        Same(final, recovered!.Cells,
            "A delayed Hard Drop after NEXT discarded the ambiguous remainder.");
    }

    internal static void NextFirstDelayedKnownEmptyHoldRebasesAmbiguousSequence()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var previous = Queue(
            TetrominoKind.O,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), previous, 1, [], 100);

        var first = Empty();
        Set(first, 0, 0, CellKind.L);
        Set(first, 1, 0, CellKind.L);
        Set(first, 2, 0, CellKind.L);
        Set(first, 2, 1, CellKind.L);
        var firstResult = tracker.Observe(
            first,
            previous,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 120)],
            frameTimestampTicks: 130);
        Assert(firstResult?.PlacementCount == 1 && firstResult.BoardRevision == 2,
            "Delayed known-empty HOLD test did not arm queue inference.");

        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.Z);
        Assert(tracker.Observe(first, ambiguous, 2, [], 200) is null,
            "NEXT-first known-empty HOLD ambiguity invented a placement.");

        var final = (CellKind[])first.Clone();
        AddHorizontal(final, 3, 0, CellKind.I, 4);
        Set(final, 6, 1, CellKind.T);
        Set(final, 7, 1, CellKind.T);
        Set(final, 8, 1, CellKind.T);
        Set(final, 7, 2, CellKind.T);
        var recovered = tracker.Observe(
            final,
            ambiguous,
            2,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Hold, 190)],
            frameTimestampTicks: 210);
        recovered ??= tracker.Observe(final, ambiguous, 2, [], 220);

        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 4,
            $"Delayed known-empty HOLD returned {recovered?.PlacementCount.ToString() ?? "null"} placements at V{recovered?.BoardRevision.ToString() ?? "null"}.");
        Same(final, recovered!.Cells,
            "Delayed known-empty HOLD did not rebase the inferred I,T sequence.");
    }

    internal static void DelayedHoldCleanupPreservesFutureLock()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var previous = Queue(
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), previous, 1, [], 100);

        var first = Empty();
        Set(first, 0, 0, CellKind.L);
        Set(first, 1, 0, CellKind.L);
        Set(first, 2, 0, CellKind.L);
        Set(first, 2, 1, CellKind.L);
        var firstResult = tracker.Observe(
            first,
            previous,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 120)],
            frameTimestampTicks: 130);
        Assert(firstResult?.PlacementCount == 1 && firstResult.BoardRevision == 2,
            "Future-lock cleanup test did not arm queue inference.");

        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.O);
        var materializingFrame = (CellKind[])first.Clone();
        AddHorizontal(materializingFrame, 0, 19, CellKind.Garbage, 4);
        Assert(tracker.Observe(
            materializingFrame,
            ambiguous,
            2,
            [],
            frameTimestampTicks: 200) is null,
            "Ambiguous NEXT committed an impossible materialization frame.");

        var beforeFutureLock = (CellKind[])first.Clone();
        Set(beforeFutureLock, 3, 0, CellKind.T);
        Set(beforeFutureLock, 4, 0, CellKind.T);
        Set(beforeFutureLock, 5, 0, CellKind.T);
        Set(beforeFutureLock, 4, 1, CellKind.T);
        var beforeFutureResult = tracker.Observe(
            beforeFutureLock,
            ambiguous,
            2,
            [
                new VisualBoundaryEvent(2, VisualBoundaryHint.Hold, 190),
                new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, 220),
            ],
            frameTimestampTicks: 230);
        beforeFutureResult ??= tracker.Observe(
            beforeFutureLock,
            ambiguous,
            2,
            [],
            frameTimestampTicks: 240);
        Assert(beforeFutureResult?.PlacementCount == 1 &&
               beforeFutureResult.BoardRevision == 3,
            $"Synthetic cleanup did not isolate the pre-future lock at V3; got {beforeFutureResult?.PlacementCount.ToString() ?? "null"} placements at V{beforeFutureResult?.BoardRevision.ToString() ?? "null"}.");
        Same(beforeFutureLock, beforeFutureResult!.Cells,
            "Synthetic cleanup committed the wrong pre-future board.");

        var final = (CellKind[])beforeFutureLock.Clone();
        Set(final, 3, 2, CellKind.T);
        Set(final, 4, 2, CellKind.T);
        Set(final, 5, 2, CellKind.T);
        Set(final, 4, 3, CellKind.T);
        var futureResult = tracker.Observe(final, ambiguous, 2, [], 250);
        futureResult ??= tracker.Observe(final, ambiguous, 2, [], 260);
        Assert(futureResult?.PlacementCount == 1 && futureResult.BoardRevision == 4,
            $"Synthetic cleanup discarded the future Lock; got {futureResult?.PlacementCount.ToString() ?? "null"} placements at V{futureResult?.BoardRevision.ToString() ?? "null"}.");
        Same(final, futureResult!.Cells,
            "The preserved future Lock recovered the wrong board.");
    }

}
