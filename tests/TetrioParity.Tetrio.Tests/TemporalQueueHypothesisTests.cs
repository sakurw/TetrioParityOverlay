using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalQueueHypothesisTests
{
    internal static void AmbiguousQueueShiftDoesNotInventPlacement()
    {
        var tracker = new TemporalBoardTracker();
        var previous = Queue(
            TetrominoKind.I,
            TetrominoKind.J,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(
            Empty(),
            previous,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 80);
        Assert(tracker.Observe(
            Empty(),
            previous,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 100)?.BoardRevision == 1,
            "Ambiguous queue test did not seed its initial board.");

        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.O,
            TetrominoKind.S);
        Assert(tracker.Observe(
            Empty(),
            ambiguous,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 200) is null,
            "An ambiguous repeated NEXT overlap invented a lock.");

        var locked = Empty();
        AddO(locked, 0);
        var result = tracker.Observe(
            locked,
            ambiguous,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 300)],
            frameTimestampTicks: 310);
        Assert(result?.PlacementCount == 1 && result.BoardRevision == 2,
            "Ambiguous NEXT evidence left an extra placement boundary.");

        var naturalTracker = new TemporalBoardTracker();
        _ = naturalTracker.Observe(
            Empty(),
            previous,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 400);
        _ = naturalTracker.Observe(
            Empty(),
            previous,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 410);
        var naturalRaw = Empty();
        AddO(naturalRaw, 0);
        AddHorizontal(naturalRaw, 2, 0, CellKind.I, 4);
        Assert(naturalTracker.Observe(
            naturalRaw,
            ambiguous,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 500) is null,
            "Ambiguous NEXT plus board evidence skipped its causal merge frame.");
        var naturalResult = naturalTracker.Observe(
            naturalRaw,
            ambiguous,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 510);
        Assert(naturalResult?.PlacementCount == 2 &&
               naturalResult.BoardRevision == 3,
            $"Ambiguous two-shift result was {naturalResult?.PlacementCount.ToString() ?? "null"} placements at V{naturalResult?.BoardRevision.ToString() ?? "null"}.");
    }

    internal static void AmbiguousQueueSingleExactPublishesProvenance()
    {
        var tracker = new TemporalBoardTracker();
        var previous = Queue(
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), previous, 1, [], 80);
        Assert(tracker.Observe(Empty(), previous, 1, [], 100)?.BoardRevision == 1,
            "Restricted single-exact test did not seed its initial board.");

        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.I);
        var locked = Empty();
        AddO(locked, 0);
        Assert(tracker.Observe(locked, ambiguous, 2, [], 200) is null,
            "Restricted single-exact queue skipped its causal merge frame.");
        var result = tracker.Observe(locked, ambiguous, 2, [], 210);

        Assert(result?.PlacementCount == 1 && result.BoardRevision == 2,
            "Restricted depth-one exact recovery did not commit one placement.");
        Assert(result!.PlacementCandidates.Count == 1 &&
               result.PlacementCandidates[0].Piece == TetrominoKind.O &&
               result.PlacementCandidates[0].PlacedCells.SequenceEqual(
               [
                   new VisualPlacementCell(0, 0),
                   new VisualPlacementCell(1, 0),
                   new VisualPlacementCell(0, 1),
                   new VisualPlacementCell(1, 1),
               ]),
            "Restricted depth-one exact recovery returned empty or incorrect provenance.");
    }

    internal static void AmbiguousQueueAcknowledgementPreservesPieceOffset()
    {
        var tracker = new TemporalBoardTracker();
        var previous = Queue(
            TetrominoKind.O,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(Empty(), previous, 1, [], 80);
        Assert(tracker.Observe(Empty(), previous, 1, [], 100)?.BoardRevision == 1,
            "Acknowledgement-offset test did not seed its initial board.");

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
            "The acknowledged Hard Drop was not committed before NEXT caught up.");

        var final = (CellKind[])first.Clone();
        AddO(final, 3);
        AddHorizontal(final, 3, 2, CellKind.I, 4);
        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.Z);
        Assert(tracker.Observe(final, ambiguous, 2, [], 200) is null,
            "Ambiguous NEXT skipped its causal merge frame.");
        var recovered = tracker.Observe(final, ambiguous, 2, [], 210);
        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 4,
            "Acknowledged Hard Drop offset inferred O,O instead of O,I.");
        Same(final, recovered!.Cells,
            "Acknowledged Hard Drop offset recovered the wrong board.");
    }

    internal static void PendingHardDropPreservesAmbiguousRemainder()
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

        var final = Empty();
        Set(final, 0, 0, CellKind.L);
        Set(final, 1, 0, CellKind.L);
        Set(final, 2, 0, CellKind.L);
        Set(final, 2, 1, CellKind.L);
        AddO(final, 3);
        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.Z);
        var recovered = tracker.Observe(
            final,
            ambiguous,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 190)],
            frameTimestampTicks: 200);
        recovered ??= tracker.Observe(final, ambiguous, 2, [], 210);
        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 3,
            "A pending Hard Drop caused the ambiguous missing lock to be discarded.");
        Same(final, recovered!.Cells,
            "Pending Hard Drop plus ambiguous remainder recovered the wrong board.");
    }

    internal static void KnownEmptyHoldPreservesAmbiguousPieceOffset()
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
            "Known-empty HOLD test did not arm queue inference.");

        var final = (CellKind[])first.Clone();
        AddHorizontal(final, 3, 0, CellKind.I, 4);
        Set(final, 6, 1, CellKind.T);
        Set(final, 7, 1, CellKind.T);
        Set(final, 8, 1, CellKind.T);
        Set(final, 7, 2, CellKind.T);
        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.Z);
        Assert(tracker.Observe(
            final,
            ambiguous,
            2,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Hold, 190)],
            frameTimestampTicks: 200) is null,
            "Known-empty HOLD skipped its causal merge frame.");
        var recovered = tracker.Observe(final, ambiguous, 2, [], 210);

        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 4,
            $"Known-empty HOLD offset returned {recovered?.Mode ?? "null"}, placements={recovered?.PlacementCount.ToString() ?? "null"}, revision={recovered?.BoardRevision.ToString() ?? "null"}.");
        Same(final, recovered!.Cells,
            "Known-empty HOLD offset recovered the wrong board.");
    }

    internal static void AmbiguousQueueExactClearHistoryDoesNotCommit()
    {
        var tracker = new TemporalBoardTracker();
        var accepted = GarbageBoard(
            "###.######",
            "#...######",
            "###.######",
            "####.#..#.",
            "..##..##..");
        var previous = Queue(
            TetrominoKind.I,
            TetrominoKind.J,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T);
        _ = tracker.Observe(accepted, previous, 1, [], 80);
        _ = tracker.Observe(accepted, previous, 1, [], 100);

        var raw = GarbageBoard(
            "###.######",
            "####.#..#.",
            "..##..##..");
        var ambiguous = Queue(
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.T,
            TetrominoKind.O,
            TetrominoKind.S);
        Assert(tracker.Observe(
            raw,
            ambiguous,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Hold, 190)],
            frameTimestampTicks: 200) is null,
            "Ambiguous clear-history test skipped its causal merge frame.");
        Assert(tracker.Observe(raw, ambiguous, 2, [], 210) is null,
            "Equal final pixels with different clear histories were committed.");
    }

    internal static void ConcreteOnlyCommitPreservesUnmaterializedAmbiguity()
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
            "Concrete-only residual test did not seed its initial board.");
        Assert(tracker.Observe(
            Empty(),
            initialQueue,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 150)],
            frameTimestampTicks: 160) is null,
            "The concrete-only prefix committed before its pixels appeared.");

        var ambiguousQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.T,
            TetrominoKind.S,
            TetrominoKind.I);
        Assert(tracker.Observe(Empty(), ambiguousQueue, 2, [], 200) is null,
            "The unmaterialized ambiguous remainder invented a placement.");

        var concrete = Empty();
        Set(concrete, 0, 0, CellKind.L);
        Set(concrete, 1, 0, CellKind.L);
        Set(concrete, 2, 0, CellKind.L);
        Set(concrete, 2, 1, CellKind.L);
        var concreteResult = tracker.Observe(
            concrete,
            ambiguousQueue,
            2,
            [],
            frameTimestampTicks: 210);
        Assert(concreteResult?.PlacementCount == 1 && concreteResult.BoardRevision == 2,
            $"The concrete-only prefix returned {concreteResult?.PlacementCount.ToString() ?? "null"} placements at V{concreteResult?.BoardRevision.ToString() ?? "null"}.");
        Same(concrete, concreteResult!.Cells,
            "The concrete-only prefix recovered the wrong board.");

        var final = (CellKind[])concrete.Clone();
        AddO(final, 3);
        var residualResult = tracker.Observe(
            final,
            ambiguousQueue,
            2,
            [],
            frameTimestampTicks: 220);
        Assert(residualResult?.PlacementCount == 1 && residualResult.BoardRevision == 3,
            $"The unmaterialized O remainder was discarded; result was {residualResult?.PlacementCount.ToString() ?? "null"} placements at V{residualResult?.BoardRevision.ToString() ?? "null"}.");
        Same(final, residualResult!.Cells,
            "The unmaterialized ambiguous remainder recovered the wrong final board.");
    }
    internal static void ConsecutiveAmbiguousQueueRevisionsAccumulateBeforeMaterialization()
    {
        var tracker = new TemporalBoardTracker();
        var firstQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O);
        _ = tracker.Observe(Empty(), firstQueue, 1, [], 80);
        Assert(tracker.Observe(Empty(), firstQueue, 1, [], 100)?.BoardRevision == 1,
            "Consecutive ambiguous NEXT test did not seed its initial board.");

        var secondQueue = Queue(
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T);
        Assert(tracker.Observe(Empty(), secondQueue, 2, [], 200) is null,
            "The first ambiguous NEXT revision invented a placement.");

        var finalQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.O);
        var final = Empty();
        AddO(final, 0);
        Set(final, 0, 2, CellKind.T);
        Set(final, 1, 2, CellKind.T);
        Set(final, 2, 2, CellKind.T);
        Set(final, 1, 3, CellKind.T);

        var recovered = tracker.Observe(final, finalQueue, 3, [], 300);
        recovered ??= tracker.Observe(final, finalQueue, 3, [], 310);
        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 3,
            $"Unmaterialized consecutive NEXT revisions returned {recovered?.PlacementCount.ToString() ?? "null"} placements at V{recovered?.BoardRevision.ToString() ?? "null"}.");
        Same(final, recovered!.Cells,
            "Unmaterialized consecutive NEXT revisions recovered the wrong board.");
    }

    internal static void ConsecutiveAmbiguousQueueRevisionsAccumulateAfterMaterialization()
    {
        var tracker = new TemporalBoardTracker();
        var firstQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O);
        _ = tracker.Observe(Empty(), firstQueue, 1, [], 80);
        _ = tracker.Observe(Empty(), firstQueue, 1, [], 100);

        var secondQueue = Queue(
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T);
        var materializingFrame = Empty();
        Set(materializingFrame, 9, 19, CellKind.Garbage);
        Assert(tracker.Observe(
            materializingFrame,
            secondQueue,
            2,
            [],
            frameTimestampTicks: 200) is null,
            "The first ambiguous NEXT hypothesis committed an invalid transition.");

        var finalQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.T,
            TetrominoKind.O);
        var final = Empty();
        AddO(final, 0);
        Set(final, 0, 2, CellKind.T);
        Set(final, 1, 2, CellKind.T);
        Set(final, 2, 2, CellKind.T);
        Set(final, 1, 3, CellKind.T);

        var recovered = tracker.Observe(final, finalQueue, 3, [], 300);
        recovered ??= tracker.Observe(final, finalQueue, 3, [], 310);
        Assert(recovered?.PlacementCount == 2 && recovered.BoardRevision == 3,
            $"Materialized consecutive NEXT revisions returned {recovered?.PlacementCount.ToString() ?? "null"} placements at V{recovered?.BoardRevision.ToString() ?? "null"}.");
        Same(final, recovered!.Cells,
            "Materialized consecutive NEXT revisions recovered the wrong board.");
    }

}
