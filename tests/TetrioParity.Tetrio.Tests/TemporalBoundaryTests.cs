using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalBoundaryTests
{
    internal static void HoldShiftDoesNotInventLockedCells()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var raw = (CellKind[])settled.Clone();
        Set(raw, 3, 0, CellKind.T);
        Set(raw, 4, 0, CellKind.T);
        Set(raw, 5, 0, CellKind.T);
        Set(raw, 4, 1, CellKind.T);
        AddT(raw, 3, 11, CellKind.T);

        var current = tracker.Observe(raw, shifted, 2, VisualBoundaryHint.Hold);
        Assert(current?.Mode == "current-piece-observed" &&
               current.PlacementCount == 0 &&
               current.ParentBoardRevision == current.BoardRevision &&
               current.CurrentPieceKind == TetrominoKind.T,
            "A Hold queue shift did not isolate exact CURRENT-only evidence.");
        Same(settled, current!.Cells,
            "A Hold queue shift committed same-color active or ghost cells.");
        Assert(tracker.Observe(raw, shifted, 2) is null,
            "Hold transition repeatedly published unchanged CURRENT evidence.");
    }

    internal static void HardDropInputRecoversMissingNextRevision()
    {
        var tracker = SeedTracker(out var settled);
        var unchangedQueue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        var raw = (CellKind[])locked.Clone();
        AddT(raw, 3, 11, CellKind.T);

        var result = tracker.Observe(
            raw,
            unchangedQueue,
            1,
            VisualBoundaryHint.Lock);
        Assert(result is not null,
            "Hard Drop input did not recover a missing NEXT image boundary.");
        Assert(result!.ParentBoardRevision == 1 && result.BoardRevision == 2,
            "Input-driven recovery advanced the wrong visual revision.");
        Same(locked, result.Cells,
            "Input-driven recovery committed the active piece or stale field.");

        var delayedQueue = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(raw, delayedQueue, 2) is null,
            "The delayed NEXT acknowledgement created a duplicate lock.");
    }

    internal static void TwoHardDropsRecoverSkippedNextState()
    {
        var tracker = SeedTracker(out var committed);
        var staleQueue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var first = (CellKind[])committed.Clone();
        Set(first, 2, 0, CellKind.L);
        Set(first, 3, 0, CellKind.L);
        Set(first, 4, 0, CellKind.L);
        Set(first, 4, 1, CellKind.L);
        var firstRaw = (CellKind[])first.Clone();
        AddT(firstRaw, 3, 11, CellKind.T);
        var firstResult = tracker.Observe(firstRaw, staleQueue, 1, VisualBoundaryHint.Lock);
        Assert(firstResult?.BoardRevision == 2, "First input-only lock was lost.");

        var second = (CellKind[])first.Clone();
        Set(second, 5, 0, CellKind.T);
        Set(second, 6, 0, CellKind.T);
        Set(second, 7, 0, CellKind.T);
        Set(second, 6, 1, CellKind.T);
        var secondRaw = (CellKind[])second.Clone();
        AddHorizontal(secondRaw, 3, 11, CellKind.I, 4);
        var secondResult = tracker.Observe(secondRaw, staleQueue, 1, VisualBoundaryHint.Lock);
        Assert(secondResult?.BoardRevision == 3,
            "Second Hard Drop was lost while NEXT remained stale.");
        Same(second, secondResult!.Cells,
            "Skipped NEXT state produced the wrong second locked board.");

        var queueAfterTwoShifts = Queue(TetrominoKind.O, TetrominoKind.S, TetrominoKind.Z,
            TetrominoKind.J, TetrominoKind.L);
        Assert(tracker.Observe(secondRaw, queueAfterTwoShifts, 2) is null,
            "A two-shift NEXT acknowledgement duplicated a visual transition.");
    }
    internal static void TwoUnresolvedHardDropsRecoverFromOneFinalFrame()
    {
        var tracker = SeedTracker(out var committed);
        var staleQueue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var final = (CellKind[])committed.Clone();
        Set(final, 2, 0, CellKind.L);
        Set(final, 3, 0, CellKind.L);
        Set(final, 4, 0, CellKind.L);
        Set(final, 4, 1, CellKind.L);
        Set(final, 5, 0, CellKind.T);
        Set(final, 6, 0, CellKind.T);
        Set(final, 7, 0, CellKind.T);
        Set(final, 6, 1, CellKind.T);
        var raw = (CellKind[])final.Clone();
        AddHorizontal(raw, 3, 11, CellKind.I, 4);

        var result = tracker.Observe(
            raw,
            staleQueue,
            1,
            new[] { VisualBoundaryHint.Lock, VisualBoundaryHint.Lock });

        Assert(result is not null,
            "Two unresolved Hard Drops did not reconnect from the final frame.");
        Assert(result!.PlacementCount == 2,
            "The recovered transition did not preserve both placement boundaries.");
        Assert(result.PlacementCandidates.Count == 0,
            "A multi-placement span exposed an indivisible placement event.");
        Assert(result.ParentBoardRevision == 1 && result.BoardRevision == 3,
            "The two-placement recovery advanced the wrong visual lineage span.");
        Same(final, result.Cells,
            "The recovered two-placement board differs from the final locked field.");
    }

    internal static void HardDropThenHoldPreservesLockBoundary()
    {
        var tracker = SeedTracker(out var committed);
        var staleQueue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var locked = (CellKind[])committed.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);

        var result = tracker.Observe(
            locked,
            staleQueue,
            1,
            new[] { VisualBoundaryHint.Lock, VisualBoundaryHint.Hold });

        Assert(result?.PlacementCount == 1,
            "A later HOLD erased the unresolved Hard Drop boundary.");
        Same(locked, result!.Cells,
            "Hard Drop followed by HOLD committed the wrong field.");
    }
    internal static void HardDropThenOccupiedHoldUsesRowSupportProof()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var initial = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z);
        _ = tracker.Observe(
            Empty(),
            initial,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 100);

        var afterEmptyHold = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            Empty(),
            afterEmptyHold,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Hold, 150)],
            frameTimestampTicks: 160) is null,
            "The setup HOLD unexpectedly committed a placement.");

        var lockedWithHeldActive = Empty();
        Set(lockedWithHeldActive, 3, 0, CellKind.T);
        Set(lockedWithHeldActive, 4, 0, CellKind.T);
        Set(lockedWithHeldActive, 5, 0, CellKind.T);
        Set(lockedWithHeldActive, 4, 1, CellKind.T);
        AddHorizontal(lockedWithHeldActive, 2, 12, CellKind.Z, 4);
        var afterLock = Queue(
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J,
            TetrominoKind.L);
        var result = tracker.Observe(
            lockedWithHeldActive,
            afterLock,
            3,
            [
                new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 200),
                new VisualBoundaryEvent(3, VisualBoundaryHint.Hold, 201),
            ],
            frameTimestampTicks: 210);

        Assert(result?.PlacementCount == 1 && result.BoardRevision == 2,
            "Unknown but unsupported active pixels blocked a proven lock.");

        var lockedOnly = Empty();
        Set(lockedOnly, 3, 0, CellKind.T);
        Set(lockedOnly, 4, 0, CellKind.T);
        Set(lockedOnly, 5, 0, CellKind.T);
        Set(lockedOnly, 4, 1, CellKind.T);
        Same(lockedOnly, result!.Cells, "Unknown airborne cells were committed after HOLD.");
        var recovered = tracker.Observe(
            lockedOnly,
            afterLock,
            3,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 220);
        Assert(recovered is null || recovered.PlacementCount == 0,
            "A later locked-only frame committed the same placement twice.");
    }
    internal static void KnownEmptyRestartIgnoresOldAnimation()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var oldAnimation = Empty();
        Set(oldAnimation, 0, 0, CellKind.J);
        Set(oldAnimation, 1, 0, CellKind.L);
        Set(oldAnimation, 2, 0, CellKind.S);
        Set(oldAnimation, 3, 0, CellKind.Z);
        Assert(tracker.Observe(oldAnimation, [], 0) is null,
            "A Retry animation frame replaced the known empty parent.");
        Assert(tracker.Observe(oldAnimation, [], 0) is null,
            "Stable old pixels were seeded after a known-empty Retry.");

        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(Empty(), queue, 1) is null,
            "The initial post-Retry NEXT observation invented a placement.");

        var locked = Empty();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        var result = tracker.Observe(locked, queue, 1, VisualBoundaryHint.Lock);

        Assert(result?.ParentBoardRevision == 1 && result.BoardRevision == 2,
            "The first post-Retry lock did not start from the known empty V1 parent.");
        Same(locked, result!.Cells,
            "Old animation pixels contaminated the first post-Retry board.");
    }
    internal static void KnownEmptyQueueChangesStayBaselineUntilFirstLock()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var oldQueue = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z);
        var activeAndGhost = Empty();
        AddO(activeAndGhost, 0);
        Set(activeAndGhost, 4, 18, CellKind.O);
        Set(activeAndGhost, 5, 18, CellKind.O);
        Set(activeAndGhost, 4, 19, CellKind.O);
        Set(activeAndGhost, 5, 19, CellKind.O);
        Assert(tracker.Observe(
            activeAndGhost,
            oldQueue,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 100) is null,
            "The first quarantined NEXT baseline invented a placement.");

        var newQueue = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            activeAndGhost,
            newQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 200) is null,
            "An old-to-new queue shift before gameplay invented a lock.");
        Assert(tracker.Observe(
            activeAndGhost,
            newQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 210) is null,
            "A quarantined queue replacement armed a delayed phantom lock.");

        var firstLocked = Empty();
        AddO(firstLocked, 0);
        var first = tracker.Observe(
            firstLocked,
            newQueue,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 300)],
            frameTimestampTicks: 310);
        Assert(first?.PlacementCount == 1 && first.BoardRevision == 2,
            "The first real Hard Drop did not exit NEXT quarantine.");
    }
    internal static void FirstPostRestartQueueBaselineClearsLockDebt()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var firstLocked = Empty();
        AddO(firstLocked, 0);
        var first = tracker.Observe(
            firstLocked,
            [],
            0,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 100)],
            frameTimestampTicks: 110);
        Assert(first?.BoardRevision == 2,
            "The queue-less first restart lock did not commit.");

        var baseline = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            firstLocked,
            baseline,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 200) is null,
            "The first post-restart queue baseline duplicated the first lock.");

        var secondLocked = (CellKind[])firstLocked.Clone();
        AddO(secondLocked, 2);
        var shifted = Queue(
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J,
            TetrominoKind.L);
        Assert(tracker.Observe(
            secondLocked,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 300) is null,
            "The natural second lock did not receive its merge frame.");
        var second = tracker.Observe(
            secondLocked,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 310);
        Assert(second?.BoardRevision == 3 && second.PlacementCount == 1,
            "The first restart lock left acknowledgement debt that hid the next lock.");
    }
    internal static void NextFirstThenDelayedHardDropMergesExactlyOnce()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        var shifted = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            locked,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 200) is null,
            "Queue-only evidence must wait one frame for a delayed input callback.");

        var delayed = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 190),
        };
        var result = tracker.Observe(
            locked,
            shifted,
            2,
            delayed,
            frameTimestampTicks: 210);
        Assert(result?.PlacementCount == 1 &&
               result.ParentBoardRevision == 1 &&
               result.BoardRevision == 2,
            "A delayed Hard Drop did not merge into its earlier NEXT boundary.");
        Assert(tracker.Observe(
            locked,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 220) is null,
            "The merged delayed Hard Drop created a phantom second placement.");
    }
    internal static void DelayedHoldCancelsProvisionalQueueLock()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            settled,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 200) is null,
            "Provisional HOLD/lock evidence unexpectedly committed.");

        Assert(tracker.Observe(
            settled,
            shifted,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Hold, 190)],
            frameTimestampTicks: 210) is null,
            "A delayed HOLD must remove the provisional placement.");

        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        var result = tracker.Observe(
            locked,
            shifted,
            2,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 300)],
            frameTimestampTicks: 310);
        Assert(result?.PlacementCount == 1 && result.BoardRevision == 2,
            "A delayed HOLD left a phantom lock or poisoned the next real lock.");
        Same(locked, result!.Cells,
            "The post-HOLD real lock committed the wrong board.");
    }
    internal static void OccupiedHoldDoesNotStealLaterNaturalLock()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var initial = Queue(
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z);
        _ = tracker.Observe(
            Empty(),
            initial,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 100);

        var afterEmptyHold = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        Assert(tracker.Observe(
            Empty(),
            afterEmptyHold,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Hold, 190)],
            frameTimestampTicks: 200) is null,
            "The first empty-slot HOLD invented a placement.");

        var firstLocked = Empty();
        AddO(firstLocked, 0);
        var first = tracker.Observe(
            firstLocked,
            afterEmptyHold,
            2,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 250)],
            frameTimestampTicks: 260);
        Assert(first?.BoardRevision == 2,
            "The first real lock did not arm normal queue inference.");

        var afterFirstLock = Queue(
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J,
            TetrominoKind.L);
        Assert(tracker.Observe(
            firstLocked,
            afterFirstLock,
            3,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 270) is null,
            "The delayed NEXT acknowledgement duplicated the first lock.");

        Assert(tracker.Observe(
            firstLocked,
            afterFirstLock,
            3,
            [new VisualBoundaryEvent(3, VisualBoundaryHint.Hold, 300)],
            frameTimestampTicks: 300) is null,
            "An occupied HOLD invented a placement.");

        var secondLocked = (CellKind[])firstLocked.Clone();
        AddO(secondLocked, 2);
        var afterNaturalLock = Queue(
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J,
            TetrominoKind.L,
            TetrominoKind.T);
        Assert(tracker.Observe(
            secondLocked,
            afterNaturalLock,
            4,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 400) is null,
            "Queue-only natural lock did not receive its one-frame merge window.");
        var result = tracker.Observe(
            secondLocked,
            afterNaturalLock,
            4,
            [
                new VisualBoundaryEvent(4, VisualBoundaryHint.Hold, 390),
                new VisualBoundaryEvent(5, VisualBoundaryHint.Lock, 395),
            ],
            frameTimestampTicks: 410);
        Assert(result?.PlacementCount == 1 && result.BoardRevision == 3,
            "A delayed occupied HOLD consumed the following lock inference token.");
    }
    internal static void StaleUnknownHoldDoesNotStealLaterNaturalLock()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
            TetrominoKind.J);
        var started = Stopwatch.GetTimestamp();
        Assert(tracker.Observe(
            settled,
            shifted,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: started) is null,
            "Queue-derived lock skipped its merge window.");

        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        var result = tracker.Observe(
            locked,
            shifted,
            2,
            [
                new VisualBoundaryEvent(
                    1,
                    VisualBoundaryHint.Hold,
                    started - Stopwatch.Frequency),
                new VisualBoundaryEvent(
                    2,
                    VisualBoundaryHint.Lock,
                    started - (Stopwatch.Frequency / 1000)),
            ],
            frameTimestampTicks: started + (Stopwatch.Frequency / 100));
        Assert(result?.PlacementCount == 1 && result.BoardRevision == 2,
            "A stale HOLD from an unknown slot consumed the later lock token.");
    }
}
