using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalGarbageRiseTests
{
    internal static void GarbageRiseWithEdgeHolesIsReconciledImmediately()
    {
        foreach (var holeColumn in new[] { 0, Columns - 1 })
        {
            var tracker = SeedTracker(out var settled);
            var locked = AddStandardLPlacement(settled);
            var expected = RiseWithGarbage(locked, holeColumn);
            var rendered = (CellKind[])expected.Clone();
            AddT(rendered, 3, 11, CellKind.T);
            var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
                TetrominoKind.Z, TetrominoKind.J);

            var result = tracker.Observe(rendered, shifted, 2);

            Assert(result?.Mode == "placement-garbage-reconciled",
                $"One-row garbage rise with edge hole {holeColumn} was not reconciled immediately.");
            Assert(result!.PlacementCount == 1,
                $"One-row garbage rise with edge hole {holeColumn} consumed the wrong lock count.");
            Assert(result.GarbageRowsAdded == 1,
                $"One-row garbage rise with edge hole {holeColumn} reported the wrong rise count.");
            Same(expected, result.Cells,
                $"One-row garbage rise with edge hole {holeColumn} produced the wrong board or retained active pixels.");
        }
    }

    internal static void MultipleGarbageRowsWithDifferentHolesAreReconciled()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var expected = RiseWithGarbage(locked, 1, 8, 4);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(expected, shifted, 2);

        Assert(result?.Mode == "placement-garbage-reconciled",
            "Three garbage rows with different holes were not reconciled immediately.");
        Assert(result!.PlacementCount == 1,
            "A multi-row garbage rise consumed the wrong lock count.");
        Assert(result.GarbageRowsAdded == 3,
            "A multi-row garbage rise reported the wrong rise count.");
        Same(expected, result.Cells,
            "A multi-row garbage rise produced the wrong board.");
    }

    internal static void LargeGarbageRiseCountsStayWithinRecoveryBudget()
    {
        var elapsedByCount = new List<string>();
        foreach (var riseCount in new[] { 10, 18, 19 })
        {
            var tracker = SeedTracker(out var settled);
            var locked = AddStandardLPlacement(settled);
            var holes = Enumerable.Range(0, riseCount)
                .Select(index => ((index * 7) + 3) % Columns)
                .ToArray();
            var raw = RiseWithGarbage(locked, holes);
            var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
                TetrominoKind.Z, TetrominoKind.J);

            var started = Stopwatch.GetTimestamp();
            var result = tracker.Observe(raw, shifted, 2);
            var elapsed = Stopwatch.GetElapsedTime(started);
            elapsedByCount.Add($"{riseCount}={elapsed.TotalMilliseconds:F1}ms");

            Assert(elapsed < TimeSpan.FromMilliseconds(100),
                $"A {riseCount}-row garbage transition exceeded 100 ms " +
                $"({elapsed.TotalMilliseconds:F1} ms).");
            if (riseCount < Rows - 1)
            {
                Assert(result?.Mode == "placement-garbage-reconciled",
                    $"A safe {riseCount}-row garbage rise did not reconcile within the recovery budget.");
                Assert(result!.GarbageRowsAdded == riseCount && result.PlacementCount == 1,
                    $"A safe {riseCount}-row garbage rise reported the wrong transition span.");
                Same(raw, result.Cells,
                    $"A safe {riseCount}-row garbage rise produced the wrong board.");
            }
            else
            {
                Assert(result?.Mode == "history-lost-hidden-rows",
                    "A 19-row rise did not fail closed after pushing known cells above row 20.");
            }
        }

        Console.WriteLine($"large garbage reconciliation {string.Join(", ", elapsedByCount)}");
    }

    internal static void PureGarbageRiseAfterLockAndSplitBatchAdvancesRevision()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var lockResult = tracker.Observe(locked, shifted, 2);

        Assert(lockResult?.Mode == "placement-reconciled",
            "The parent lock was not reconciled before the pure garbage rise.");
        Assert(lockResult!.PlacementCount == 1 &&
               lockResult.ParentBoardRevision == 1 &&
               lockResult.BoardRevision == 2,
            "The parent lock advanced the wrong visual lineage.");

        var firstRisen = RiseWithGarbage(locked, 2);
        var firstRise = tracker.Observe(firstRisen, shifted, 2);

        Assert(firstRise?.Mode == "garbage-rise-reconciled",
            "A pure garbage rise after a confirmed lock was not reconciled.");
        Assert(firstRise!.PlacementCount == 0,
            "A pure garbage rise incorrectly consumed a placement.");
        Assert(firstRise.ParentBoardRevision == 2 &&
               firstRise.BoardRevision == 3,
            "A pure garbage rise did not advance exactly one visual revision.");
        Assert(firstRise.GarbageRowsAdded == 1,
            "A pure garbage rise reported the wrong row count.");
        Same(firstRisen, firstRise.Cells,
            "A pure garbage rise produced the wrong board.");

        var secondRisen = RiseWithGarbage(firstRisen, 7);
        var secondRise = tracker.Observe(secondRisen, shifted, 2);

        Assert(secondRise?.Mode == "garbage-rise-reconciled",
            "A later split garbage batch was not reconciled independently.");
        Assert(secondRise!.PlacementCount == 0,
            "A later split garbage batch incorrectly consumed a placement.");
        Assert(secondRise.ParentBoardRevision == 3 &&
               secondRise.BoardRevision == 4,
            "A later split garbage batch did not advance exactly one visual revision.");
        Assert(secondRise.GarbageRowsAdded == 1,
            "A later split garbage batch merged with an earlier rise.");
        Same(secondRisen, secondRise.Cells,
            "A later split garbage batch produced the wrong board.");
    }

    internal static void PureGarbageRiseStripsAlignedActiveAndGhostExtras()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(locked, shifted, 2)?.Mode == "placement-reconciled",
            "The active/ghost garbage-rise parent lock was not reconciled.");

        var expected = RiseWithGarbage(locked, 6);
        var raw = (CellKind[])expected.Clone();
        AddHorizontal(raw, 3, 18, CellKind.I, 4);
        AddHorizontal(raw, 3, 3, CellKind.I, 4);

        var result = tracker.Observe(raw, shifted, 2);

        Assert(result?.Mode == "garbage-rise-reconciled",
            "Aligned active and ghost pixels blocked a pure garbage rise.");
        Assert(result!.PlacementCount == 0 &&
               result.ParentBoardRevision == 2 &&
               result.BoardRevision == 3,
            "An active/ghost garbage rise advanced the wrong lineage.");
        Assert(result.GarbageRowsAdded == 1,
            "An active/ghost garbage rise reported the wrong row count.");
        Same(expected, result.Cells,
            "Active or ghost pixels entered the reconciled garbage board.");
    }

    internal static void PureGarbageRiseRejectsOneRowWrongGhost()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(locked, shifted, 2)?.Mode == "placement-reconciled",
            "The wrong-ghost garbage-rise parent lock was not reconciled.");

        var expected = RiseWithGarbage(locked, 6);
        var raw = (CellKind[])expected.Clone();
        AddHorizontal(raw, 3, 18, CellKind.I, 4);
        AddHorizontal(raw, 3, 4, CellKind.I, 4); // true landing is y=3

        Assert(tracker.Observe(raw, shifted, 2) is null,
            "A one-row-wrong garbage-rise ghost was removed as an exact hard drop.");
    }

    internal static void PureGarbageRiseStripsFallenActiveAndGhostExtras()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(locked, shifted, 2)?.Mode == "placement-reconciled",
            "The fallen active/ghost garbage-rise parent lock was not reconciled.");

        var expected = RiseWithGarbage(locked, 6);
        var raw = (CellKind[])expected.Clone();
        AddHorizontal(raw, 3, 10, CellKind.I, 4);
        AddHorizontal(raw, 3, 3, CellKind.I, 4);

        var result = tracker.Observe(raw, shifted, 2);

        Assert(result?.Mode == "garbage-rise-reconciled",
            "An active piece below the restart spawn band blocked garbage recovery.");
        Assert(result!.PlacementCount == 0 && result.GarbageRowsAdded == 1,
            "A fallen active/ghost pair consumed a lock or reported the wrong rise.");
        Same(expected, result.Cells,
            "A fallen active/ghost pair entered the reconciled garbage board.");
    }

    internal static void PureGarbageRiseDoesNotStripLoneFloorTetromino()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(locked, shifted, 2)?.Mode == "placement-reconciled",
            "The lone-floor safety parent lock was not reconciled.");

        var expectedRise = RiseWithGarbage(locked, 9);
        var ambiguous = (CellKind[])expectedRise.Clone();
        AddO(ambiguous, 6, bottomY: 1);

        Assert(tracker.Observe(ambiguous, shifted, 2) is null,
            "A lone supported floor tetromino was stripped as an active piece.");
    }

    internal static void PureGarbageRiseStripsFallingSpawnTetromino()
    {
        var tracker = SeedTracker(out var settled);
        var expected = RiseWithGarbage(settled, 5);
        var raw = (CellKind[])expected.Clone();
        AddHorizontal(raw, 3, 17, CellKind.I, 4);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var result = tracker.Observe(raw, queue, 1);

        Assert(result?.Mode == "garbage-rise-reconciled",
            "A falling spawn-band piece blocked a proven pure garbage rise.");
        Same(expected, result!.Cells,
            "A falling spawn-band piece entered the reconciled garbage board.");
    }

    internal static void PureGarbageRiseDoesNotStripGroundedSpawnTetromino()
    {
        var tracker = new TemporalBoardTracker();
        var tallStack = Empty();
        for (var y = 0; y <= 14; y++)
        {
            Set(tallStack, 4, y, CellKind.L);
            Set(tallStack, 5, y, CellKind.L);
        }

        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var seedFirst = (CellKind[])tallStack.Clone();
        AddT(seedFirst, 0, 0, CellKind.T);
        AddT(seedFirst, 0, 10, CellKind.T);
        var seedSecond = (CellKind[])tallStack.Clone();
        AddT(seedSecond, 0, 0, CellKind.T);
        AddT(seedSecond, 0, 9, CellKind.T);
        Assert(tracker.Observe(seedFirst, queue, 1) is null,
            "Grounded-spawn fixture did not seed its first frame.");
        Assert(tracker.Observe(seedSecond, queue, 1)?.Mode == "initial-consensus",
            "Grounded-spawn fixture did not establish its parent board.");

        var raw = RiseWithGarbage(tallStack, 9);
        AddO(raw, 4, bottomY: 16);

        Assert(tracker.Observe(raw, queue, 1) is null,
            "A grounded spawn-band lock was discarded as a falling active piece.");
    }

    internal static void PendingLockSurvivesPureGarbageRise()
    {
        var tracker = SeedTracker(out var settled);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var risen = RiseWithGarbage(settled, 9);
        var rise = tracker.Observe(
            risen,
            queue,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 100)],
            frameTimestampTicks: 110);

        Assert(rise?.Mode == "garbage-rise-reconciled",
            "A pure rise was not committed while the next lock was pending.");
        Assert(rise!.PlacementCount == 0 &&
               rise.ParentBoardRevision == 1 &&
               rise.BoardRevision == 2 &&
               rise.GarbageRowsAdded == 1,
            "A pending pure rise consumed the lock or advanced the wrong lineage.");
        Same(risen, rise.Cells,
            "A pending pure rise produced the wrong structural board.");

        var locked = (CellKind[])risen.Clone();
        Set(locked, 2, 1, CellKind.L);
        Set(locked, 3, 1, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        Set(locked, 4, 2, CellKind.L);
        var placement = tracker.Observe(
            locked,
            queue,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 120);

        Assert(placement?.Mode == "placement-reconciled" &&
               placement.PlacementCount == 1,
            "The lock pending across a pure rise was not consumed exactly once.");
        Assert(placement!.ParentBoardRevision == 2 &&
               placement.BoardRevision == 3 &&
               placement.GarbageRowsAdded == 0,
            "The post-rise placement advanced the wrong visual lineage.");
        Same(locked, placement.Cells,
            "The post-rise pending placement produced the wrong board.");
        Assert(tracker.Observe(locked, queue, 1, [], 130) is null,
            "The pending lock survived its post-rise legal placement twice.");
    }

    internal static void HistoricalGarbageRisePrecedesPendingDownHolePlacement()
    {
        var tracker = SeedTracker(out var settled);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var risen = RiseWithGarbage(settled, 4);
        tracker.RecordRawHistory(risen, frameTimestampTicks: 150);

        // Filling the one-cell garbage hole clears that row. The three remaining
        // I cells collapse while the older field returns to its pre-rise height.
        var downHoleLock = (CellKind[])settled.Clone();
        for (var y = 0; y < 3; y++)
        {
            Set(downHoleLock, 4, y, CellKind.I);
        }

        var recoveredRise = tracker.Observe(
            downHoleLock,
            queue,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 200)],
            frameTimestampTicks: 210);

        Assert(recoveredRise?.Mode == "garbage-rise-reconciled" &&
               recoveredRise.PlacementCount == 0 &&
               recoveredRise.ObservedAtTicks == 150,
            "A dropped pre-boundary garbage frame was not recovered first.");
        Same(risen, recoveredRise!.Cells,
            "Historical garbage recovery produced the wrong structural ancestor.");

        var recoveredPlacement = tracker.Observe(
            downHoleLock,
            queue,
            1,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 220);

        Assert(recoveredPlacement?.Mode == "placement-reconciled" &&
               recoveredPlacement.PlacementCount == 1,
            $"The down-hole placement was not recovered after its garbage ancestor; " +
            $"mode={recoveredPlacement?.Mode ?? "null"}, " +
            $"placements={recoveredPlacement?.PlacementCount.ToString() ?? "null"}.");
        Assert(recoveredPlacement!.ParentBoardRevision == 2 &&
               recoveredPlacement.BoardRevision == 3,
            "Historical rise plus down-hole lock advanced the wrong lineage.");
        Assert(recoveredPlacement.ClearedRowsBeforeCollapse.SequenceEqual([0]),
            "The down-hole placement lost its garbage-line clear evidence.");
        Assert(recoveredPlacement.PlacementCandidates.Count > 0,
            "A single placement recovered around historical garbage lost provenance.");
        Same(downHoleLock, recoveredPlacement.Cells,
            "Historical rise plus down-hole lock produced the wrong board.");
    }

    internal static void ExistingGarbageRowsDoNotInventAnotherRiseForNormalLock()
    {
        var tracker = new TemporalBoardTracker();
        var settled = RiseWithGarbage(Empty(), 4);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(settled, queue, 1) is null,
            "The existing-garbage seed first frame failed.");
        Assert(tracker.Observe(settled, queue, 1)?.Mode == "initial-consensus",
            "The existing-garbage seed did not reach consensus.");

        var locked = (CellKind[])settled.Clone();
        AddO(locked, 0, bottomY: 1);
        var result = tracker.Observe(
            locked,
            queue,
            1,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 100)],
            frameTimestampTicks: 110);

        Assert(result?.Mode == "placement-reconciled" &&
               result.PlacementCount == 1,
            "A normal lock above retained garbage was not reconciled.");
        Assert(result!.GarbageRowsAdded == 0,
            "Retained garbage was incorrectly counted as a new rise.");
        Same(locked, result.Cells,
            "A normal lock above retained garbage produced the wrong board.");
    }

    internal static void LineClearThenGarbageRiseIsReconciled()
    {
        var tracker = new TemporalBoardTracker();
        var almostFull = Empty();
        for (var x = 0; x < Columns; x++)
        {
            if (x is < 3 or > 6)
            {
                Set(almostFull, x, 0, CellKind.Garbage);
            }
        }

        var queue = Queue(TetrominoKind.O, TetrominoKind.S, TetrominoKind.Z,
            TetrominoKind.J, TetrominoKind.L);
        Assert(tracker.Observe(almostFull, queue, 1) is null,
            "Line-clear-plus-garbage seed failed.");
        Assert(tracker.Observe(almostFull, queue, 1) is not null,
            "Line-clear-plus-garbage initial board failed.");

        var expected = RiseWithGarbage(Empty(), 9);
        var shifted = Queue(TetrominoKind.S, TetrominoKind.Z, TetrominoKind.J,
            TetrominoKind.L, TetrominoKind.T);
        var result = tracker.Observe(expected, shifted, 2);

        Assert(result?.Mode == "placement-garbage-reconciled",
            "A line clear followed by garbage rise was not reconciled immediately.");
        Assert(result!.PlacementCount == 1,
            "A line clear followed by garbage rise consumed the wrong lock count.");
        Assert(result.GarbageRowsAdded == 1,
            "A line clear followed by garbage rise reported the wrong rise count.");
        Assert(result.ClearedRowsBeforeCollapse.SequenceEqual([0]),
            "A line clear followed by garbage rise lost the cleared-row evidence.");
        Assert(result.PlacementCandidates.Count == 0,
            "Placement-plus-garbage exposed a non-isolated placement event.");
        Same(expected, result.Cells,
            "A line clear followed by garbage rise produced the wrong board.");
    }

    internal static void GarbageLikeBottomRowWithoutUpperShiftIsRejected()
    {
        var tracker = SeedTracker(out var settled);
        var raw = AddStandardLPlacement(settled);
        for (var x = 0; x < Columns; x++)
        {
            Set(raw, x, 0, x == 5 ? CellKind.Empty : CellKind.Garbage);
        }

        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        Assert(tracker.Observe(raw, shifted, 2) is null,
            "A garbage-like bottom row committed without the required upper-board shift.");
        Assert(tracker.Observe(raw, shifted, 2) is null,
            "Stable garbage-like pixels bypassed the upper-board shift proof.");
    }

    internal static void MalformedGarbageFrameFailsClosedBeforeExactRecovery()
    {
        var tracker = SeedTracker(out var settled);
        var exact = RiseWithGarbage(settled, 5);
        var malformed = (CellKind[])exact.Clone();
        Set(malformed, 0, 0, CellKind.Empty);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        Assert(tracker.Observe(malformed, queue, 1) is null,
            "An eight-grey-cell transition was accepted as structural garbage.");

        var recovered = tracker.Observe(exact, queue, 1);
        Assert(recovered?.Mode == "garbage-rise-reconciled",
            "The exact next frame did not recover after transient garbage misclassification.");
        Assert(recovered!.GarbageRowsAdded == 1 && recovered.PlacementCount == 0,
            "Recovered garbage advanced the wrong placement or row count.");
        Same(exact, recovered.Cells,
            "Transient garbage misclassification contaminated the recovered board.");
    }

    internal static void GarbageRiseThatOverflowsVisibleTopIsRejected()
    {
        var tracker = new TemporalBoardTracker();
        var settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);
        for (var row = 0; row < Rows; row++) Set(settled, 9, row, CellKind.Garbage);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(settled, queue, 1) is null,
            "Top-overflow seed first frame failed.");
        Assert(tracker.Observe(settled, queue, 1) is not null,
            "Top-overflow seed consensus failed.");

        var locked = AddStandardLPlacement(settled);
        var raw = RiseWithGarbage(locked, 4);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var results = new List<TemporalBoardResult>();
        for (var frame = 0; frame < 12; frame++)
        {
            var result = tracker.Observe(raw, shifted, 2);
            if (result is not null)
            {
                results.Add(result);
            }
        }

        Assert(results.Count == 1,
            $"Top overflow emitted {results.Count} results instead of one terminal warning.");
        Assert(results[0].Mode == "history-lost-hidden-rows",
            $"The first top-overflow result was {results[0].Mode}.");
        Assert(results[0].PlacementCount == 0 &&
               results[0].ParentBoardRevision == 1 &&
               results[0].BoardRevision == 1,
            "Top overflow advanced or consumed the accepted visual lineage.");
        Assert(!results.Any(static result =>
                result.Mode is "initial-consensus" or "history-resync-consensus"),
            "Stable cropped pixels silently re-seeded a board after top overflow.");
    }

}
