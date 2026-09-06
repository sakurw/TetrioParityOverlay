using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalPlacementTests
{
    internal static void NormalLockIsAcceptedOnFirstCompleteFrame()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);

        var raw = (CellKind[])locked.Clone();
        AddT(raw, 3, 11, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);
        Assert(result is not null, "Complete lock should be accepted on its first frame.");
        Assert(result!.Mode == "placement-reconciled", "Placement model was not used.");
        Assert(result.ParentBoardRevision == 1 && result.BoardRevision == 2,
            "The legal lock did not advance exactly one visual transition.");
        Assert(result.GarbageRowsAdded == 0,
            "A normal legal placement was incorrectly classified as garbage rise.");
        Assert(result.Cells.AsSpan().SequenceEqual(locked), "New active piece entered reconciled board.");
        Assert(result.PlacementCandidates.Count == 1,
            "A proven single no-clear placement did not publish provenance.");
        var provenance = result.PlacementCandidates.Single();
        Assert(provenance.Piece == TetrominoKind.L,
            "The no-clear provenance reported the wrong piece.");
        Assert(provenance.PlacedCells.SequenceEqual(
            [
                new VisualPlacementCell(2, 0),
                new VisualPlacementCell(3, 0),
                new VisualPlacementCell(4, 0),
                new VisualPlacementCell(4, 1),
            ]),
            "The no-clear provenance lost the locked cells.");
    }

    internal static void TstPublishesCompleteImmutablePlacementProvenance()
    {
        const int axis = 4;
        const int referenceRow = 4;
        var tracker = new TemporalBoardTracker();
        var before = Empty();
        for (var y = 0; y <= referenceRow + 2; y++)
        {
            var rowKind = y switch
            {
                0 => CellKind.J,
                1 => CellKind.L,
                2 => CellKind.S,
                3 => CellKind.Z,
                4 => CellKind.I,
                5 => CellKind.O,
                _ => CellKind.Garbage,
            };
            for (var x = 0; x < Columns; x++)
            {
                var isHole = x == axis ||
                    (y == referenceRow + 1 && x == axis + 1);
                if (!isHole)
                {
                    Set(before, x, y, rowKind);
                }
            }
        }

        var after = Empty();
        for (var y = 0; y < referenceRow; y++)
        {
            var rowKind = y switch
            {
                0 => CellKind.J,
                1 => CellKind.L,
                2 => CellKind.S,
                _ => CellKind.Z,
            };
            for (var x = 0; x < Columns; x++)
            {
                if (x != axis)
                {
                    Set(after, x, y, rowKind);
                }
            }
        }

        var beforeExpected = ToBottomOrigin(before);
        var afterExpected = ToBottomOrigin(after);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        var beforeFirst = (CellKind[])before.Clone();
        AddT(beforeFirst, 0, 7, CellKind.T);
        AddT(beforeFirst, 0, 14, CellKind.T);
        var beforeSecond = (CellKind[])before.Clone();
        AddT(beforeSecond, 0, 7, CellKind.T);
        AddT(beforeSecond, 0, 13, CellKind.T);
        Assert(tracker.Observe(beforeFirst, queue, 1) is null,
            "TST seed first frame failed.");
        Assert(tracker.Observe(beforeSecond, queue, 1) is not null,
            "TST seed consensus failed.");

        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var result = tracker.Observe(after, shifted, 2);

        Assert(result?.Mode == "placement-reconciled",
            "The three-line T placement was not visually reconciled.");
        Assert(result!.PlacementCount == 1 && result.GarbageRowsAdded == 0,
            "The TST provenance was not isolated to one non-garbage placement.");
        Assert(result.ClearedRowsBeforeCollapse.SequenceEqual([4, 5, 6]),
            "The TST result lost its three actual cleared rows.");
        Assert(result.PlacementCandidates.Count == 1,
            "The exact TST did not publish its placement candidate.");

        var provenance = result.PlacementCandidates.Single();
        Assert(provenance.Piece == TetrominoKind.T,
            "The TST provenance reported the wrong piece.");
        Assert(provenance.OriginX == axis && provenance.OriginY == referenceRow,
            "The TST provenance reported the wrong bottom-origin placement origin.");
        Assert(provenance.PlacedCells.SequenceEqual(
            [
                new VisualPlacementCell(axis, referenceRow),
                new VisualPlacementCell(axis, referenceRow + 1),
                new VisualPlacementCell(axis + 1, referenceRow + 1),
                new VisualPlacementCell(axis, referenceRow + 2),
            ]),
            "The TST provenance did not preserve its four sorted T cells.");
        Assert(provenance.ClearedRowsBeforeCollapse.SequenceEqual([4, 5, 6]),
            "The TST provenance did not preserve all three clears.");
        Assert(provenance.GarbageRowsAdded == 0,
            "A pure TST provenance unexpectedly included garbage rise.");
        Assert(provenance.BeforeBottomCells.SequenceEqual(beforeExpected) &&
               provenance.AfterCollapseBottomCells.SequenceEqual(afterExpected),
            "The TST provenance did not preserve its before/after-collapse boards.");

        var corePlacement = new LockedPlacementTransition(
            ToBoardSnapshot(provenance.BeforeBottomCells),
            ToBoardSnapshot(provenance.AfterCollapseBottomCells),
            CellKind.T,
            provenance.PlacedCells
                .Select(static point => new GridPoint(point.X, point.Y))
                .ToArray(),
            provenance.ClearedRowsBeforeCollapse.ToArray());
        var transition = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(
                corePlacement,
                [new ParityFrame(axis, referenceRow)]));
        Assert(transition.ScopeStatus == TransitionScopeStatus.ExactAffine &&
               transition.ActualClearCount == 3 &&
               transition.DisplayKind == SpinClearDisplayKind.Triple &&
               transition.EventClass == ProjectedTransitionClass.F2,
            "Visual TST provenance did not produce the expected exact F2 transition.");
        var sourceRaw = ToRaw(transition.SourceParity!);
        var postRaw = ToRaw(transition.CanonicalPostParity!);
        Assert(sourceRaw == new PtVector(0, 2) && postRaw == PtVector.Zero,
            "Visual TST provenance produced the wrong raw before/after recount.");
        Assert(transition.EventTransform is { } eventTransform &&
               PtAlgebra.Apply(eventTransform, sourceRaw) == postRaw,
            "Visual TST affine result disagrees with the direct raw recount.");

        Array.Fill(before, CellKind.Z);
        Array.Fill(after, CellKind.Z);
        Assert(provenance.BeforeBottomCells.SequenceEqual(beforeExpected) &&
               provenance.AfterCollapseBottomCells.SequenceEqual(afterExpected),
            "Published provenance retained mutable source board arrays.");
        Assert(provenance.BeforeBottomCells is IList<CellKind> beforeList &&
               beforeList.IsReadOnly &&
               provenance.AfterCollapseBottomCells is IList<CellKind> afterList &&
               afterList.IsReadOnly,
            "Published provenance board views are mutable.");
    }

    internal static void SamePostGroupingRetainsDistinctProvenance()
    {
        // Under the exact tracker model a natural collision is unreachable: for a
        // fixed Before and clear-row set, cells in a cleared row are precisely its
        // pre-placement holes, while collapse maps every non-cleared source cell
        // injectively into Post. Those two sets uniquely recover all four placed
        // cells, and no two tetromino kinds share one translated four-cell shape.
        // Feed the grouping boundary directly so future tolerant recognition cannot
        // regress to first-candidate-wins when that invariant is relaxed.
        var before = new CellKind[Columns * Rows];
        var after = new CellKind[Columns * Rows];
        var first = new VisualPlacementProvenance(
            TetrominoKind.T,
            orientationIndex: 0,
            originX: 0,
            originY: 0,
            [
                new VisualPlacementCell(0, 0),
                new VisualPlacementCell(1, 0),
                new VisualPlacementCell(2, 0),
                new VisualPlacementCell(1, 1),
            ],
            before,
            after,
            [0],
            garbageRowsAdded: 0);
        var canonicalDuplicate = new VisualPlacementProvenance(
            TetrominoKind.T,
            orientationIndex: 3,
            originX: 8,
            originY: 12,
            [
                new VisualPlacementCell(1, 1),
                new VisualPlacementCell(2, 0),
                new VisualPlacementCell(0, 0),
                new VisualPlacementCell(1, 0),
            ],
            before,
            after,
            [0],
            garbageRowsAdded: 0);
        var distinct = new VisualPlacementProvenance(
            TetrominoKind.I,
            orientationIndex: 0,
            originX: 3,
            originY: 0,
            [
                new VisualPlacementCell(3, 0),
                new VisualPlacementCell(4, 0),
                new VisualPlacementCell(5, 0),
                new VisualPlacementCell(6, 0),
            ],
            before,
            after,
            [0],
            garbageRowsAdded: 0);
        var source = new List<VisualPlacementProvenance>
        {
            first,
            canonicalDuplicate,
            distinct,
        };

        var grouped = VisualPlacementProvenanceGrouping
            .CanonicalizeSamePostCandidates(source);
        source.Clear();

        Assert(grouped.Count == 2,
            "Same-post grouping removed a distinct placement or retained a canonical duplicate.");
        Assert(ReferenceEquals(grouped[0], first) &&
               ReferenceEquals(grouped[1], distinct),
            "Same-post grouping became dependent on orientation/origin or source-list mutation.");
        Assert(grouped[0].Piece != grouped[1].Piece &&
               !grouped[0].PlacedCells.SequenceEqual(grouped[1].PlacedCells),
            "The retained same-post hypotheses are not genuinely distinct provenance.");
    }

    internal static void IncompleteTransitionWaitsForCompletePixels()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var transition = (CellKind[])settled.Clone();
        AddT(transition, 3, 11, CellKind.T);
        Assert(tracker.Observe(transition, shifted, 2) is null,
            "A frame missing the locked piece must not be accepted.");
        Assert(tracker.Observe(transition, shifted, 2) is null,
            "Repeated pre-lock pixels must keep the NEXT boundary armed.");

        var complete = (CellKind[])settled.Clone();
        Set(complete, 2, 0, CellKind.L);
        Set(complete, 3, 0, CellKind.L);
        Set(complete, 4, 0, CellKind.L);
        Set(complete, 4, 1, CellKind.L);
        AddT(complete, 4, 10, CellKind.T);
        var result = tracker.Observe(complete, shifted, 2);
        Assert(result?.Mode == "placement-reconciled",
            "First complete frame after an animation must reconcile immediately.");
    }

    internal static void LineClearIsReconciledImmediately()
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
        Assert(tracker.Observe(almostFull, queue, 1) is null, "Line-clear seed failed.");
        Assert(tracker.Observe(almostFull, queue, 1) is not null, "Line-clear initial board failed.");

        var raw = Empty();
        Set(raw, 4, 10, CellKind.O);
        Set(raw, 5, 10, CellKind.O);
        Set(raw, 4, 11, CellKind.O);
        Set(raw, 5, 11, CellKind.O);
        var shifted = Queue(TetrominoKind.S, TetrominoKind.Z, TetrominoKind.J,
            TetrominoKind.L, TetrominoKind.T);
        var result = tracker.Observe(raw, shifted, 2);
        Assert(result?.Mode == "placement-reconciled", "Line clear did not reconcile immediately.");
        Assert(result!.ClearedRowsBeforeCollapse.SequenceEqual([0]), "Cleared row was not reported.");
        Assert(Occupied(result.Cells) == 0, "Active piece remained after line clear.");
    }

    internal static void InvalidStablePixelsNeverAdvanceVisualLineage()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var invalid = (CellKind[])settled.Clone();
        Set(invalid, 9, 0, CellKind.Z);
        AddT(invalid, 3, 11, CellKind.T);

        Assert(tracker.Observe(invalid, shifted, 2) is null,
            "An invalid first transition frame must not be accepted.");
        Assert(tracker.Observe(invalid, shifted, 2) is null,
            "Two stable frames are not proof of one legal placement.");

        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        AddT(locked, 4, 10, CellKind.T);
        var recovered = tracker.Observe(locked, shifted, 2);

        Assert(recovered is not null,
            "The tracker did not retry from the last proven parent board.");
        Assert(recovered!.Mode == "placement-reconciled",
            "Recovery bypassed the legal-placement proof.");
        Assert(recovered.ParentBoardRevision == 1 && recovered.BoardRevision == 2,
            "Invalid stable pixels advanced the visual lineage.");
    }

    internal static void StableFallbackPublishesSinglePlacementProvenance()
    {
        var tracker = SeedTracker(out var settled);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        var locked = AddStandardLPlacement(settled);
        var noisyA = (CellKind[])locked.Clone();
        Set(noisyA, 0, 12, CellKind.Z);
        Set(noisyA, 1, 12, CellKind.J);
        Set(noisyA, 2, 12, CellKind.S);
        var noisyB = (CellKind[])locked.Clone();
        Set(noisyB, 7, 14, CellKind.Z);
        Set(noisyB, 8, 14, CellKind.J);
        Set(noisyB, 9, 14, CellKind.S);

        Assert(tracker.Observe(noisyA, shifted, 2) is null,
            "A noisy first transition frame bypassed stable fallback.");
        var recovered = tracker.Observe(noisyB, shifted, 2);

        Assert(recovered?.Mode == "placement-reconciled" &&
               recovered.PlacementCount == 1 &&
               recovered.Cells.AsSpan().SequenceEqual(locked),
            "Stable intersection did not recover the single locked placement.");
        Assert(recovered!.PlacementCandidates.Count == 1 &&
               recovered.PlacementCandidates[0].Piece == TetrominoKind.L,
            "Stable reconciliation lost its single-placement provenance.");
    }

    internal static void AmbiguousClearHistoryDoesNotAdvanceVisualLineage()
    {
        var tracker = new TemporalBoardTracker();
        var accepted = GarbageBoard(
            "###.######",
            "#...######",
            "###.######",
            "####.#..#.",
            "..##..##..");
        var initialQueue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(accepted, initialQueue, 1) is null,
            "Ambiguous-history seed failed.");
        var initial = tracker.Observe(accepted, initialQueue, 1);
        Assert(initial?.BoardRevision == 1,
            "Ambiguous-history initial consensus failed.");

        var raw = GarbageBoard(
            "###.######",
            "####.#..#.",
            "..##..##..");
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(raw, shifted, 2) is null,
            "Two equal post-boards with different clear histories must remain ambiguous.");
        Assert(tracker.Observe(raw, shifted, 2) is null,
            "Stable pixels must not erase clear-history ambiguity.");
    }
    internal static void BenchmarkPlacementReconciliation()
    {
        const int iterations = 200;
        long elapsedTicks = 0;
        for (var index = 0; index < iterations; index++)
        {
            var tracker = SeedTracker(out var settled);
            var locked = (CellKind[])settled.Clone();
            Set(locked, 2, 0, CellKind.L);
            Set(locked, 3, 0, CellKind.L);
            Set(locked, 4, 0, CellKind.L);
            Set(locked, 4, 1, CellKind.L);
            AddT(locked, 3, 11, CellKind.T);
            var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
                TetrominoKind.Z, TetrominoKind.J);

            var started = Stopwatch.GetTimestamp();
            var result = tracker.Observe(locked, shifted, 2);
            elapsedTicks += Stopwatch.GetTimestamp() - started;
            Assert(result is not null, "Benchmark reconciliation failed.");
        }

        var meanMicroseconds = elapsedTicks * 1_000_000.0 / Stopwatch.Frequency / iterations;
        Console.WriteLine($"temporal placement mean={meanMicroseconds:F1} us ({iterations} iterations)");
    }
}
