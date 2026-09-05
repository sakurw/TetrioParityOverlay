using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalBoardTrackerTests
{
    private const int Columns = 10;
    private const int Rows = 20;

    internal static void RunAll()
    {
        InitialConsensusRejectsMovingActivePiece();
        InitialConsensusUsesEmptyRowProofWithoutMotion();
        UnsupportedRowsRejectFragmentedCurrentWithoutLosingHistory();
        TrustedCurrentHintResolvesStationaryHistory();
        CollapsedFloorPieceWaitsForMotion();
        MovingCollapsedPieceSeedsOnlyStructuralBoard();
        StackConnectedCollapsedPieceWaitsDuringHistoryReseed();
        LockBoundaryKeepsFormerCollapsedPieceAsTerrain();
        ExactActiveGhostPublishesCurrentWithoutQueueShift();
        QueueEpochChangeRepublishesUnchangedCurrent();
        HoldBoundaryRepublishesSameKindCurrent();
        MisalignedGhostDoesNotPublishCurrent();
        NormalLockIsAcceptedOnFirstCompleteFrame();
        NonTetrominoExtrasRespectWholeRowSupport();
        SameColorConsecutiveLockKeepsCanonicalActiveGhostPairOutOfBoard();
        UnsupportedWrongGhostDoesNotBlockTerrain();
        StationarySeparatedShapesRecoverWithoutMovement();
        TstPublishesCompleteImmutablePlacementProvenance();
        SamePostGroupingRetainsDistinctProvenance();
        GarbageRiseWithEdgeHolesIsReconciledImmediately();
        MultipleGarbageRowsWithDifferentHolesAreReconciled();
        LargeGarbageRiseCountsStayWithinRecoveryBudget();
        PureGarbageRiseAfterLockAndSplitBatchAdvancesRevision();
        PureGarbageRiseStripsAlignedActiveAndGhostExtras();
        PureGarbageRiseRejectsOneRowWrongGhost();
        PureGarbageRiseStripsFallenActiveAndGhostExtras();
        PureGarbageRiseStripsFallingSpawnTetromino();
        PureGarbageRiseDoesNotStripGroundedSpawnTetromino();
        PureGarbageRiseDoesNotStripLoneFloorTetromino();
        PendingLockSurvivesPureGarbageRise();
        HistoricalGarbageRisePrecedesPendingDownHolePlacement();
        ExistingGarbageRowsDoNotInventAnotherRiseForNormalLock();
        IncompleteTransitionWaitsForCompletePixels();
        HoldShiftDoesNotInventLockedCells();
        LineClearIsReconciledImmediately();
        LineClearThenGarbageRiseIsReconciled();
        GarbageLikeBottomRowWithoutUpperShiftIsRejected();
        MalformedGarbageFrameFailsClosedBeforeExactRecovery();
        GarbageRiseThatOverflowsVisibleTopIsRejected();
        InvalidStablePixelsNeverAdvanceVisualLineage();
        StableFallbackPublishesSinglePlacementProvenance();
        AmbiguousClearHistoryDoesNotAdvanceVisualLineage();
        HardDropInputRecoversMissingNextRevision();
        TwoHardDropsRecoverSkippedNextState();
        TwoUnresolvedHardDropsRecoverFromOneFinalFrame();
        HardDropThenHoldPreservesLockBoundary();
        HardDropThenOccupiedHoldUsesRowSupportProof();
        KnownEmptyRestartIgnoresOldAnimation();
        KnownEmptyQueueChangesStayBaselineUntilFirstLock();
        FirstPostRestartQueueBaselineClearsLockDebt();
        NextFirstThenDelayedHardDropMergesExactlyOnce();
        DelayedHoldCancelsProvisionalQueueLock();
        OccupiedHoldDoesNotStealLaterNaturalLock();
        StaleUnknownHoldDoesNotStealLaterNaturalLock();
        AmbiguousQueueShiftDoesNotInventPlacement();
        AmbiguousQueueSingleExactPublishesProvenance();
        AmbiguousQueueAcknowledgementPreservesPieceOffset();
        PendingHardDropPreservesAmbiguousRemainder();
        KnownEmptyHoldPreservesAmbiguousPieceOffset();
        AmbiguousQueueExactClearHistoryDoesNotCommit();
        DelayedHardDropTargetsItsQueueRevisionSegment();
        ConcretePrefixPartialCommitPreservesMiddleExplicitRemainder();
        ConcreteOnlyCommitPreservesUnmaterializedAmbiguity();
        SixPendingLocksDoNotCommitShallowNoClearCandidate();
        ConsecutiveAmbiguousQueueRevisionsAccumulateBeforeMaterialization();
        ConsecutiveAmbiguousQueueRevisionsAccumulateAfterMaterialization();
        NextFirstDelayedHardDropPreservesAmbiguousRemainder();
        NextFirstDelayedKnownEmptyHoldRebasesAmbiguousSequence();
        DelayedHoldCleanupPreservesFutureLock();
        MissingBoundaryDivergenceEntersHistoryRecovery();
        AlternatingDivergenceFramesEnterHistoryRecovery();
        FourDelayedLocksWithFourthClearRecoverFromRawHistory();
        UnrecoverableHistoryTransitionsToResyncConsensus();
        MovingActiveAndFloorGhostHistoryResyncs();
        RecoveryBudgetExhaustionFailsClosed();
        BenchmarkPlacementReconciliation();
        Console.WriteLine("PASS temporal board tracker (75 scenarios)");
    }

    private static void InitialConsensusRejectsMovingActivePiece()
    {
        var tracker = new TemporalBoardTracker();
        var settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);

        var first = (CellKind[])settled.Clone();
        AddT(first, 2, 12, CellKind.T);
        var second = (CellKind[])settled.Clone();
        AddT(second, 5, 9, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        Assert(tracker.Observe(first, queue, 1) is null, "Initial frame must only seed consensus.");
        var result = tracker.Observe(second, queue, 1);
        Assert(result is not null, "Second initial frame must produce a board.");
        Assert(result!.Mode == "initial-consensus", "Initial mode is incorrect.");
        Assert(result!.Cells.AsSpan().SequenceEqual(settled), "Moving active cells entered initial board.");
        Assert(result.PlacementCandidates.Count == 0,
            "Initial consensus exposed placement provenance.");
    }

    private static void ExactActiveGhostPublishesCurrentWithoutQueueShift()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var current = tracker.Observe(raw, queue, 1);

        Assert(current?.Mode == "current-piece-observed",
            "An exact active/ghost pair was not published before the first NEXT shift.");
        Assert(current!.CurrentPieceKind == TetrominoKind.T,
            "Exact active/ghost evidence reported the wrong CURRENT kind.");
        Assert(current.ParentBoardRevision == current.BoardRevision &&
               current.PlacementCount == 0,
            "CURRENT-only evidence invented a board transition.");
        Same(settled, current.Cells,
            "CURRENT-only evidence changed the structural board.");
        Assert(tracker.Observe(raw, queue, 1) is null,
            "Unchanged CURRENT evidence was published on every capture frame.");
    }

    private static void QueueEpochChangeRepublishesUnchangedCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        Assert(tracker.Observe(raw, queue, 1)?.Mode == "current-piece-observed",
            "Initial exact CURRENT was not published.");
        var newEpoch = tracker.Observe(raw, queue, 2);

        Assert(newEpoch?.Mode == "current-piece-observed" &&
               newEpoch.CurrentPieceKind == TetrominoKind.T,
            "A new NEXT epoch suppressed unchanged exact CURRENT evidence.");
        Assert(Math.Abs(newEpoch!.Confidence - 0.96) < 0.000001,
            "Exact active/ghost structural evidence changed confidence class.");
        Same(settled, newEpoch.Cells,
            "Epoch-only CURRENT publication changed the structural board.");
    }

    private static void CollapsedFloorPieceWaitsForMotion()
    {
        var tracker = new TemporalBoardTracker();
        var collapsed = Empty();
        AddO(collapsed, 4, bottomY: 0);
        var queue = Queue(TetrominoKind.I, TetrominoKind.T, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        for (var frame = 0; frame < 4; frame++)
        {
            Assert(tracker.Observe(collapsed, queue, 1) is null,
                "A stationary active==ghost O was committed as locked terrain.");
        }
    }

    private static void MovingCollapsedPieceSeedsOnlyStructuralBoard()
    {
        var tracker = new TemporalBoardTracker();
        var first = Empty();
        AddO(first, 2, bottomY: 0);
        var second = Empty();
        AddO(second, 6, bottomY: 0);
        var queue = Queue(TetrominoKind.I, TetrominoKind.T, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        Assert(tracker.Observe(first, queue, 1) is null,
            "Collapsed CURRENT committed on its first frame.");
        var resolved = tracker.Observe(second, queue, 1);
        Assert(resolved?.Mode == "initial-consensus" &&
               resolved.CurrentPieceKind == TetrominoKind.O,
            "A moving collapsed CURRENT did not resolve its structural board.");
        Same(Empty(), resolved!.Cells,
            "A moving collapsed CURRENT entered the structural board.");
    }

    private static void StackConnectedCollapsedPieceWaitsDuringHistoryReseed()
    {
        var structural = Empty();
        for (var x = 3; x <= 8; x++)
        {
            Set(structural, x, 0, CellKind.Garbage);
        }

        var collapsed = (CellKind[])structural.Clone();
        AddO(collapsed, 4, bottomY: 1);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: collapsed);

        for (var frame = 0; frame < 4; frame++)
        {
            Assert(tracker.Observe(collapsed, [], 0) is null,
                "A stationary stack-connected active==ghost O entered history terrain.");
        }

        var moved = (CellKind[])structural.Clone();
        AddO(moved, 7, bottomY: 1);
        var resolved = tracker.Observe(moved, [], 0);
        Assert(resolved?.Mode == "history-resync-consensus" &&
               resolved.CurrentPieceKind == TetrominoKind.O,
            "Moved stack-connected CURRENT did not finish history reseed.");
        Same(structural, resolved!.Cells,
            "History reseed retained the moved collapsed CURRENT.");
    }

    private static void LockBoundaryKeepsFormerCollapsedPieceAsTerrain()
    {
        var locked = Empty();
        AddO(locked, 0, bottomY: 0);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: locked);
        var beforeQueue = Queue(TetrominoKind.O, TetrominoKind.T,
            TetrominoKind.I, TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(locked, beforeQueue, 1) is null,
            "Collapsed pre-lock board resolved without causal evidence.");

        CellKind[] WithNextT(int activeBottomY)
        {
            var frame = (CellKind[])locked.Clone();
            AddT(frame, 4, 0, CellKind.T);
            AddT(frame, 4, activeBottomY, CellKind.T);
            return frame;
        }

        var afterQueue = Queue(TetrominoKind.T, TetrominoKind.I,
            TetrominoKind.S, TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(
            WithNextT(10),
            afterQueue,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 100)],
            frameTimestampTicks: 101) is null,
            "Post-lock history accepted before temporal proof.");
        Assert(tracker.Observe(
            WithNextT(9),
            afterQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 102) is null,
            "Post-lock history accepted with fewer than three frames.");
        var resolved = tracker.Observe(
            WithNextT(8),
            afterQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 103);
        Assert(resolved?.Mode == "history-resync-consensus",
            "A causal lock did not resolve the former collapsed piece as terrain.");
        Same(locked, resolved!.Cells,
            "A causal lock incorrectly removed the former collapsed piece.");
    }

    private static void HoldBoundaryRepublishesSameKindCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(raw, queue, 1)?.Mode == "current-piece-observed",
            "Initial exact CURRENT was not published.");
        Assert(tracker.Observe(raw, queue, 1) is null,
            "CURRENT dedup did not suppress an identical frame.");

        var afterHold = tracker.Observe(
            raw,
            queue,
            1,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Hold, 200)],
            frameTimestampTicks: 201);
        Assert(afterHold?.Mode == "current-piece-observed" &&
               afterHold.CurrentPieceKind == TetrominoKind.T,
            "A same-kind occupied HOLD could not republish post-boundary CURRENT.");
    }

    private static void InitialConsensusUsesEmptyRowProofWithoutMotion()
    {
        var tracker = new TemporalBoardTracker();
        var settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        Assert(tracker.Observe(raw, queue, 1) is null,
            "Initial active/ghost frame committed before consensus.");
        var initial = tracker.Observe(raw, queue, 1);

        Assert(initial?.Mode == "initial-consensus" &&
               initial.CurrentPieceKind == TetrominoKind.T,
            "An empty row below the upper pose did not prove transient pixels without movement.");
        Same(settled, initial!.Cells,
            "A motion-proven initial active/ghost pair entered the locked board.");
    }

    private static void MisalignedGhostDoesNotPublishCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 1, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var current = tracker.Observe(raw, queue, 1);

        Assert(current is null ||
               current.CurrentPieceKind == TetrominoKind.Unknown,
            "A one-row-wrong ghost was promoted to CURRENT evidence.");
    }

    private static void NormalLockIsAcceptedOnFirstCompleteFrame()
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

    private static void SameColorConsecutiveLockKeepsCanonicalActiveGhostPairOutOfBoard()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        AddT(locked, 3, 0, CellKind.T);

        var raw = (CellKind[])locked.Clone();
        AddT(raw, 0, 2, CellKind.T);
        AddT(raw, 0, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);

        Assert(result is not null,
            "A complete same-colour active/ghost pair prevented the real lock from committing.");
        Assert(result!.PlacementCount == 1,
            "Same-colour active/ghost pixels invented extra lock boundaries.");
        Same(locked, result.Cells,
            "A same-colour ghost was selected as the committed T instead of the floor lock.");
    }

    private static void UnsupportedWrongGhostDoesNotBlockTerrain()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        AddT(locked, 3, 0, CellKind.T);

        var raw = (CellKind[])locked.Clone();
        AddT(raw, 0, 3, CellKind.T); // correct hard-drop projection is y=2
        AddT(raw, 0, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);
        Assert(result is not null, "Unsupported ghost pixels blocked a provable locked board.");
        Same(locked, result!.Cells, "An unsupported wrong ghost entered the locked board.");
        Assert(result.CurrentPieceKind == TetrominoKind.Unknown,
            "The row-support guard invented a CURRENT identity from a wrong ghost.");
    }

    private static void StationarySeparatedShapesRecoverWithoutMovement()
    {
        var stacked = Empty();
        AddO(stacked, 4, bottomY: 0);
        AddO(stacked, 4, bottomY: 4);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: stacked);

        Assert(tracker.Observe(stacked, [], 0) is null,
            "Stable same-colour locks committed before temporal consensus.");
        var result = tracker.Observe(stacked, [], 0);
        Assert(result?.Mode == "history-resync-consensus",
            "A proven empty-row gap still required soft drop/rotation to recover.");
        Same(Empty(), result!.Cells, "Unsupported active and exact floor ghost entered the board.");
    }

    private static void TrustedCurrentHintResolvesStationaryHistory()
    {
        var settled = Empty();
        AddO(settled, 2, bottomY: 0);
        var raw = (CellKind[])settled.Clone();
        Set(raw, 3, 12, CellKind.L);
        Set(raw, 4, 13, CellKind.L); // Partial upper render; not a complete tetromino.
        var unknown = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        for (var frame = 0; frame < 12; frame++)
            Assert(unknown.Observe(raw, [], 0) is null, "Unknown colour fixture was not genuinely ambiguous.");
        var known = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        TemporalBoardResult? recovered = null;
        for (var frame = 1; frame <= 3 && recovered is null; frame++)
            recovered = known.Observe(raw, [], 0, Array.Empty<VisualBoundaryEvent>(), frame, TetrominoKind.L);
        Assert(recovered?.Mode == "history-resync-consensus", "Trusted CURRENT did not remove impossible O-ghost hypotheses.");
        Same(settled, recovered!.Cells, "CURRENT hint removed fixed O terrain.");
        var wrong = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        for (var frame = 1; frame <= 4; frame++)
            Assert(wrong.Observe(raw, [], 0, Array.Empty<VisualBoundaryEvent>(), frame, TetrominoKind.I) is null,
                "Mismatching current-colour pixels were trusted.");
    }

    private static void UnsupportedRowsRejectFragmentedCurrentWithoutLosingHistory()
    {
        var tracker = SeedTracker(out var settled);
        var queue = Queue(TetrominoKind.L, TetrominoKind.T, TetrominoKind.I, TetrominoKind.O, TetrominoKind.S);
        for (var frame = 0; frame < 120; frame++)
        {
            var raw = (CellKind[])settled.Clone();
            Set(raw, 3, 7 + frame % 8, CellKind.Z);
            Set(raw, 4, 7 + frame % 8, CellKind.T);
            Set(raw, 4, 8 + frame % 8, CellKind.L);
            var result = tracker.Observe(raw, queue, 1);
            Assert(result is null || result.Mode != "history-lost", "Floating colour fragments lost proven history.");
            if (result is not null) Same(settled, result.Cells, "A floating fragment was committed.");
        }
        var recoveryRaw = (CellKind[])settled.Clone();
        Set(recoveryRaw, 3, 12, CellKind.Z);
        Set(recoveryRaw, 5, 13, CellKind.L);
        var recovery = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: recoveryRaw);
        Assert(recovery.Observe(recoveryRaw, [], 0) is null, "Recovery bypassed frame consensus.");
        var restored = recovery.Observe(recoveryRaw, [], 0);
        Assert(restored is not null, "Fragmented stationary CURRENT prevented recovery.");
        Same(settled, restored!.Cells, "Unsupported fragments entered the recovered terrain.");

        // A missing captured support row must not erase the old proven cells.
        var damaged = (CellKind[])settled.Clone();
        Array.Clear(damaged, (Rows - 1) * Columns, Columns);
        var damagedResult = tracker.Observe(damaged, queue, 1);
        Assert(damagedResult is null || damagedResult.Mode == "history-lost",
            "Missing fixed terrain was silently accepted after filtering.");
    }

    private static void NonTetrominoExtrasRespectWholeRowSupport()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var raw = (CellKind[])locked.Clone();
        Set(raw, 0, 12, CellKind.T);
        Set(raw, 2, 12, CellKind.T);
        Set(raw, 4, 12, CellKind.T);
        Set(raw, 6, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);
        Assert(result is not null, "Unsupported partial pixels blocked a proven lock.");
        Same(locked, result!.Cells, "Unsupported partial pixels entered a proven lock.");
        var supportedTracker = SeedTracker(out _);
        var supportedNoise = (CellKind[])locked.Clone();
        foreach (var x in new[] { 0, 2, 4, 6 }) Set(supportedNoise, x, 2, CellKind.T);
        Assert(supportedTracker.Observe(supportedNoise, shifted, 2) is null,
            "The whole-row guard stripped extras with no empty row beneath them.");
    }

    private static void TstPublishesCompleteImmutablePlacementProvenance()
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

    private static void SamePostGroupingRetainsDistinctProvenance()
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

    private static void GarbageRiseWithEdgeHolesIsReconciledImmediately()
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

    private static void MultipleGarbageRowsWithDifferentHolesAreReconciled()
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

    private static void LargeGarbageRiseCountsStayWithinRecoveryBudget()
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

    private static void PureGarbageRiseAfterLockAndSplitBatchAdvancesRevision()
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

    private static void PureGarbageRiseStripsAlignedActiveAndGhostExtras()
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

    private static void PureGarbageRiseRejectsOneRowWrongGhost()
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

    private static void PureGarbageRiseStripsFallenActiveAndGhostExtras()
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

    private static void PureGarbageRiseDoesNotStripLoneFloorTetromino()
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

    private static void PureGarbageRiseStripsFallingSpawnTetromino()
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

    private static void PureGarbageRiseDoesNotStripGroundedSpawnTetromino()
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

    private static void PendingLockSurvivesPureGarbageRise()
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

    private static void HistoricalGarbageRisePrecedesPendingDownHolePlacement()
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

    private static void ExistingGarbageRowsDoNotInventAnotherRiseForNormalLock()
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

    private static void IncompleteTransitionWaitsForCompletePixels()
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

    private static void HoldShiftDoesNotInventLockedCells()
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

    private static void LineClearIsReconciledImmediately()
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

    private static void LineClearThenGarbageRiseIsReconciled()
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

    private static void GarbageLikeBottomRowWithoutUpperShiftIsRejected()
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

    private static void MalformedGarbageFrameFailsClosedBeforeExactRecovery()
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

    private static void GarbageRiseThatOverflowsVisibleTopIsRejected()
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

    private static void InvalidStablePixelsNeverAdvanceVisualLineage()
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

    private static void StableFallbackPublishesSinglePlacementProvenance()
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

    private static void AmbiguousClearHistoryDoesNotAdvanceVisualLineage()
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
    private static void HardDropInputRecoversMissingNextRevision()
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

    private static void TwoHardDropsRecoverSkippedNextState()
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
    private static void TwoUnresolvedHardDropsRecoverFromOneFinalFrame()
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

    private static void HardDropThenHoldPreservesLockBoundary()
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
    private static void HardDropThenOccupiedHoldUsesRowSupportProof()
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
    private static void KnownEmptyRestartIgnoresOldAnimation()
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
    private static void KnownEmptyQueueChangesStayBaselineUntilFirstLock()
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
    private static void FirstPostRestartQueueBaselineClearsLockDebt()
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
    private static void NextFirstThenDelayedHardDropMergesExactlyOnce()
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
    private static void DelayedHoldCancelsProvisionalQueueLock()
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
    private static void OccupiedHoldDoesNotStealLaterNaturalLock()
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
    private static void StaleUnknownHoldDoesNotStealLaterNaturalLock()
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
    private static void AmbiguousQueueShiftDoesNotInventPlacement()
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

    private static void AmbiguousQueueSingleExactPublishesProvenance()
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

    private static void AmbiguousQueueAcknowledgementPreservesPieceOffset()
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

    private static void PendingHardDropPreservesAmbiguousRemainder()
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

    private static void KnownEmptyHoldPreservesAmbiguousPieceOffset()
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

    private static void AmbiguousQueueExactClearHistoryDoesNotCommit()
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

    private static void DelayedHardDropTargetsItsQueueRevisionSegment()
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

    private static void ConcretePrefixPartialCommitPreservesMiddleExplicitRemainder()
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
    private static void ConcreteOnlyCommitPreservesUnmaterializedAmbiguity()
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
    private static void SixPendingLocksDoNotCommitShallowNoClearCandidate()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var raw = Empty();
        AddO(raw, 0);
        var boundaries = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 101),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 102),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, 103),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, 104),
            new VisualBoundaryEvent(5, VisualBoundaryHint.Lock, 105),
            new VisualBoundaryEvent(6, VisualBoundaryHint.Lock, 106),
        };

        var result = tracker.Observe(
            raw,
            [],
            0,
            boundaries,
            frameTimestampTicks: 200);

        Assert(result is null,
            "Six pending locks committed the shallow no-clear O candidate while a depth-six two-line-clear history remained possible.");
    }
    private static void ConsecutiveAmbiguousQueueRevisionsAccumulateBeforeMaterialization()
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

    private static void ConsecutiveAmbiguousQueueRevisionsAccumulateAfterMaterialization()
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

    private static void NextFirstDelayedHardDropPreservesAmbiguousRemainder()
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

    private static void NextFirstDelayedKnownEmptyHoldRebasesAmbiguousSequence()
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

    private static void DelayedHoldCleanupPreservesFutureLock()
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

    private static void MissingBoundaryDivergenceEntersHistoryRecovery()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var unexplained = Empty();
        Set(unexplained, 2, 0, CellKind.L);
        Set(unexplained, 3, 0, CellKind.L);
        Set(unexplained, 4, 0, CellKind.L);
        Set(unexplained, 4, 1, CellKind.L);
        AddT(unexplained, 1, 10, CellKind.T);

        var start = Stopwatch.GetTimestamp();
        TemporalBoardResult? historyLost = null;
        for (var frame = 1; frame <= 8 && historyLost is null; frame++)
        {
            var result = tracker.Observe(
                unexplained,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: start + ((Stopwatch.Frequency / 10) * frame));
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "A board change without any causal boundary was committed.");
            }
        }

        Assert(historyLost is not null,
            "A definite board divergence with no boundary remained silently stale.");
        Assert(historyLost!.PlacementCandidates.Count == 0,
            "HistoryLost exposed stale placement provenance.");
    }
    private static void AlternatingDivergenceFramesEnterHistoryRecovery()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var lockedOnly = Empty();
        Set(lockedOnly, 2, 0, CellKind.L);
        Set(lockedOnly, 3, 0, CellKind.L);
        Set(lockedOnly, 4, 0, CellKind.L);
        Set(lockedOnly, 4, 1, CellKind.L);
        var lockedAndGhost = (CellKind[])lockedOnly.Clone();
        AddT(lockedAndGhost, 1, 10, CellKind.T);

        var start = Stopwatch.GetTimestamp();
        TemporalBoardResult? historyLost = null;
        for (var frame = 1; frame <= 8 && historyLost is null; frame++)
        {
            var raw = frame % 2 == 1 ? lockedAndGhost : lockedOnly;
            var result = tracker.Observe(
                raw,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: start + ((Stopwatch.Frequency / 10) * frame));
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Alternating unexplained pixels advanced the board lineage.");
            }
        }

        Assert(historyLost is not null,
            "Alternating locked-only and locked-plus-ghost frames reset recovery forever.");
        Assert(tracker.Observe(
            lockedOnly,
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 9 / 10)) is null,
            "History recovery committed before three causal consensus frames.");
        CellKind[] WithMovingCurrent(int activeBottomY)
        {
            var frame = (CellKind[])lockedOnly.Clone();
            AddT(frame, 6, 0, CellKind.T);
            AddT(frame, 6, activeBottomY, CellKind.T);
            return frame;
        }

        Assert(tracker.Observe(
            WithMovingCurrent(10),
            [],
            0,
            [],
            start + Stopwatch.Frequency) is null,
            "History recovery accepted before active/ghost motion was proved.");
        Assert(tracker.Observe(
            WithMovingCurrent(9),
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 11 / 10)) is null,
            "History recovery accepted with fewer than three coherent frames.");
        var reseeded = tracker.Observe(
            WithMovingCurrent(8),
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 12 / 10));
        Assert(reseeded?.Mode == "history-resync-consensus" &&
               reseeded.PlacementCount == 0 &&
               reseeded.BoardRevision == 1,
            "Alternating divergence did not finish finite history recovery.");
        Assert(reseeded!.PlacementCandidates.Count == 0,
            "History resync consensus exposed placement provenance.");
        Same(lockedOnly, reseeded!.Cells,
            "Alternating divergence reseeded the wrong locked board.");
    }
    private static void FourDelayedLocksWithFourthClearRecoverFromRawHistory()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var first = Empty();
        AddO(first, 0);
        var second = (CellKind[])first.Clone();
        AddO(second, 2);
        var third = (CellKind[])second.Clone();
        AddO(third, 4);
        var final = Empty();
        for (var x = 0; x < 6; x++)
        {
            Set(final, x, 0, CellKind.O);
        }

        // These samples model the lightweight capture-side ring: the full BGRA
        // frames were dropped while recognition was busy, but their 10x20 evidence
        // still reached Temporal history in causal order.
        tracker.RecordRawHistory(first, frameTimestampTicks: 100);
        tracker.RecordRawHistory(second, frameTimestampTicks: 200);
        tracker.RecordRawHistory(third, frameTimestampTicks: 300);
        tracker.RecordRawHistory(final, frameTimestampTicks: 400);

        var delayed = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 90),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 190),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, 290),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, 390),
        };
        var results = new List<TemporalBoardResult>();
        var firstRecovery = tracker.Observe(
            final,
            [],
            0,
            delayed,
            frameTimestampTicks: 450);
        if (firstRecovery is not null)
        {
            results.Add(firstRecovery);
        }

        for (var frame = 0; frame < 6 &&
             (results.Count == 0 || results[^1].BoardRevision < 5); frame++)
        {
            var recovered = tracker.Observe(
                final,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: 460 + frame);
            if (recovered is not null)
            {
                results.Add(recovered);
            }
        }

        Assert(results.Count > 0 && results[^1].BoardRevision == 5,
            "Four delayed locks with a fourth-placement clear remained permanently pending.");
        Assert(results.Sum(static result => result.PlacementCount) == 4,
            "Raw-history recovery lost or duplicated a placement boundary.");
        Assert(results.All(static result =>
                result.PlacementCount != 1 ||
                result.GarbageRowsAdded != 0 ||
                result.PlacementCandidates.Count > 0),
            "Raw-history recovery lost an isolated placement's provenance.");
        Same(final, results[^1].Cells,
            "Raw-history recovery produced the wrong post-clear board.");
    }

    private static void AddO(CellKind[] cells, int x)
        => AddO(cells, x, bottomY: 0);

    private static void AddO(CellKind[] cells, int x, int bottomY)
    {
        Set(cells, x, bottomY, CellKind.O);
        Set(cells, x + 1, bottomY, CellKind.O);
        Set(cells, x, bottomY + 1, CellKind.O);
        Set(cells, x + 1, bottomY + 1, CellKind.O);
    }
    private static void UnrecoverableHistoryTransitionsToResyncConsensus()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var final = Empty();
        for (var x = 0; x < 6; x++)
        {
            Set(final, x, 0, CellKind.O);
        }

        var start = Stopwatch.GetTimestamp();
        var boundaries = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, start + 1),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, start + 2),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, start + 3),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, start + 4),
        };
        var first = tracker.Observe(
            final,
            [],
            0,
            boundaries,
            frameTimestampTicks: start + 10);
        Assert(first is null,
            "An information-poor four-lock final frame was committed immediately.");

        TemporalBoardResult? historyLost = null;
        var historyLostAt = 0L;
        for (var frame = 1; frame <= 4 && historyLost is null; frame++)
        {
            historyLostAt = start + ((Stopwatch.Frequency / 10) * frame);
            var result = tracker.Observe(
                final,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: historyLostAt);
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Information-poor history emitted an unverified placement.");
            }
        }

        Assert(historyLost?.PlacementCount == 0,
            "Unrecoverable history did not leave the permanent-pending state.");
        Assert(tracker.Observe(
            final,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 1) is null,
            "History reseed accepted fewer than three chronological frames.");
        var changed = (CellKind[])final.Clone();
        Set(changed, 6, 0, CellKind.L);
        Set(changed, 7, 0, CellKind.L);
        Set(changed, 8, 0, CellKind.L);
        Set(changed, 8, 1, CellKind.L);
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 2) is null,
            "A,A,B reseeded the obsolete A intersection while B was visible.");
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 3) is null,
            "Changed history reseed accepted fewer than three B frames.");
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 4) is null,
            "A static tetromino-shaped B was guessed to be entirely structural.");

        CellKind[] WithMovingCurrent(int activeBottomY)
        {
            var frame = (CellKind[])changed.Clone();
            AddT(frame, 0, 1, CellKind.T);
            AddT(frame, 0, activeBottomY, CellKind.T);
            return frame;
        }

        Assert(tracker.Observe(
            WithMovingCurrent(10), [], 0, [], historyLostAt + 5) is null,
            "Changed history accepted a newly appearing rendered pair in one frame.");
        Assert(tracker.Observe(
            WithMovingCurrent(9), [], 0, [], historyLostAt + 6) is null,
            "Changed history accepted fewer than three coherent pair frames.");
        var reseeded = tracker.Observe(
            WithMovingCurrent(8), [], 0, [], historyLostAt + 7);
        Assert(reseeded?.Mode == "history-resync-consensus" &&
               reseeded.BoardRevision == 1 &&
               reseeded.PlacementCount == 0,
            "Stable visual consensus did not restart lineage after history loss.");
        Same(changed, reseeded!.Cells,
            "History reseed produced an obsolete or unstable board.");
    }
    private static void MovingActiveAndFloorGhostHistoryResyncs()
    {
        var locked = Empty();
        for (var x = 1; x <= 6; x++)
        {
            Set(locked, x, 0, CellKind.Garbage);
            Set(locked, x, 1, CellKind.Garbage);
        }

        CellKind[] WithMovingO(int x)
        {
            var raw = (CellKind[])locked.Clone();
            Set(raw, x, 12, CellKind.O);
            Set(raw, x + 1, 12, CellKind.O);
            Set(raw, x, 13, CellKind.O);
            Set(raw, x + 1, 13, CellKind.O);
            Set(raw, x, 2, CellKind.O);
            Set(raw, x + 1, 2, CellKind.O);
            Set(raw, x, 3, CellKind.O);
            Set(raw, x + 1, 3, CellKind.O);
            return raw;
        }

        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: WithMovingO(1));
        Assert(tracker.Observe(
            WithMovingO(3),
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 10) is null,
            "History recovery committed before three normalized frames.");
        var recovered = tracker.Observe(
            WithMovingO(5),
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 20);
        Assert(recovered?.Mode == "history-resync-consensus",
            "A moving active/ghost pair kept history recovery pending forever.");
        Same(locked, recovered!.Cells,
            "A floor/stack-connected ghost was seeded as locked board data.");

        var lockedO = Empty();
        AddO(lockedO, 4);
        CellKind[] WithSameColourActive(int activeBottomY)
        {
            var raw = (CellKind[])lockedO.Clone();
            AddO(raw, 4, bottomY: 2);
            AddO(raw, 4, activeBottomY);
            return raw;
        }

        var sameColourTracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: WithSameColourActive(12));
        Assert(sameColourTracker.Observe(WithSameColourActive(11), [], 0) is null,
            "Same-colour recovery committed before consensus.");
        var sameColourRecovered = sameColourTracker.Observe(
            WithSameColourActive(10),
            [],
            0);
        Assert(sameColourRecovered is not null,
            "Motion-proven same-colour active/ghost recovery did not converge.");
        Same(lockedO, sameColourRecovered!.Cells,
            "The locked same-colour support was removed instead of its nearer ghost.");
        var stacked = Empty();
        AddO(stacked, 4);
        Set(stacked, 4, 2, CellKind.O);
        Set(stacked, 5, 2, CellKind.O);
        Set(stacked, 4, 3, CellKind.O);
        Set(stacked, 5, 3, CellKind.O);
        var stackedTracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: stacked);
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Stacked locked pieces committed before consensus.");
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Stable stacked locked pieces were guessed to be active/ghost pixels.");
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Elapsed frames resolved an information-theoretically ambiguous stacked O.");
    }
    private static void RecoveryBudgetExhaustionFailsClosed()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var impossible = Empty();
        Set(impossible, 9, 19, CellKind.Garbage);
        var boundaries = new[]
        {
            VisualBoundaryHint.Lock,
            VisualBoundaryHint.Lock,
            VisualBoundaryHint.Lock,
        };

        Assert(tracker.Observe(impossible, [], 0, boundaries) is null,
            "An exhausted sequence search committed a truncated candidate set.");
        TemporalBoardResult? historyLost = null;
        for (var frame = 0; frame < 8 && historyLost is null; frame++)
        {
            var result = tracker.Observe(impossible, [], 0);
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Budget exhaustion emitted an unverified board transition.");
            }
        }

        Assert(historyLost is not null,
            "Budget exhaustion repeated forever instead of entering history recovery.");
    }
    private static void BenchmarkPlacementReconciliation()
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
    private static TemporalBoardTracker SeedTracker(out CellKind[] settled)
    {
        var tracker = new TemporalBoardTracker();
        settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(settled, queue, 1) is null, "Seed first frame failed.");
        Assert(tracker.Observe(settled, queue, 1) is not null, "Seed consensus failed.");
        return tracker;
    }

    private static CellKind[] AddStandardLPlacement(CellKind[] settled)
    {
        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        return locked;
    }

    private static CellKind[] RiseWithGarbage(CellKind[] beforeRise, params int[] holeColumns)
    {
        Assert(beforeRise.Length == Columns * Rows,
            "Garbage-rise fixture has an invalid board size.");
        Assert(holeColumns.Length > 0 && holeColumns.Length < Rows,
            "Garbage-rise fixture has an invalid rise count.");
        Assert(holeColumns.All(static hole => hole >= 0 && hole < Columns),
            "Garbage-rise fixture has an invalid hole column.");

        var risen = Empty();
        var riseCount = holeColumns.Length;
        for (var y = 0; y < Rows - riseCount; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                var kind = Get(beforeRise, x, y);
                if (kind != CellKind.Empty)
                {
                    Set(risen, x, y + riseCount, kind);
                }
            }
        }

        for (var y = 0; y < riseCount; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                if (x != holeColumns[y])
                {
                    Set(risen, x, y, CellKind.Garbage);
                }
            }
        }

        return risen;
    }

    private static TetrominoKind[] Queue(params TetrominoKind[] pieces) => pieces;

    private static CellKind[] GarbageBoard(params string[] bottomRows)
    {
        var cells = Empty();
        for (var y = 0; y < bottomRows.Length; y++)
        {
            Assert(bottomRows[y].Length == Columns, "Garbage fixture width is invalid.");
            for (var x = 0; x < Columns; x++)
            {
                if (bottomRows[y][x] == '#')
                {
                    Set(cells, x, y, CellKind.Garbage);
                }
            }
        }

        return cells;
    }
    private static CellKind[] Empty() => new CellKind[Columns * Rows];

    private static void Set(CellKind[] cells, int x, int bottomY, CellKind kind) =>
        cells[((Rows - 1 - bottomY) * Columns) + x] = kind;

    private static CellKind Get(CellKind[] cells, int x, int bottomY) =>
        cells[((Rows - 1 - bottomY) * Columns) + x];

    private static CellKind[] ToBottomOrigin(CellKind[] screenOriginCells)
    {
        var bottom = Empty();
        for (var y = 0; y < Rows; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                bottom[(y * Columns) + x] = Get(screenOriginCells, x, y);
            }
        }

        return bottom;
    }

    private static BoardSnapshot ToBoardSnapshot(
        IReadOnlyList<CellKind> bottomOriginCells)
    {
        Assert(bottomOriginCells.Count == Columns * Rows,
            "Visual provenance board size is invalid.");
        var rows = new string[Rows];
        for (var y = 0; y < Rows; y++)
        {
            var row = new char[Columns];
            for (var x = 0; x < Columns; x++)
            {
                row[x] = bottomOriginCells[(y * Columns) + x] switch
                {
                    CellKind.Empty => '.',
                    CellKind.Garbage => 'G',
                    CellKind.I => 'I',
                    CellKind.J => 'J',
                    CellKind.L => 'L',
                    CellKind.O => 'O',
                    CellKind.S => 'S',
                    CellKind.T => 'T',
                    CellKind.Z => 'Z',
                    _ => throw new InvalidOperationException(
                        "Visual provenance contains an unsupported cell kind."),
                };
            }

            rows[y] = new string(row);
        }

        return BoardSnapshot.FromBottomRows(rows);
    }

    private static PtVector ToRaw(ParityAnalysis parity) => new(
        parity.EvenWidthSide.Difference,
        parity.OddWidthSide.Difference);

    private static void AddHorizontal(CellKind[] cells, int x, int y, CellKind kind, int count)
    {
        for (var offset = 0; offset < count; offset++)
        {
            Set(cells, x + offset, y, kind);
        }
    }

    private static void AddT(CellKind[] cells, int x, int y, CellKind kind)
    {
        Set(cells, x, y, kind);
        Set(cells, x + 1, y, kind);
        Set(cells, x + 2, y, kind);
        Set(cells, x + 1, y + 1, kind);
    }


    private static int Occupied(CellKind[] cells) => cells.Count(cell => cell != CellKind.Empty);

    private static void Same(CellKind[] expected, CellKind[] actual, string message) =>
        Assert(expected.AsSpan().SequenceEqual(actual), message);
    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
