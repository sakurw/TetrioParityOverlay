using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalBootstrapTests;
using static TetrioParity.Tetrio.Tests.TemporalPlacementTests;
using static TetrioParity.Tetrio.Tests.TemporalGarbageRiseTests;
using static TetrioParity.Tetrio.Tests.TemporalBoundaryTests;
using static TetrioParity.Tetrio.Tests.TemporalQueueHypothesisTests;
using static TetrioParity.Tetrio.Tests.TemporalDelayedBoundaryTests;
using static TetrioParity.Tetrio.Tests.TemporalHistoryRecoveryTests;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalBoardTrackerTests
{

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

}
